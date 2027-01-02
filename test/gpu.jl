using Test
using CUDA
using Adapt
using FinancialCalibrator
using FinancialClosedForms
using FinancialMonteCarlo
using FinancialFFT
using Optim
using ForwardDiff
using Zygote
using Mooncake
using Enzyme
using ADTypes: AutoMooncake, AutoEnzyme, AutoForwardDiff, AutoZygote
import DifferentiationInterface as DI

@testset "GPU" begin
    progress("GPU")
    CUDA.allowscalar(false)
    on_gpu(method) = FinancialMonteCarlo.with_mode(method, FinancialMonteCarlo.CudaMode())
    dax_market = dax()
    dax_und = dax_market.und
    # a flat dividend, but for the tests that name the DAX
    und = FinancialMonteCarlo.Underlying(dax_und.S0, 0.01)
    market = merge(dax_market, (und = und,))
    (; rate, surface, vols) = market
    device(market) = merge(market, (surface = adapt(CuArray, market.surface), vols = CuArray(market.vols)))
    gmarket = device(market)
    @testset "The surface on the device" begin
        progress("The surface on the device")
        # the flat strikes, flags and quotes on the device, the maturities on the host (#25)
        @test flatview(gmarket.surface.K) isa CuVector{Float64}
        @test flatview(gmarket.surface.isCall) isa CuVector{Bool}
        @test gmarket.surface.T isa Vector{Float64} && gmarket.surface.T == surface.T
        @test Array(flatview(gmarket.surface.K)) == flatview(surface.K)
        @test Array(flatview(gmarket.surface.isCall)) == flatview(surface.isCall)
    end

    nig = NormalInverseGaussianProcess(0.2, -0.03, 0.16)
    slnm = ShiftedProcess(LogNormalMixture((0.2, 0.25, 0.3), (0.2, 0.3)), -0.1)
    # the prices of the surface, and the loss of calibrate, which chooses the mode of the method from the strikes
    @testset "prices / $name" for (name, model, method) in (("CarrMadan", nig, CarrMadanMethod(400.0, 14)), ("CarrMadanLewis", nig, CarrMadanLewisMethod(400.0, 14)), ("Lewis", nig, LewisMethod(100.0, 4001)), ("Cos", nig, CosMethod(1024)), ("closed form", slnm, AnalyticMethod()), ("Black and Scholes closed form", BlackScholesProcess(0.2), AnalyticMethod()))
        progress("prices / $name")
        cpu = pricer(model, und, rate, method, surface)
        gpu = pricer(model, und, rate, on_gpu(method), gmarket.surface)
        @test gpu isa CuVector
        @test isapprox(Array(gpu), cpu; rtol = 1e-8)
        # a method in CudaMode with the strikes on the host: they go to the device
        @test isapprox(Array(pricer(model, und, rate, on_gpu(method), surface)), cpu; rtol = 1e-8)
        host, gpu = start_of_search(market, model, method), start_of_search(gmarket, model, method)
        @test gpu.loss ≈ host.loss rtol = 1e-6
        @test gpu.gradient ≈ host.gradient rtol = 1e-6
    end

    # The reverse modes on the device, as autodiff of calibrate. Zygote differentiates the fields of the closed-form kernel by dual numbers, which its fields typed by
    # type parameters can hold (it returned nothing, #41). Mooncake: the prices of the maturities are concatenated by reduce(vcat), differentiated by Mooncake
    # itself since 0.5.74 (chalk-lab/Mooncake.jl#1484, #41 group 3b); the closed form broadcasts a callable with state, which Mooncake's device broadcast refuses: the
    # rule of FinancialClosedForms differentiates the same prices with the numbers of the kernel as broadcast arguments (#41 group 3c). A mixture of
    # three components (12 broadcast arguments) with the dividend curve of the DAX, and Black–Scholes.
    @testset "Reverse modes on the GPU / $name" for (name, model, method, backends) in (("slnm", slnm, AnalyticMethod(), (AutoZygote(), AutoMooncake(; config = nothing))), ("bs", BlackScholesProcess(0.2), AnalyticMethod(), (AutoZygote(), AutoMooncake(; config = nothing))), ("NIG / Lewis", nig, LewisMethod(100.0, 4001), (AutoMooncake(; config = nothing),)))
        progress("Reverse modes on the GPU / $name")
        host = start_of_search(dax_market, model, method)
        gdax = device(dax_market)
        few(polish_backend) = CalibrationSettings(; options = Optim.Options(iterations = 1, callback = _ -> true), polish_backend)
        polished = parameters(calibrate_to(dax_market, model, method, few(AutoForwardDiff())).model)
        @testset "$(nameof(typeof(backend)))" for backend in backends
            @test start_of_search(gdax, model, method; autodiff = backend).gradient ≈ host.gradient rtol = 1e-8
        end
        # the Jacobian of the errors, an array of the device (chalk-lab/Mooncake.jl#1485, #41 group 3d): the refinement alone, from the start
        name == "bs" && @testset "Jacobian, $(nameof(typeof(backend)))" for backend in backends
            @test parameters(calibrate_to(gdax, model, method, few(backend)).model) ≈ polished rtol = 1e-8
        end
    end

    @testset "calibrate on the GPU" begin
        progress("calibrate on the GPU")
        method = CosMethod(1024)
        settings = CalibrationSettings(optimizer = NelderMead(), options = Optim.Options(iterations = 5))
        cpu = calibrate_to(market, nig, method, settings)
        gpu = calibrate_to(gmarket, nig, method, settings)
        @test gpu.diagnostics.volatilities isa Vector{Float64}
        @test isapprox(parameters(gpu.model), parameters(cpu.model); rtol = 1e-4)
        @test gpu.diagnostics.loss ≈ cpu.diagnostics.loss rtol = 1e-4
    end

    # A volatility so high that the prices round to their upper bound, the forward (call) or the strike (put), where no implied volatility exists:
    # an Inf loss with a zero gradient, as on the host. The throw of blsimpv in the kernel is a KernelException, which stopped calibrate.
    @testset "Prices at their upper bound on the GPU" begin
        progress("Prices at their upper bound on the GPU")
        bs = BlackScholesProcess(50.0)
        for m in (market, gmarket)
            @test calibrate_to(m, bs, AnalyticMethod()).diagnostics.loss == Inf
            for autodiff in (AutoForwardDiff(), AutoZygote(), AutoMooncake(; config = nothing))
                @test start_of_search(m, bs, AnalyticMethod(); autodiff) == (loss = Inf, gradient = [0.0])
            end
        end
    end
    # the same for a price below its value for a volatility of zero
    @testset "Prices at their lower bound on the GPU" begin
        progress("Prices at their lower bound on the GPU")
        host, bs = calls_in_the_money(), BlackScholesProcess(0.2)
        for m in (host, device(host))
            @test calibrate_to(m, bs, TOO_COARSE).diagnostics.loss == Inf
            for autodiff in (AutoForwardDiff(), AutoZygote(), AutoMooncake(; config = nothing))
                @test start_of_search(m, bs, TOO_COARSE; autodiff) == (loss = Inf, gradient = [0.0])
            end
        end
    end

    # calibrate with the options and the quotes on the device (#129): the same solution, diagnostics on the host, and the derivatives of every reverse mode
    # package in the quotes, an array of the device like them, and in the numbers of the market
    @testset "calibrate with the surface on the GPU" begin
        progress("calibrate with the surface on the GPU")
        # not the names of the variables of the outer block, which would be boxed in every closure of this file
        every = dax(; min_vega = 0)
        gsurface, gvols = adapt(CuArray, every.surface), CuArray(every.vols)
        @test gsurface isa FinancialMonteCarlo.EuropeanOptionSurface && flatview(gsurface.K) isa CuVector{Float64}
        kept, kept_vols = reliable_quotes(every.und, every.rate, every.surface, every.vols)
        gkept, gkept_vols = reliable_quotes(every.und, every.rate, gsurface, gvols)
        @test gkept_vols isa CuVector{Float64} && Array(gkept_vols) == kept_vols
        @test Array(flatview(gkept.K)) == flatview(kept.K) && Array(flatview(gkept.isCall)) == flatview(kept.isCall) && gkept.T == kept.T
        # quotes given as prices
        prices = pricer(BlackScholesProcess(0.2), every.und, every.rate, on_gpu(AnalyticMethod()), gkept)
        @test Array(implied_vols(every.und, every.rate, gkept, prices)) ≈ fill(0.2, length(kept)) rtol = 1e-8
        method = CosMethod(1024)
        flat, flat_rate, bs = Underlying(und.S0, 0.01), ZeroRate(0.01), BlackScholesProcess(0.2)
        cpu, gpu = calibrate(bs, flat, flat_rate, method, kept, kept_vols), calibrate(bs, flat, flat_rate, method, gkept, gkept_vols)
        @test gpu.model.σ ≈ cpu.model.σ rtol = 1e-10
        @test gpu.diagnostics.volatilities isa Vector{Float64}
        @test gpu.diagnostics.volatilities ≈ cpu.diagnostics.volatilities rtol = 1e-8
        in_quotes(v) = calibrate(bs, flat, flat_rate, method, gkept, v).model.σ
        host_quotes = ForwardDiff.gradient(v -> calibrate(bs, flat, flat_rate, method, kept, v).model.σ, kept_vols)
        # the volatility of Black–Scholes does not depend on the spot, the dividend and the rate: the displaced diffusion does, here on quotes
        # near its own (those of the DAX take it to a degenerate limit)
        near = with_quotes_of((; und = flat, rate = flat_rate, surface = kept), ShiftedProcess(bs, -0.3), AnalyticMethod(), 0.01).vols
        gnear = CuArray(near)
        displaced = calibrate(ShiftedProcess(bs, -0.3), flat, flat_rate, AnalyticMethod(), kept, near).model
        in_numbers(z) = sum(parameters(calibrate(displaced, Underlying(z[1], z[2]), ZeroRate(z[3]), AnalyticMethod(), gkept, gnear).model))
        z0 = [und.S0, 0.01, 0.01]
        host_numbers = ForwardDiff.gradient(z -> sum(parameters(calibrate(displaced, Underlying(z[1], z[2]), ZeroRate(z[3]), AnalyticMethod(), kept, near).model)), z0)
        @test ForwardDiff.gradient(in_numbers, z0) ≈ host_numbers rtol = 1e-8
        @testset "$(nameof(typeof(backend)))" for backend in (AutoZygote(), AutoMooncake(; config = nothing), AutoEnzyme(; mode = Enzyme.Reverse, function_annotation = Enzyme.Const))
            progress("calibrate with the surface on the GPU, $(nameof(typeof(backend)))")
            g = DI.gradient(in_quotes, backend, gkept_vols)
            @test g isa CuVector{Float64}
            @test Array(g) ≈ host_quotes rtol = 1e-8
            @test DI.gradient(in_numbers, backend, z0) ≈ host_numbers rtol = 1e-8
        end
    end
end
