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

const FC = FinancialCalibrator

@testset "GPU" begin
    progress("GPU")
    CUDA.allowscalar(false)
    dax_und, mkt = adapter(retriever(CalibrationID("Dax", "22Aug2016", "EUR"), IOFileInputStrategy()))
    gmkt = adapt(CuArray, mkt)
    @testset "MarketData on the device" begin
        progress("MarketData on the device")
        # the flat strikes and quotes on the device, the offsets of the maturities on the host (#25)
        @test flatview(gmkt.Strikes) isa CuVector{Float64}
        @test flatview(gmkt.Volatility) isa CuVector{Float64}
        @test FC.maturity_offsets(gmkt.Volatility) isa Vector{Int}
        @test gmkt.TimeToMaturity isa Vector{Float64}
        @test Array(flatview(gmkt.Strikes)) == flatview(mkt.Strikes)
        @test Array(flatview(gmkt.Volatility)) == flatview(mkt.Volatility)
    end

    und = FinancialMonteCarlo.Underlying(dax_und.S0, 0.01)
    idx = 3
    args(m) = (flatview(m.Strikes)[FC.quote_range(m, idx)], mkt.ZeroRates[idx], mkt.TimeToMaturity[idx])

    nig = NormalInverseGaussianProcess(0.2, -0.03, 0.16)
    p0 = FinancialMonteCarlo.parameter_vector(FinancialMonteCarlo.get_parameters(nig))
    @testset "smile_prices / $name" for (name, method) in ("CarrMadan" => CarrMadanMethod(400.0, 14), "CarrMadanLewis" => CarrMadanLewisMethod(400.0, 14), "Lewis" => LewisMethod(100.0, 4001), "Cos" => CosMethod(1024))
        progress("smile_prices / $name")
        cpu = smile_prices(nig, und, method, p0, args(mkt)...)
        gpu = smile_prices(nig, und, method, p0, args(gmkt)...)
        @test gpu isa CuVector
        @test isapprox(Array(gpu), cpu; rtol = 1e-8)
        @test FC.loss(p0, nig, und, method, gmkt) ≈ FC.loss(p0, nig, und, method, mkt) rtol = 1e-6
        # a method in CudaMode with the strikes on the host: they go to the device
        @test isapprox(Array(smile_prices(nig, und, FinancialMonteCarlo.with_mode(method, FinancialMonteCarlo.CudaMode()), p0, args(mkt)...)), cpu; rtol = 1e-8)
    end

    @testset "smile_prices / closed form" begin
        progress("smile_prices / closed form")
        slnm = ShiftedProcess(LogNormalMixture((0.2, 0.25, 0.3), (0.2, 0.3)), -0.1)
        ps = FinancialMonteCarlo.parameter_vector(FinancialMonteCarlo.get_parameters(slnm))
        cpu = smile_prices(slnm, und, AnalyticMethod(), ps, args(mkt)...)
        gpu = smile_prices(slnm, und, AnalyticMethod(), ps, args(gmkt)...)
        @test gpu isa CuVector
        @test isapprox(Array(gpu), cpu; rtol = 1e-8)
        @test FC.loss(ps, slnm, und, AnalyticMethod(), gmkt) ≈ FC.loss(ps, slnm, und, AnalyticMethod(), mkt) rtol = 1e-6
        # in CudaMode with the strikes on the host: they go to the device
        on_device = smile_prices(slnm, und, AnalyticMethod(; mode = FinancialMonteCarlo.CudaMode()), ps, args(mkt)...)
        @test on_device isa CuVector
        @test isapprox(Array(on_device), cpu; rtol = 1e-8)
    end

    # Zygote on the device differentiates the fields of the closed-form kernel by dual numbers, which its fields typed by
    # type parameters can hold (it returned nothing, #41)
    @testset "Zygote gradient of the closed form on the GPU" begin
        progress("Zygote gradient of the closed form on the GPU")
        slnm = ShiftedProcess(LogNormalMixture((0.2, 0.25, 0.3), (0.2, 0.3)), -0.1)
        ps = FinancialMonteCarlo.parameter_vector(FinancialMonteCarlo.get_parameters(slnm))
        host = ForwardDiff.gradient(q -> FC.loss(q, slnm, und, AnalyticMethod(), mkt), ps)
        device = Zygote.gradient(q -> FC.loss(q, slnm, und, AnalyticMethod(), gmkt), ps)[1]
        @test device ≈ host rtol = 1e-8
        J = Zygote.jacobian(q -> FC.vol_errors(q, slnm, und, AnalyticMethod(), gmkt), ps)[1]
        @test Array(J) ≈ ForwardDiff.jacobian(q -> FC.vol_errors(q, slnm, und, AnalyticMethod(), mkt), ps) rtol = 1e-8
    end

    # Mooncake on the device: the prices of the maturities are concatenated by reduce(vcat), differentiated by Mooncake
    # itself since 0.5.74 (chalk-lab/Mooncake.jl#1484, #41 group 3b; the extension's rule was removed, as fast);
    # the maturities keep different numbers of quotes. The Jacobian of vol_errors has a CuArray output, which Mooncake
    # accepts since 0.5.74 (#1485, #41 group 3d).
    @testset "Mooncake gradient on the GPU" begin
        progress("Mooncake gradient on the GPU")
        mooncake = AutoMooncake(; config = nothing)
        x = CuArray([1.0, 2.0, 3.0])
        g = DI.gradient(x -> sum(abs2, reduce(vcat, [x .* 2, x[1:2] .* 3])), mooncake, x)
        @test Array(g) ≈ [26.0, 52.0, 24.0]
        method = LewisMethod(100.0, 4001)
        host = ForwardDiff.gradient(q -> FC.loss(q, nig, und, method, mkt), p0)
        @test DI.gradient(q -> FC.loss(q, nig, und, method, gmkt), mooncake, p0) ≈ host rtol = 1e-8
        J = DI.jacobian(q -> FC.vol_errors(q, nig, und, method, gmkt), mooncake, p0)
        @test Array(J) ≈ ForwardDiff.jacobian(q -> FC.vol_errors(q, nig, und, method, mkt), p0) rtol = 1e-8
    end

    # The closed form broadcasts a callable with state, which Mooncake's device broadcast refuses: the extension's rule
    # differentiates the same prices with the numbers of the kernel as broadcast arguments (#41 group 3c). A mixture of
    # three components (12 broadcast arguments) with the dividend curve of the DAX, and Black–Scholes.
    @testset "Mooncake gradient of the closed form on the GPU / $name" for (name, model) in ("slnm" => ShiftedProcess(LogNormalMixture((0.2, 0.25, 0.3), (0.2, 0.3)), -0.1), "bs" => BlackScholesProcess(0.2))
        progress("Mooncake gradient of the closed form on the GPU / $name")
        ps = FinancialMonteCarlo.parameter_vector(FinancialMonteCarlo.get_parameters(model))
        host = ForwardDiff.gradient(q -> FC.loss(q, model, dax_und, AnalyticMethod(), mkt), ps)
        @test DI.gradient(q -> FC.loss(q, model, dax_und, AnalyticMethod(), gmkt), AutoMooncake(; config = nothing), ps) ≈ host rtol = 1e-10
    end

    @testset "smile_prices / Black and Scholes closed form" begin
        progress("smile_prices / Black and Scholes closed form")
        bs = BlackScholesProcess(0.2)
        cpu = smile_prices(bs, und, AnalyticMethod(), [0.2], args(mkt)...)
        gpu = smile_prices(bs, und, AnalyticMethod(), [0.2], args(gmkt)...)
        @test gpu isa CuVector
        @test isapprox(Array(gpu), cpu; rtol = 1e-10)
    end

    @testset "calibrate on the GPU" begin
        progress("calibrate on the GPU")
        method = CosMethod(1024)
        opts = Optim.Options(iterations = 5)
        cpu = calibrate(nig, und, method, mkt, NelderMead(), opts)
        gpu = calibrate(nig, und, method, gmkt, NelderMead(), opts)
        @test flatview(gpu.ModelVolatility) isa Vector{Float64}
        @test isapprox(gpu.OptimalParam, cpu.OptimalParam; rtol = 1e-4)
        @test gpu.OptimalValue ≈ cpu.OptimalValue rtol = 1e-4
    end

    # A volatility so high that the prices round to their upper bound, the forward (call) or the strike (put), where no implied volatility exists:
    # a DomainError and an Inf loss with a zero gradient, as on the host. The throw of blsimpv in the kernel is a KernelException, which stopped calibrate.
    @testset "Prices at their upper bound on the GPU" begin
        progress("Prices at their upper bound on the GPU")
        bs, σ = BlackScholesProcess(0.2), [50.0]
        for m in (mkt, gmkt)
            @test_throws DomainError vol_errors(σ, bs, und, AnalyticMethod(), m)
            @test calibrate(BlackScholesProcess(50.0), und, AnalyticMethod(), m).OptimalValue == Inf
            for backend in (AutoForwardDiff(), AutoZygote(), AutoMooncake(; config = nothing))
                @test DI.value_and_gradient(q -> FC.loss(q, bs, und, AnalyticMethod(), m), backend, σ) == (Inf, [0.0])
            end
        end
    end

    # The calibrated parameters as a function of the market with its quotes on the device: the solve, the ForwardDiff
    # derivative and the Zygote gradient (a CuArray, like the quotes) against the host. Black-Scholes: ∂σ*/∂vᵢ is 1/n on the
    # quotes in the loss.
    @testset "calibrated_parameters on the GPU" begin
        progress("calibrated_parameters on the GPU")
        method = CosMethod(1024)
        cpu, gpu = [init(CalibrationProblem(BlackScholesProcess(0.3), dax_und, method, m)) for m in (mkt, gmkt)]
        foreach(solve!, (cpu, gpu))
        x, gx = market_inputs(dax_und, mkt), market_inputs(dax_und, gmkt)
        @test gx isa CuVector{Float64} && Array(gx) == x
        @test calibrated_parameters(gpu, gx) ≈ calibrated_parameters(cpu, x) rtol = 1e-10
        # by name, on the host
        flat(s) = [flatview(s.vols); s.spot; s.dividends; s.rates]
        @test flat(sensitivities(gpu).σ) isa Vector{Float64}
        @test flat(sensitivities(gpu).σ) ≈ flat(sensitivities(cpu).σ) rtol = 1e-8
        european(model, u, z) = pricer(model, u, z, method, EuropeanOption(1.0, 10000.0))
        @test flat(sensitivities(european, gpu)) ≈ flat(sensitivities(european, cpu)) rtol = 1e-8
        i = FC.quote_range(mkt, 4)[5]
        # no scalar indexing on the device
        bump(V, h) = (W = V .+ zero(h); W[i:i] .+= h; W)
        host = ForwardDiff.derivative(h -> calibrated_parameters(cpu, bump(x, h)), 0.0)
        device = ForwardDiff.derivative(h -> calibrated_parameters(gpu, bump(gx, h)), 0.0)
        @test device ≈ host rtol = 1e-10
        g = Zygote.gradient(z -> sum(calibrated_parameters(gpu, z)), gx)[1]
        @test g isa CuVector{Float64}
        @test Array(g) ≈ Zygote.gradient(z -> sum(calibrated_parameters(cpu, z)), x)[1] rtol = 1e-8
        @test Array(g)[i] ≈ host[1] rtol = 1e-10
        # Mooncake from outside: the setup of the implicit function (copies from the device) has a zero derivative
        gm = DI.gradient(z -> sum(calibrated_parameters(gpu, z)), AutoMooncake(; config = nothing), gx)
        @test Array(gm) ≈ Array(g) rtol = 1e-10
        # Enzyme from outside: its rules for calibrated_variables build the implicit function outside of the
        # differentiated code (#21)
        ge = DI.gradient(z -> sum(calibrated_parameters(gpu, z)), AutoEnzyme(; mode = Enzyme.set_runtime_activity(Enzyme.Reverse), function_annotation = Enzyme.Const), gx)
        @test ge isa CuVector{Float64}
        @test Array(ge) ≈ Array(g) rtol = 1e-10
        # the conditions are linear in the market on the device too (#50): B stays on the device, the conditions on the host
        x0, ys, z = only(gpu.memo)
        @test z isa FC.LinearInputs && z.B isa CuMatrix{Float64}
        backend = FC.default_backend()
        @test @inferred(FC.implicit_calibration(gpu, backend, (x = backend, y = backend)).conditions(x0, ys, z)) isa Vector{Float64}
        # another market, on the device
        @test calibrated_parameters(gpu, gx .* 1.001) ≈ calibrated_parameters(cpu, x .* 1.001) rtol = 1e-8
    end

    # calibrate with the options and the quotes on the device (#129): the same solution, diagnostics on the host, and the derivatives of every reverse mode
    # package in the quotes, an array of the device like them, and in the numbers of the market
    @testset "calibrate with the surface on the GPU" begin
        progress("calibrate with the surface on the GPU")
        raw = retriever(CalibrationID("Dax", "22Aug2016", "EUR"), IOFileInputStrategy())
        (; und, rate, surface, vols) = FC.adapted_quotes(raw; min_vega = 0)
        gsurface, gvols = adapt(CuArray, surface), CuArray(vols)
        @test gsurface isa FinancialMonteCarlo.EuropeanOptionSurface && flatview(gsurface.K) isa CuVector{Float64}
        kept, kept_vols = reliable_quotes(und, rate, surface, vols)
        gkept, gkept_vols = reliable_quotes(und, rate, gsurface, gvols)
        @test gkept_vols isa CuVector{Float64} && Array(gkept_vols) == kept_vols
        @test Array(flatview(gkept.K)) == flatview(kept.K) && Array(flatview(gkept.isCall)) == flatview(kept.isCall) && gkept.T == kept.T
        # quotes given as prices
        prices = pricer(BlackScholesProcess(0.2), und, rate, AnalyticMethod(), gkept)
        @test Array(implied_vols(und, rate, gkept, prices)) ≈ fill(0.2, length(kept)) rtol = 1e-8
        method = CosMethod(1024)
        solve_for(surface, vols, spot = und.S0, dividend = 0.01, r = 0.01) = calibrate(BlackScholesProcess(0.2), Underlying(spot, dividend), ZeroRate(r), method, surface, vols)
        cpu, gpu = solve_for(kept, kept_vols), solve_for(gkept, gkept_vols)
        @test gpu.model.σ ≈ cpu.model.σ rtol = 1e-10
        @test gpu.diagnostics.volatilities isa Vector{Float64}
        @test gpu.diagnostics.volatilities ≈ cpu.diagnostics.volatilities rtol = 1e-8
        in_quotes(v) = solve_for(v isa CuArray ? gkept : kept, v).model.σ
        in_numbers(z) = solve_for(gkept, gkept_vols, z[1], z[2], z[3]).model.σ
        z0 = [und.S0, 0.01, 0.01]
        host_quotes, host_numbers = ForwardDiff.gradient(in_quotes, kept_vols), ForwardDiff.gradient(z -> solve_for(kept, kept_vols, z[1], z[2], z[3]).model.σ, z0)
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
