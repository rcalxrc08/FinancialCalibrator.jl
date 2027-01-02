using Test
using FinancialCalibrator
using FinancialClosedForms
using FinancialMonteCarlo
using FinancialFFT
using FinancialToolbox
using Optim
using Dates
using ForwardDiff
using LinearAlgebra
using Zygote
using Mooncake
using Enzyme
using ADTypes: AutoFiniteDiff, AutoForwardDiff, AutoMooncake, AutoEnzyme, AutoZygote
import DifferentiationInterface as DI

# Synthetic market, (; und, rate, surface, vols): the implied vols are those of `true_model` priced with `method`, at strikes of their own for each
# maturity (#25): the short one narrower and finer, the long one wider. Out of the money: puts below the forward, calls above.
function synthetic_market(true_model, method; S0 = 100.0, r = 0.01, d = 0.0, T = [0.5, 1.0, 2.0], strikes = [collect(85.0:5.0:115.0), collect(80.0:10.0:120.0), collect(70.0:10.0:130.0)])
    surface = FinancialMonteCarlo.EuropeanOptionSurface(T, strikes, [k .>= S0 * exp((r - d) * t) for (t, k) in zip(T, strikes)])
    return with_quotes_of((; und = Underlying(S0, d), rate = ZeroRate(r), surface), true_model, method)
end

@testset "Models and methods" begin
    progress("Models and methods")
    market = dax()
    # by the names of the market: a variable of this block assigned again in a testset below is boxed in the closures of both, and nothing that they call is inferred
    prices(model, method) = pricer(model, market.und, market.rate, method, market.surface)

    levy_models = ("BlackScholes" => BlackScholesProcess(0.2), "Merton" => MertonProcess(0.2, 0.5, -0.1, 0.2), "Kou" => KouProcess(0.2, 0.5, 0.4, 10.0, 15.0), "VarianceGamma" => VarianceGammaProcess(0.2, -0.03, 0.16), "NIG" => NormalInverseGaussianProcess(0.2, -0.03, 0.16))
    methods = ("CarrMadan" => CarrMadanMethod(400.0, 14), "CarrMadanLewis" => CarrMadanLewisMethod(400.0, 14), "Lewis" => LewisMethod(100.0, 4001), "Cos" => CosMethod(1024))

    @testset "$mname" for (mname, model) in levy_models
        progress("$mname")
        ref = prices(model, last(methods[2]))
        @test all(isfinite, ref)
        @test all(>(0), ref)
        @testset "$ename" for (ename, method) in methods
            progress("$mname / $ename")
            pr = prices(model, method)
            @test length(pr) == length(market.surface)
            @test all(isfinite, pr)
            @test isapprox(pr, ref; rtol = 1e-3, atol = 0.05)
            @test half_squares(market, model, method) < 1e4
        end
    end

    @testset "Heston" begin
        progress("Heston")
        model = HestonProcess(0.3, 0.2, 0.0, 1.5, -0.5, 0.04)
        pr_cm = prices(model, CarrMadanMethod(400.0, 14))
        pr_cml = prices(model, CarrMadanLewisMethod(400.0, 14))
        @test all(isfinite, pr_cm)
        @test isapprox(pr_cm, pr_cml; rtol = 1e-3, atol = 0.05)
        @test half_squares(market, model, CarrMadanMethod(400.0, 14)) < 1e4
    end

    @testset "Calibration recovers a synthetic surface" begin
        progress("Calibration recovers a synthetic surface")
        cm = CarrMadanMethod(400.0, 14)

        @testset "BlackScholes / $name" for (name, method) in ("CarrMadan" => cm, "Cos" => CosMethod(1024), "Lewis" => LewisMethod(100.0, 4001))
            progress("BlackScholes / $name")
            smkt = synthetic_market(BlackScholesProcess(0.2), method)
            res = calibrate_to(smkt, BlackScholesProcess(0.35), method)
            @test res.diagnostics.loss < 1e-3
            @test res.model.σ ≈ 0.2 atol = 1e-2
            @test length(res.diagnostics.volatilities) == length(smkt.vols)
            @test isapprox(res.diagnostics.volatilities, smkt.vols; atol = 5e-3)
        end

        @testset "VarianceGamma / CarrMadan" begin
            progress("VarianceGamma / CarrMadan")
            smkt = synthetic_market(VarianceGammaProcess(0.2, -0.1, 0.2), cm)
            start = VarianceGammaProcess(0.25, -0.05, 0.3)
            @test calibrate_to(smkt, start, cm).diagnostics.loss < half_squares(smkt, start, cm) / 10
        end

        @testset "Optimizer options" begin
            progress("Optimizer options")
            smkt = synthetic_market(VarianceGammaProcess(0.2, -0.1, 0.2), cm)
            start = VarianceGammaProcess(0.25, -0.05, 0.3)
            # the best loss of each iteration of the optimizer, before the Levenberg–Marquardt polish, which would take every run to the minimum
            losses = Float64[]
            options(iterations) = Optim.Options(; iterations, callback = state -> (push!(losses, minimum(state.f_simplex)); false))
            short = calibrate_to(smkt, start, cm, CalibrationSettings(optimizer = NelderMead(), options = options(2)))
            @test short.diagnostics.iterations == 2 && last(losses) <= half_squares(smkt, start, cm) * (1 + 1e-12)   # two iterations do not improve on the start
            of_short = last(losses)
            full = calibrate_to(smkt, start, cm, CalibrationSettings(optimizer = NelderMead(), options = options(100)))
            @test full.diagnostics.iterations <= 100 && last(losses) < of_short
            @test max(short.diagnostics.loss, full.diagnostics.loss) < last(losses)
        end

        # The calibration ends where the gradient of the loss vanishes, and its derivatives with
        # respect to the market, the quotes, the spot, the dividends and the zero rates (#75), are those of the implicit function
        # theorem: against central differences of recalibrations, and the
        # whole Jacobian against the formula ∂p*/∂x = -H⁻¹ ∂ₓ∇ₚL. Lewis for VG: the Cos derivatives of FinancialFFT are not
        # those of its values where its series converges slowly (the truncation range is held constant).
        @testset "Stationary and differentiable in the market / $name" for (name, truth, start, method) in (("BlackScholes", BlackScholesProcess(0.2), BlackScholesProcess(0.3), CosMethod(1024)), ("VarianceGamma", VarianceGammaProcess(0.2, -0.1, 0.2), VarianceGammaProcess(0.25, -0.05, 0.3), LewisMethod(100.0, 4001)))
            progress("Stationary and differentiable in the market / $name")
            exact = synthetic_market(truth, method)
            surface, T = exact.surface, Tuple(exact.surface.T)
            n, m = length(surface), length(T)
            # quotes that no model of the family fits exactly
            vols = exact.vols .* (1 .+ 0.01 .* sin.(1:n))
            # the market, flat: the derivatives have a column per quote, then the spot, a dividend and a rate per maturity. The curves from tuples: the number
            # of their nodes is in their type, so that the calls are inferred
            x0 = [vols; exact.und.S0; fill(0.0, m); fill(0.01, m)]
            curve(x, offset) = FinancialMonteCarlo.ImpliedCurve(ntuple(i -> x[offset+i], Val(3)), T)
            und_at(x) = Underlying(x[n+1], curve(x, n + 1))
            rate_at(x) = ZeroRate(curve(x, n + 1 + 3))
            at(x) = (und = und_at(x), rate = rate_at(x), surface = surface, vols = x[1:n])
            # the loss as a function of the parameters and of the market, written with pricer and implied_vols
            L(q, x) = half_squares(at(x), FinancialMonteCarlo.with_parameters(start, q), method)
            res = calibrate_to(at(x0), start, method)
            p = parameters(res.model)
            @test res.diagnostics.loss ≈ L(p, x0)
            @test norm(ForwardDiff.gradient(q -> L(q, x0), p)) < 1e-9
            # not with at(x): Enzyme refuses a tuple that has the surface, a constant, beside the active numbers
            calibrated(x, settings...) = parameters(calibrate(start, und_at(x), rate_at(x), method, surface, x[1:n], settings...).model)
            J = ForwardDiff.jacobian(calibrated, x0)
            H = ForwardDiff.hessian(q -> L(q, x0), p)
            # the market inside, the parameters outside (the other way round needs FinancialToolbox 0.8.11)
            ∂g_∂x = transpose(ForwardDiff.jacobian(q -> ForwardDiff.gradient(x -> L(q, x), x0), p))
            @test J ≈ -(H \ ∂g_∂x) rtol = 1e-9
            # reverse mode, and a lazy cotangent (sum)
            w = collect(1.0:length(p))
            exact_gradient = transpose(J) * w
            @test Zygote.gradient(x -> dot(w, calibrated(x)), x0)[1] ≈ exact_gradient rtol = 1e-10
            @test Zygote.gradient(x -> sum(calibrated(x)), x0)[1] ≈ vec(sum(J; dims = 1)) rtol = 1e-10
            mc = AutoMooncake(; config = nothing)
            enzyme(mode) = AutoEnzyme(; mode, function_annotation = Enzyme.Const)
            @testset "$(nameof(typeof(backend)))" for backend in (mc, enzyme(Enzyme.Reverse))
                @test DI.gradient(x -> dot(w, calibrated(x)), backend, x0) ≈ exact_gradient rtol = 1e-10
            end
            # other backends inside, for the conditions and for how they are differentiated in the market. Enzyme's gradient comes as its TupleArray
            # (JuliaDiff/DifferentiationInterface.jl#754), converted (#61).
            inside(settings) = Zygote.gradient(x -> dot(w, calibrated(x, settings)), x0)[1]
            @test inside(CalibrationSettings(hessian_backend = AutoForwardDiff())) ≈ exact_gradient rtol = 1e-10
            # finite differences everywhere, the default without ForwardDiff: the Hessian of the loss is a difference of differences, whose error (1e-7) the conditioning of
            # the calibration multiplies: 1e-7 on Black–Scholes, 5e-3 on Variance Gamma. With the default step of the outer one its noise was as large as the derivatives.
            finite = AutoFiniteDiff()
            everywhere = CalibrationSettings(autodiff = finite, polish_backend = finite, conditions_backend = finite, hessian_backend = finite)
            @test inside(everywhere) ≈ exact_gradient rtol = (name == "BlackScholes" ? 1e-5 : 2e-2) atol = 1e-8
            if name == "BlackScholes"
                @test DI.gradient(x -> dot(w, calibrated(x)), enzyme(Enzyme.Forward), x0) ≈ exact_gradient rtol = 1e-10
                @test inside(CalibrationSettings(conditions_backend = enzyme(Enzyme.Forward))) ≈ exact_gradient rtol = 1e-10
            end
            # recalibrating agrees: a quote, the spot, the dividend and the rate of a maturity. The bumps of 1e-6 are far below
            # the tolerance of the first stage: the polish brings each solution to its own optimum.
            recalibrate(i, h) = calibrated(x0 .+ h .* (eachindex(x0) .== i))
            for i in (length(surface.K[1]) + 3, n + 1, n + 3, n + m + 3), h in (1e-4, 1e-6) .* (i == n + 1 ? exact.und.S0 : 1)
                @test J[:, i] ≈ (recalibrate(i, h) - recalibrate(i, -h)) / 2h rtol = 1e-3 atol = 1e-9   # zeros for Black–Scholes, but for the quotes
            end
            # another calibration from the solution: the same, in fewer evaluations, and the same derivatives
            settings, evaluations = counting_settings(start)
            calibrate_to(at(x0), start, method, settings)
            from_start, evaluations[] = evaluations[], 0
            again = calibrate_to(at(x0), res.model, method, settings)
            @test evaluations[] < from_start
            @test parameters(again.model) ≈ p rtol = 1e-8
            @test ForwardDiff.jacobian(x -> parameters(calibrate_to(at(x), res.model, method).model), x0) ≈ J rtol = 1e-6
        end

        # The quotes of the next day: from the last solution, fewer evaluations than from scratch
        @testset "A calibration on the next market" begin
            progress("A calibration on the next market")
            method = LewisMethod(100.0, 4001)
            start = VarianceGammaProcess(0.25, -0.05, 0.3)
            res = calibrate_to(synthetic_market(VarianceGammaProcess(0.2, -0.1, 0.2), method), start, method)
            # a shorter surface, its spot moved
            next = synthetic_market(VarianceGammaProcess(0.21, -0.11, 0.19), method; S0 = 101.0, T = [1.0, 2.0], strikes = [collect(80.0:10.0:120.0), collect(70.0:10.0:130.0)])
            settings, evaluations = counting_settings(start)
            scratch = calibrate_to(next, start, method, settings)
            from_scratch, evaluations[] = evaluations[], 0
            res1 = calibrate_to(next, res.model, method, settings)
            @test evaluations[] < from_scratch
            @test parameters(res1.model) ≈ parameters(scratch.model) rtol = 1e-6
            @test !occursin("volatilities", sprint(show, res)) && occursin("VarianceGammaProcess(σ = ", sprint(show, res))
        end

        @testset "Shifted LogNormalMixture / Analytic" begin
            progress("Shifted LogNormalMixture / Analytic")
            smkt = synthetic_market(ShiftedProcess(LogNormalMixture((0.15, 0.3), (0.5,)), -0.1), AnalyticMethod())
            start = ShiftedProcess(LogNormalMixture((0.2, 0.25), (0.4,)), -0.05)
            @test calibrate_to(smkt, start, AnalyticMethod()).diagnostics.loss < half_squares(smkt, start, AnalyticMethod()) / 10
        end
    end
end
