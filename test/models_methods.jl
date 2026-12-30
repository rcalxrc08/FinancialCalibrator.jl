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

# one of two arrays, chosen at run time: whether the result is a constant is not known to Enzyme when it compiles
@noinline one_of(use, a, b) = use ? a : b
# the quotes of each maturity, from all of them
per_maturity(v, ranges) = [v[r] for r in ranges]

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
            # reverse mode, and a lazy cotangent (sum): ImplicitDifferentiation must not insist on the type it prepared the pullback with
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
            @test inside(CalibrationSettings(implicit_backends = (x = mc, y = AutoForwardDiff()))) ≈ exact_gradient rtol = 1e-10
            # finite differences everywhere, the default without ForwardDiff: the Hessian of the loss is a difference of differences, whose error (1e-7) the conditioning of
            # the calibration multiplies: 1e-7 on Black–Scholes, 5e-3 on Variance Gamma. With the default step of the outer one its noise was as large as the derivatives.
            finite = AutoFiniteDiff()
            everywhere = CalibrationSettings(autodiff = finite, polish_backend = finite, conditions_backend = finite, implicit_backends = (x = finite, y = finite))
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

    # Zygote and Mooncake differentiate the loss through rules that run its try themselves (#40): a zero gradient where
    # it is Inf, and as autodiff of calibrate, whose LBFGS line search reaches parameters that cannot be priced on DAX.
    # The degenerate DAX optimum of the mixture (the Bachelier limit) leaves each backend at its own local minimum, which
    # differs between machines (on Linux CI Zygote and Mooncake ended above ForwardDiff): on DAX only a finite loss is
    # checked, and the convergence on quotes generated by a known mixture, whose optimum is unique (#41).
    @testset "Reverse backends through the try of the loss (#40)" begin
        progress("Reverse backends through the try of the loss (#40)")
        bs = BlackScholesProcess(0.2)
        negative = Parametrization(x -> -x, p -> [p.σ])
        model = ShiftedProcess(LogNormalMixture((0.2, 0.35), (0.5,)), 0.05)
        gradient(autodiff) = start_of_search(market, model, AnalyticMethod(); autodiff).gradient
        reference = gradient(AutoForwardDiff())
        # quotes of a known mixture on the DAX strikes and maturities
        truth = ShiftedProcess(LogNormalMixture((0.15, 0.3), (0.6,)), 0.1)
        smkt = with_quotes_of(market, truth, AnalyticMethod())
        @testset "$(nameof(typeof(backend)))" for backend in (AutoZygote(), AutoMooncake(; config = nothing))
            progress("Reverse backends through the try of the loss / $(nameof(typeof(backend)))")
            @test gradient(backend) ≈ reference rtol = 1e-12
            @test start_of_search(market, bs, AnalyticMethod(); autodiff = backend, parametrization = negative) == (loss = Inf, gradient = [0.0])
            # a bug propagates, it is not an Inf loss (#78)
            @test_throws MethodError start_of_search(market, bs, NoPricer(); autodiff = backend)
            # Mooncake keeps the rule of the loss and reuses it (#41): the same gradient again, after the failures above
            @test gradient(backend) ≈ reference rtol = 1e-12
            settings = CalibrationSettings(optimizer = LBFGS(), autodiff = backend)
            @test isfinite(calibrate_to(market, model, AnalyticMethod(), settings).diagnostics.loss)
            synthetic = calibrate_to(smkt, model, AnalyticMethod(), settings)
            @test synthetic.diagnostics.loss < 1e-20
            @test parameters(synthetic.model) ≈ parameters(truth) rtol = 1e-8
        end
    end

    # Enzyme on Heston with CosMethod (#41): as autodiff of calibrate since FinancialFFT 0.6.3 (group 1, the Cos nodes
    # were a float range); in Float32 too since Enzyme 0.13.222, which fixed sqrt and inv of a ComplexF32
    # (EnzymeAD/Enzyme.jl#4108, group 7; before it the loss threw a DomainError).
    @testset "Enzyme on Heston / Cos (#41)" begin
        progress("Enzyme on Heston / Cos (#41)")
        method = CosMethod(1024)
        truth = HestonProcess(0.3, 0.2, 0.0, 1.5, -0.6, 0.04)
        start = HestonProcess(0.25, 0.25, 0.0, 1.0, -0.5, 0.05)
        hmkt = with_quotes_of(market, truth, method)
        enzyme(mode) = AutoEnzyme(; mode, function_annotation = Enzyme.Const)
        modes = (Enzyme.Forward, Enzyme.Reverse)
        reference = start_of_search(hmkt, start, method).gradient
        @testset "$mode" for mode in modes
            @test start_of_search(hmkt, start, method; autodiff = enzyme(mode)).gradient ≈ reference rtol = 1e-10
            # the Jacobian of the volatility errors: the refinement from the first iteration of the optimizer, which ends at the model of the quotes with the right one only
            settings = CalibrationSettings(optimizer = LBFGS(), options = Optim.Options(iterations = 5), autodiff = enzyme(Enzyme.Forward), polish_backend = enzyme(mode))
            res = calibrate_to(hmkt, start, method, settings)
            @test res.diagnostics.loss < 1e-20
            @test parameters(res.model) ≈ parameters(truth) rtol = 1e-6
        end
        res = calibrate_to(hmkt, start, method, CalibrationSettings(optimizer = LBFGS(), autodiff = enzyme(Enzyme.Forward)))
        @test res.diagnostics.loss < 1e-20
        @test parameters(res.model) ≈ parameters(truth) rtol = 1e-6
        # Float32 on a flat dividend
        market32 = merge(dax(Float32), (und = Underlying(Float32(market.und.S0), Float32(FinancialMonteCarlo.integral(market.und.d, 1.0))), vols = Float32.(hmkt.vols)))
        start32 = HestonProcess(0.25f0, 0.25f0, 0.0f0, 1.0f0, -0.5f0, 0.05f0)
        reference = start_of_search(market32, start32, method).gradient
        @testset "Float32, $mode" for mode in modes
            @test start_of_search(market32, start32, method; autodiff = enzyme(mode)).gradient ≈ reference rtol = 1e-3
        end
        # the shifted mixture in Float32, Enzyme reverse without runtime activity (#41 item 9): the prices of the
        # maturities went through the closure of a comprehension, which Enzyme rejected in Float32; the closed-form loss
        # takes the same path since #61 (its scalar loop is gone)
        slnm32 = ShiftedProcess(LogNormalMixture((0.2f0, 0.35f0), (0.5f0,)), 0.05f0)
        @test start_of_search(market32, slnm32, AnalyticMethod(); autodiff = enzyme(Enzyme.Reverse)).gradient ≈ start_of_search(market32, slnm32, AnalyticMethod()).gradient rtol = 1e-4
        polished(backend) = calibrate_to(market32, BlackScholesProcess(0.2f0), AnalyticMethod(), CalibrationSettings(polish_backend = backend)).model.σ
        @test polished(enzyme(Enzyme.Reverse)) ≈ polished(AutoForwardDiff()) rtol = 1e-6
    end

    @testset "Derivatives through calibrate, the other backends (#129)" begin
        progress("Derivatives through calibrate, the other backends")
        (; und, rate, surface, vols) = dax()
        nodes = Tuple(surface.T)
        # from tuples: the number of nodes is in the type of a curve, and Enzyme asks for runtime activity where a call is not inferred
        curve(z, offset) = FinancialMonteCarlo.ImpliedCurve(ntuple(i -> z[offset+i], Val(9)), nodes)
        weighted(model) = sum(abs2, FinancialMonteCarlo.parameter_vector(FinancialMonteCarlo.get_parameters(model)))
        reverse = (AutoZygote(), AutoMooncake(; config = nothing), AutoEnzyme(; mode = Enzyme.Reverse, function_annotation = Enzyme.Const))
        enzyme_forward = AutoEnzyme(; mode = Enzyme.Forward, function_annotation = Enzyme.Const)
        close(a, b) = maximum(abs, a - b) <= 1e-8 * maximum(abs, b)
        @testset "$(nameof(typeof(model)))" for (model, method) in ((BlackScholesProcess(0.2), AnalyticMethod()), (HestonProcess(0.3, 0.2, 0.0, 1.5, -0.6, 0.04), CosMethod(512)))
            start = calibrate(model, und, rate, method, surface, vols).model
            in_quotes(v) = weighted(calibrate(start, und, rate, method, surface, v).model)
            in_numbers(z) = weighted(calibrate(start, Underlying(z[1], z[2]), ZeroRate(z[3]), method, surface, vols).model)
            in_curves(z) = weighted(calibrate(start, Underlying(und.S0, curve(z, 0)), ZeroRate(curve(z, 9)), method, surface, vols).model)
            z0, c0 = [und.S0, 0.03, 0.01], [collect(values(und.d)); collect(values(rate.r))]
            @testset "$name" for (name, f, x) in (("quotes", in_quotes, vols), ("spot, dividend, rate", in_numbers, z0), ("curves", in_curves, c0))
                reference = ForwardDiff.gradient(f, x)
                @testset "$(nameof(typeof(backend)))" for backend in reverse
                    @test close(DI.gradient(f, backend, x), reference)
                end
                dx = cos.(eachindex(x)) .* x
                @test isapprox(only(DI.pushforward(f, enzyme_forward, x, (dx,))), dot(reference, dx); rtol = 1e-8)
            end
        end
    end

    # From a script: global variables, so that Julia calls calibrate at run time and Enzyme differentiates it on its own, not inlined in the function of the user. Its
    # result has the diagnostics, constants, beside the derivatives of the model.
    @testset "Enzyme from a script (#129)" begin
        progress("Enzyme from a script")
        script = Module(:Script)
        Core.eval(script, :(using FinancialCalibrator, FinancialMonteCarlo))
        (; und, rate, surface, vols) = dax()
        start = calibrate(BlackScholesProcess(0.2), und, rate, AnalyticMethod(), surface, vols).model
        for (name, value) in pairs((; und, rate, surface, start, method = AnalyticMethod(), per_maturity, ranges = [(i-length(k)+1):i for (i, k) in zip(cumsum(length.(surface.K)), surface.K)]))
            Core.eval(script, :($name = $value))
        end
        flat = Core.eval(script, :(v -> calibrate(start, und, rate, method, surface, v).model.σ))
        # the quotes as a vector for each maturity: so are the volatilities of the diagnostics
        by_maturity = Core.eval(script, :(v -> calibrate(start, und, rate, method, surface, per_maturity(v, ranges)).model.σ))
        for f in (flat, by_maturity)
            reference = Base.invokelatest(ForwardDiff.gradient, f, vols)
            @test Base.invokelatest(DI.gradient, f, AutoEnzyme(; mode = Enzyme.Reverse, function_annotation = Enzyme.Const), vols) ≈ reference rtol = 1e-10
            @test Base.invokelatest(DI.gradient, f, AutoEnzyme(; mode = Enzyme.Forward, function_annotation = Enzyme.Const), vols) ≈ reference rtol = 1e-10
        end
    end

    @testset "Derivatives through calibrate, quotes constant at run time (#129, #127)" begin
        progress("Derivatives through calibrate, quotes constant at run time")
        (; und, rate, surface, vols) = dax()
        start = calibrate(BlackScholesProcess(0.2), und, rate, AnalyticMethod(), surface, vols).model
        sigma(v) = calibrate(start, und, rate, AnalyticMethod(), surface, v).model.σ
        quotes = copy(vols)
        price(q, v, constant) = q[1] * sigma(one_of(constant, v, q[end] .* v))
        in_scale = dot(ForwardDiff.gradient(sigma, vols), vols)
        @testset "constant: $constant, $mode, $n inputs" for constant in (true, false), mode in (Enzyme.Reverse, Enzyme.Forward), n in 1:2
            in_quotes = constant ? 0.0 : in_scale
            exact = n == 1 ? [start.σ + in_quotes] : [start.σ, in_quotes]
            @test collect(first(Enzyme.gradient(Enzyme.set_runtime_activity(mode), Enzyme.Const(price), ones(n), Enzyme.Const(quotes), Enzyme.Const(constant)))) ≈ exact rtol = 1e-8
            @test quotes == vols
        end
    end

    # the price of an Asian option by Monte Carlo with the calibrated model: one function of the quotes for Enzyme and Mooncake
    @testset "An exotic through calibrate (#129)" begin
        progress("An exotic through calibrate")
        (; und, rate, surface, vols) = dax()
        method, mc, asian = CosMethod(512), MonteCarloConfiguration(2_000, 20), AsianFixedStrikeOption(1.0, und.S0)
        start = calibrate(HestonProcess(0.3, 0.2, 0.0, 1.5, -0.6, 0.04), und, rate, method, surface, vols).model
        price(v) = pricer(calibrate(start, und, rate, method, surface, v).model, und, rate, mc, asian)
        reference = ForwardDiff.gradient(price, vols)
        @testset "$(nameof(typeof(backend)))" for backend in (AutoMooncake(; config = nothing), AutoEnzyme(; mode = Enzyme.Reverse, function_annotation = Enzyme.Const))
            @test maximum(abs, DI.gradient(price, backend, vols) - reference) <= 1e-8 * maximum(abs, reference)
        end
    end
end
