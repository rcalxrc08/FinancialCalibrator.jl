@testset "FinancialCalibrator" begin
    progress("FinancialCalibrator")
    @testset "Data retrieval and adaptation" begin
        progress("Data retrieval and adaptation")
        id = CalibrationID("Dax", "22Aug2016", "EUR")
        raw = retriever(id, IOFileInputStrategy())
        @test raw isa RawMarketData
        # the same id by keywords or with a Date; swapped or malformed arguments fail at once (#6)
        @test CalibrationID(currency = "EUR", underlying = "Dax", refDate = "22Aug2016") == id
        @test CalibrationID("Dax", Date(2016, 8, 22), "EUR") == id
        @test_throws ArgumentError CalibrationID("22Aug2016", "Dax", "EUR")
        @test_throws ArgumentError CalibrationID("Dax", "2016-08-22", "EUR")
        @test_throws ArgumentError CalibrationID("EUR", "22Aug2016", "Dax")

        (; und, rate, surface, vols, dates) = adapter(raw; min_vega = 0)
        @test und isa FinancialMonteCarlo.AbstractUnderlying && rate isa FinancialMonteCarlo.AbstractZeroRateCurve
        @test surface isa FinancialMonteCarlo.EuropeanOptionSurface
        @test und.S0 > 0
        @test length(surface.K) == length(surface.isCall) == length(surface.T) == length(dates)
        @test length(vols) == length(surface) == sum(length, surface.K)
        # a smile per maturity (#25): on DAX every maturity has the same 12 strikes
        @test all(length(K) == 12 for K in surface.K) && all(K == first(surface.K) for K in surface.K)
        @test all(issorted, surface.K)
        @test all(isfinite(FinancialMonteCarlo.integral(curve, t)) for curve in (und.d, rate.r), t in surface.T)
        @test issorted(surface.T)
        @test all(0.1 .< surface.T .< 5.0)
        @test all(vols .> 0)
    end

    # A strike grid per maturity (#25): the surface holds the strikes and the call flags of each maturity (ArraysOfArrays, one flat vector each), and the quotes
    # enter the loss and the derivatives flat, maturity by maturity.
    @testset "A strike grid per maturity" begin
        progress("A strike grid per maturity")
        S0, r, d = 100.0, 0.01, 0.02
        und, rate = FinancialMonteCarlo.Underlying(S0, d), ZeroRate(r)
        T = [0.25, 1.0, 2.0]
        # the short maturity narrower (but for a strike far out of the money, of low vega), the long one wider
        K = [[90.0, 95.0, 100.0, 105.0, 150.0], [80.0, 90.0, 100.0, 110.0, 120.0], [60.0, 70.0, 80.0, 90.0, 100.0, 110.0, 120.0, 140.0]]
        smile(t, k) = 0.2 + 0.1 * log(k / S0)^2 / sqrt(t) - 0.02 * log(k / S0)
        V = [smile.(t, k) for (t, k) in zip(T, K)]
        surface = FinancialMonteCarlo.EuropeanOptionSurface(T, K, [k .>= S0 * exp((r - d) * t) for (t, k) in zip(T, K)])
        vols = reduce(vcat, V)
        n = length(vols)
        model = BlackScholesProcess(0.2)
        market = (; und, rate, surface, vols)
        # every quote in the loss, each at its own strike and maturity
        flat = fill(0.25, n)
        bs = (; und, rate, surface, vols = flat)
        @test start_of_search(bs, BlackScholesProcess(0.3), AnalyticMethod()).loss ≈ n * 0.05^2 / 2 rtol = 1e-12
        @test start_of_search(market, model, AnalyticMethod()).loss ≈ sum(abs2, 0.2 .- vols) / 2 rtol = 1e-12
        # the quotes flat or shaped as the surface; any other number of quotes is rejected
        @test calibrate(model, und, rate, AnalyticMethod(), surface, V).model == calibrate_to(market, model, AnalyticMethod()).model
        @test_throws DimensionMismatch calibrate(model, und, rate, AnalyticMethod(), surface, vols[2:end])
        @test_throws DimensionMismatch calibrate(model, und, rate, AnalyticMethod(), surface, V[1:2])
        @test_throws DimensionMismatch calibrate(model, und, rate, AnalyticMethod(), surface, [V[1], V[2][1:4], V[3]])
        # as many quotes as the surface, but of other maturities
        @test_throws DimensionMismatch calibrate(model, und, rate, AnalyticMethod(), surface, [V[2], V[1][1:4], [V[1][5]; V[3]]])
        # the calibration recovers a Black and Scholes surface, and the volatilities of the model have the shape of the quotes
        res = calibrate(model, und, rate, AnalyticMethod(), surface, [fill(0.25, length(k)) for k in K])
        @test res.model.σ ≈ 0.25 rtol = 1e-8
        @test length.(res.diagnostics.volatilities) == length.(K)
        @test flatview(res.diagnostics.volatilities) ≈ flat rtol = 1e-8
        # a model in Float64 on a market in Float32: the result in the type of the parameters, the volatilities converted
        surface32 = FinancialMonteCarlo.EuropeanOptionSurface(Float32.(T), [Float32.(k) for k in K], [collect(c) for c in surface.isCall])
        res64 = calibrate(model, FinancialMonteCarlo.Underlying(100.0f0, 0.02f0), ZeroRate(0.01f0), AnalyticMethod(), surface32, Float32.(flat))
        @test res64.model isa BlackScholesProcess{Float64}
        @test res64.model.σ ≈ 0.25 rtol = 1e-5
        @test res64.diagnostics.loss isa Float64 && res64.diagnostics.volatilities isa Vector{Float64}
        # without the quote of low vega
        kept, kept_vols = reliable_quotes(und, rate, surface, V)
        @test kept.K[1] == K[1][1:4] && kept.K[2] == K[2] && kept.K[3] == K[3]
        @test length.(kept_vols) == length.(kept.K) && flatview(kept_vols) == vols[[1:4; 6:n]]
        reliable = (; und, rate, surface = kept, vols = flatview(kept_vols))
        res = calibrate_to(reliable, model, AnalyticMethod())
        @test res.model.σ ≈ sum(reliable.vols) / (n - 1) rtol = 1e-8
        @test maximum(abs, res.diagnostics.volatilities - model_volatilities(reliable, res.model, AnalyticMethod())) <= 1e-9
        # the derivatives of the calibrated volatility: on Black–Scholes every quote weighs the same, and the spot, the dividend and the rate nothing
        calibrated(x) = calibrate(model, FinancialMonteCarlo.Underlying(x[n], x[n+1]), ZeroRate(x[n+2]), AnalyticMethod(), kept, x[1:(n-1)]).model.σ
        x0 = [reliable.vols; S0; d; r]
        g = ForwardDiff.gradient(calibrated, x0)
        @test g[1:(n-1)] ≈ fill(1 / (n - 1), n - 1) rtol = 1e-8
        @test norm(g[n:end]) < 1e-10
        @test Zygote.gradient(calibrated, x0)[1] ≈ g rtol = 1e-10
        # the result is numbers (#97): it goes to a file and comes back
        file = IOBuffer()
        serialize(file, res)
        saved = deserialize(seekstart(file))
        @test saved.model == res.model && saved.diagnostics == res.diagnostics
    end

    # The loss prices the options as pricer does, with the call flags of the surface (#56, D-018, D-037): closed form, COS and Lewis. And the implied volatilities of
    # prices, what calibrate takes when the quotes are prices.
    @testset "Option surfaces (#56)" begin
        progress("Option surfaces (#56)")
        market = dax()
        @testset "$(nameof(typeof(model))) / $(nameof(typeof(method)))" for (model, method) in ((BlackScholesProcess(0.2), AnalyticMethod()), (HestonProcess(0.3, 0.2, 0.0, 1.5, -0.6, 0.04), CosMethod(256)), (VarianceGammaProcess(0.2, -0.1, 0.2), LewisMethod(100.0, 4001)))
            @test start_of_search(market, model, method).loss ≈ half_squares(market, model, method) rtol = 1e-9
        end
        @test maximum(abs, model_volatilities(dax(; min_vega = 0), BlackScholesProcess(0.2), AnalyticMethod()) .- 0.2) < 1e-10
        # a surface with a constant rate, prices by maturity, and Float32 kept
        small = FinancialMonteCarlo.EuropeanOptionSurface([0.5f0, 1.0f0], [[90.0f0, 110.0f0], [80.0f0, 100.0f0, 120.0f0]], [[false, true], [false, true, true]])
        und32, rate32 = FinancialMonteCarlo.Underlying(100.0f0, 0.0f0), ZeroRate(0.01f0)
        prices = pricer(BlackScholesProcess(0.2f0), und32, rate32, AnalyticMethod(), small)
        from_prices = implied_vols(und32, rate32, small, prices)
        @test from_prices isa Vector{Float32} && maximum(abs, from_prices .- 0.2f0) < 1.0f-5
        by_maturity = implied_vols(und32, rate32, small, [prices[1:2], prices[3:5]])
        @test length.(by_maturity) == [2, 3] && flatview(by_maturity) == from_prices
        @test_throws DimensionMismatch implied_vols(und32, rate32, small, prices[2:end])
        @test_throws DimensionMismatch implied_vols(und32, rate32, small, [prices[1:3], prices[4:5]])
    end

    @testset "Shifted lognormal mixture pricer" begin
        progress("Shifted lognormal mixture pricer")
        S0, r, T = 100.0, 0.01, 1.0
        strikes = [80.0, 100.0, 120.0]
        und = FinancialMonteCarlo.Underlying(S0, 0.03)
        model = ShiftedProcess(LogNormalMixture((0.2, 0.25), (0.5,)), -0.1)
        zr = ZeroRate(r)
        calls = FinancialMonteCarlo.EuropeanOptionSmile(T, strikes, fill(true, 3))
        puts = FinancialMonteCarlo.EuropeanOptionSmile(T, strikes, fill(false, 3))
        pc = pricer(model, und, zr, AnalyticMethod(), calls)
        pp = pricer(model, und, zr, AnalyticMethod(), puts)
        @test length(pc) == 3
        @test all(pc .> 0)
        @test issorted(pc, rev = true)  # call prices decrease in strike
        # put-call parity
        @test pc .- pp ≈ S0 * exp(-0.03 * T) .- strikes .* exp(-r * T)
        # a single option agrees with the smile
        @test pricer(model, und, zr, AnalyticMethod(), FinancialMonteCarlo.EuropeanOption(T, 100.0)) ≈ pc[2]
        # and with the mixture of Black and Scholes prices on the shifted spot and strike
        shift = -0.1 * S0 * exp((r - 0.03) * T)
        mixture(K, isCall) = 0.5 * blsprice(1.1 * S0, K - shift, r, T, 0.2, 0.03, isCall) + 0.5 * blsprice(1.1 * S0, K - shift, r, T, 0.25, 0.03, isCall)
        @test pc ≈ mixture.(strikes, true) rtol = 1e-12
        @test pp ≈ mixture.(strikes, false) rtol = 1e-12
        # a positive shift and a strike below it: the call is a forward, the put is worthless
        up = ShiftedProcess(LogNormalMixture((0.2, 0.25), (0.5,)), 0.5)
        low = FinancialMonteCarlo.EuropeanOptionSmile(T, [10.0, 10.0], [true, false])
        @test pricer(up, und, zr, AnalyticMethod(), low) ≈ [S0 * exp(-0.03 * T) - 10.0 * exp(-r * T), 0.0]
        # a shift that leaves no mixture
        @test_throws DomainError pricer(ShiftedProcess(LogNormalMixture((0.2, 0.25), (0.5,)), 1.0), und, zr, AnalyticMethod(), calls)
        # the number of components is in the type of the model (tuples): the prices are inferred
        @test (@inferred pricer(model, und, zr, AnalyticMethod(), calls)) == pc
        @test (@inferred pricer(model, und, zr, AnalyticMethod(), FinancialMonteCarlo.EuropeanOption(T, 100.0))) ≈ pc[2]
        # no shift: the mixture itself; one component: the displaced diffusion
        mixture_model = LogNormalMixture((0.2, 0.25), (0.5,))
        @test pricer(mixture_model, und, zr, AnalyticMethod(), calls) ≈ pricer(ShiftedProcess(mixture_model, 0.0), und, zr, AnalyticMethod(), calls) rtol = 1e-14
        displaced = ShiftedProcess(BlackScholesProcess(0.2), -0.1)
        @test pricer(displaced, und, zr, AnalyticMethod(), calls) ≈ pricer(ShiftedProcess(LogNormalMixture((0.2, 0.2), (0.5,)), -0.1), und, zr, AnalyticMethod(), calls) rtol = 1e-12
        # the Monte Carlo of FinancialMonteCarlo simulates the Brigo–Mercurio local volatility, whose European prices are
        # these closed forms: a calibrated mixture prices exotics by Monte Carlo consistently (#30)
        sobol = MonteCarloConfiguration(2^14, 50; sampling = FinancialMonteCarlo.SobolMC())
        @test pricer(model, und, zr, sobol, calls) ≈ pc atol = 0.05
        # the kernel itself (Zygote pullback inferred, gradients against ForwardDiff) is tested in FinancialClosedForms
    end

    @testset "Black and Scholes, closed form" begin
        progress("Black and Scholes, closed form")
        S0, r, d, T, σ = 100.0, 0.01, 0.03, 1.0, 0.2
        und = FinancialMonteCarlo.Underlying(S0, d)
        bs = BlackScholesProcess(σ)
        strikes = collect(40.0:10.0:250.0)
        for isCall in (true, false)
            smile = FinancialMonteCarlo.EuropeanOptionSmile(T, strikes, fill(isCall, length(strikes)))
            @test (@inferred pricer(bs, und, ZeroRate(r), AnalyticMethod(), smile)) ≈ blsprice.(S0, strikes, r, T, σ, d, isCall) rtol = 1e-12
        end
        # a shifted lognormal mixture with no shift and equal volatilities is Black and Scholes
        smile = FinancialMonteCarlo.EuropeanOptionSmile(T, strikes, strikes .>= S0)
        @test pricer(ShiftedProcess(LogNormalMixture((σ, σ), (0.3,)), 0.0), und, ZeroRate(r), AnalyticMethod(), smile) ≈ pricer(bs, und, ZeroRate(r), AnalyticMethod(), smile) rtol = 1e-12
        # far out of the money, where 1 + erf cancels: the implied volatility is still recovered
        far = FinancialMonteCarlo.EuropeanOptionSmile(T, [20.0, 400.0], [false, true])
        prices = pricer(bs, und, ZeroRate(r), AnalyticMethod(), far)
        @test all(prices .> 0)
        @test blsimpv.(S0, [20.0, 400.0], r, T, prices, d, [false, true]) ≈ [σ, σ] rtol = 1e-6
        # calibration: the volatility of a Black and Scholes surface
        surface = FinancialMonteCarlo.EuropeanOptionSurface([0.5, 1.0, 2.0], fill(strikes[4:10], 3), [strikes[4:10] .>= S0 * exp((r - d) * t) for t in (0.5, 1.0, 2.0)])
        @test calibrate(bs, und, ZeroRate(r), AnalyticMethod(), surface, fill(0.25, 21)).model.σ ≈ 0.25 rtol = 1e-8
    end

    @testset "Calibration" begin
        progress("Calibration")
        market = dax()
        (; und, rate, surface, vols) = market

        @testset "Carr-Madan / NIG" begin
            progress("Carr-Madan / NIG")
            model = NormalInverseGaussianProcess(0.2, -0.03, 0.16)
            method = CarrMadanMethod(400.0, 14)
            prices = pricer(model, und, rate, method, surface)
            @test length(prices) == length(surface)
            @test all(prices .> 0)
            loss0 = half_squares(market, model, method)
            @test loss0 < 1e4
            res = calibrate_to(market, model, method)
            @test res.model isa NormalInverseGaussianProcess{Float64}
            @test res.diagnostics.loss <= loss0
            @test length(res.diagnostics.volatilities) == length(vols)
        end

        # Every AbstractMethod can calibrate (FinancialMonteCarlo 0.6): a Monte Carlo configuration, with the same seed at
        # every evaluation of the loss. On the strikes near the money and the longer maturities: far out of the money a few
        # thousand paths price zero, which the loss penalises.
        @testset "Monte Carlo / Black Scholes" begin
            progress("Monte Carlo / Black Scholes")
            all_quotes, m, k = dax(; min_vega = 0), 4:9, 4:9
            quotes = reshape(all_quotes.vols, 12, 9)
            near = (; und, rate, surface = FinancialMonteCarlo.EuropeanOptionSurface(all_quotes.surface.T[m], [all_quotes.surface.K[i][k] for i in m], [all_quotes.surface.isCall[i][k] for i in m]), vols = vec(quotes[k, m]))
            model = BlackScholesProcess(0.25)
            mc = MonteCarloConfiguration(2_000, 1; sampling = FinancialMonteCarlo.AntitheticMC())
            loss0 = half_squares(near, model, mc)
            @test loss0 < 1e4
            @test half_squares(near, model, mc) == loss0
            res = @test_logs (:warn, r"iteration limit") match_mode = :any calibrate_to(near, model, mc, CalibrationSettings(optimizer = Optim.NelderMead(), options = Optim.Options(iterations = 5)))
            @test res.diagnostics.loss <= loss0
        end

        # calibrate says when the optimizer stops at its iteration or time limit (#46), and the result keeps its status
        @testset "Optimizer at its limit" begin
            progress("Optimizer at its limit")
            bs = BlackScholesProcess(0.2)
            res = @test_logs calibrate_to(market, bs, AnalyticMethod())
            @test res.diagnostics.converged && res.diagnostics.iterations > 0
            limited(options; optimizer = Optim.NelderMead(), method = AnalyticMethod()) = calibrate_to(market, bs, method, CalibrationSettings(; optimizer, options))
            short = @test_logs (:warn, r"iteration limit") limited(Optim.Options(iterations = 2))
            @test !short.diagnostics.converged && short.diagnostics.iterations == 2
            @test short.model.σ ≈ res.model.σ rtol = 1e-8   # the refinement still reaches the optimum
            @test_logs (:warn, r"time limit") limited(Optim.Options(time_limit = 0.05, callback = _ -> (sleep(0.02); false)))
            # a line search that needs many losses per iteration gets the hint about the pricing method
            @test_logs (:warn, r"iteration limit.*inaccurate pricing method") match_mode = :any limited(Optim.Options(iterations = 1); optimizer = Optim.LBFGS(), method = WrongDerivative())
            # the default first stage (#33, #52, D-012): LBFGS when autodiff differentiates, Nelder–Mead with finite differences; an optimizer passed is used as
            # it is. Only an optimizer with derivatives has a gradient in its state.
            function with_gradient(; settings...)
                gradient = Ref(false)
                calibrate_to(market, bs, AnalyticMethod(), CalibrationSettings(; options = Optim.Options(callback = state -> (gradient[] = hasproperty(state, :g_x); true)), settings...))
                return gradient[]
            end
            @test with_gradient()
            @test !with_gradient(autodiff = AutoFiniteDiff())
            @test with_gradient(autodiff = AutoFiniteDiff(), optimizer = Optim.BFGS())
            @test !with_gradient(optimizer = Optim.NelderMead())
            fd = calibrate_to(market, bs, AnalyticMethod(), CalibrationSettings(autodiff = AutoFiniteDiff(), polish_backend = AutoFiniteDiff()))
            @test fd.model.σ ≈ res.model.σ rtol = 1e-8
        end

        # A Jacobian that leaves the domain where the residuals do not stops the polish instead of throwing (#33): ForwardDiff
        # 1 fails `sum(λ) <= 1` for mixture weights that sum to 1 in value with a positive partial, where Nelder–Mead takes
        # this mixture on DAX.
        @testset "Jacobian outside the domain" begin
            progress("Jacobian outside the domain")
            # the algorithm itself, internal: no quotes give a Jacobian that fails at a chosen point
            no_jacobian(x) = eltype(x) <: AbstractFloat ? x .- 1 : throw(DomainError(x, "outside the domain"))
            x, e = FC.levenberg_marquardt_and_errors(no_jacobian, [3.0, 2.0])
            @test x == [3.0, 2.0] && e == [2.0, 1.0]
            res = calibrate_to(market, ShiftedProcess(LogNormalMixture((0.2, 0.25, 0.3), (0.2, 0.3)), -0.1), AnalyticMethod())
            @test isfinite(res.diagnostics.loss)
        end

        # The polish learns the curvature of the residuals from its own Jacobians: 5 of them where the residuals at the
        # solution are of size 1 (13 with Gauss–Newton steps). It ends along a flat valley, e = exp(x₂) → 0, where it
        # took all of its 100 iterations (D-024). The algorithm itself, internal: these are residuals that no surface gives.
        @testset "Jacobians of the polish" begin
            progress("Jacobians of the polish")
            function polished(errors, x)
                jacobians = Ref(0)
                counted(x) = (jacobians[] += eltype(x) <: ForwardDiff.Dual; errors(x))
                return FC.levenberg_marquardt_and_errors(counted, x, errors(x))..., jacobians[]
            end
            for T in (Float64, Float32)
                curved(x) = [x[1] - x[2], x[1] + 2 * x[2] + x[1]^2 / 5 - 1, 1 + 2 * x[2]^2 / 5, (1 + x[2]) / 10]
                x, e, jacobians = polished(curved, T[0.4, 0.3])
                loss(x) = sum(abs2, curved(x)) / 2
                @test x isa Vector{T} && e == curved(x)
                @test norm(ForwardDiff.hessian(loss, x) \ ForwardDiff.gradient(loss, x)) < 16 * eps(T)
                @test jacobians <= 6
                valley(x) = [one(x[1]) / 10, x[1] - 1, exp(x[2]) / 1000]
                x, e, jacobians = polished(valley, T[0.9, 0.0])
                @test x[1] ≈ 1
                @test sum(abs2, e) ≈ T(0.01) rtol = sqrt(eps(T)) / 64
                @test jacobians <= 12
            end
        end

        # A calibration that starts from its solution, as in every derivative, polishes once: the sizes of CosMethod(1e-6), short after a step of 1e-8, grow without a second polish (#137). Counted by the
        # parametrization: the losses, their gradients and the Jacobians.
        @testset "From the solution" begin
            progress("From the solution")
            heston = HestonProcess(0.25, 0.25, 0.0, 1.0, -0.5, 0.05)
            solution = calibrate_to(market, heston, CosMethod(1e-6))
            settings, evaluations = counting_settings(heston)
            again = calibrate_to(market, solution.model, CosMethod(1e-6), settings)
            @test evaluations[] <= 16 # 23 with two polishes
            @test again.diagnostics.loss ≈ solution.diagnostics.loss rtol = 1e-8 # the sizes were chosen at another start: the prices are within 1e-6
            @test parameters(again.model) ≈ parameters(solution.model) rtol = 1e-6
        end

        # The polish tries no rejected step twice: from these starts of Kou it went through the same few steps in turn until its 100
        # iterations were over, in Float64 too (D-029). Counted by a parametrization, which sees every point.
        @testset "Rejected steps of the polish" begin
            progress("Rejected steps of the polish")
            for (T, start) in ((Float64, (0.1399235934874398, 1.588924841490483, 0.6167170010077083, 14.374314965657968, 11.24653046196999)), (Float32, (0.27145630337957155, 3.535932472475004, 0.6041615819026762, 20.20099899487118, 13.641554542309947)))
                model = KouProcess(T.(start)...)
                variables = default_parametrization(model)
                losses = Dict{Vector{T}, Int}()
                counted = Parametrization(x -> (eltype(x) === T && (losses[collect(x)] = get(losses, collect(x), 0) + 1); variables.to_params(x)), variables.from_params)
                res = calibrate_to(dax(T), model, CosMethod(T(1e-4)), CalibrationSettings(parametrization = counted))
                @test isfinite(res.diagnostics.loss)
                @test sum(values(losses)) - length(losses) <= 30   # 84 and 386 repeated losses, now 4 and 9
            end
        end

        # calibrate and the closed-form pricer are inferred: with_parameters is not, hence the function barrier in the loss.
        @testset "Inferred" begin
            progress("Inferred")
            slnm = ShiftedProcess(LogNormalMixture((0.2, 0.25, 0.3), (0.2, 0.3)), -0.1)
            strikes = collect(first(surface.K))
            smile = FinancialMonteCarlo.EuropeanOptionSmile(1.0, strikes, fill(true, length(strikes)))
            @test (@inferred pricer(slnm, und, ZeroRate(0.01), AnalyticMethod(), smile)) isa Vector{Float64}
            @test (@inferred pricer(slnm, und, ZeroRate(0.01), AnalyticMethod(), FinancialMonteCarlo.EuropeanOption(1.0, 100.0))) isa Float64
            few = CalibrationSettings(options = Optim.Options(iterations = 1, callback = _ -> true))
            for (model, method) in ((NormalInverseGaussianProcess(0.2, -0.03, 0.16), CosMethod(256)), (slnm, AnalyticMethod()), (BlackScholesProcess(0.2), CosMethod(256)), (HestonProcess(0.3, 0.2, 0.0, 1.5, -0.6, 0.04), CosMethod(256)))
                @test (@inferred calibrate(model, und, rate, method, surface, vols, few)).model isa typeof(model)
            end
            # with other variables, and with dual numbers in the quotes
            bs = BlackScholesProcess(0.2)
            @test (@inferred calibrate(bs, und, rate, CosMethod(256), surface, vols, CalibrationSettings(parametrization = Parametrization()))).model isa BlackScholesProcess{Float64}
            duals = ForwardDiff.Dual{Nothing}.(vols, 1.0)
            @test (@inferred calibrate(bs, und, rate, AnalyticMethod(), surface, duals)).model.σ isa eltype(duals)
        end

        # The loss as the optimizer sees it, value and gradient: half the squared volatility errors, Inf with a zero gradient where the parameters cannot be priced.
        @testset "The loss of the search" begin
            progress("The loss of the search")
            model = BlackScholesProcess(0.2)
            method = CosMethod(1024)
            # the quotes of tiny vega are left out by adapter (9 on this surface, at the short maturities and high strikes)
            @test length(dax(; min_vega = 0).vols) == length(vols) + 9
            # out of the money: puts below the forward, calls above
            @test all(!first(c) && last(c) for c in surface.isCall)
            # Black-Scholes prices invert to its own volatility, puts and calls alike
            @test start_of_search(market, model, method).loss ≈ sum(abs2, 0.2 .- vols) / 2 rtol = 1e-9
            @test start_of_search(market, model, method).gradient ≈ [sum(0.2 .- vols)] rtol = 1e-9
            # a price that is not positive: the loss is Inf there
            @test start_of_search(market, model, MonteCarloConfiguration(10, 1)) == (loss = Inf, gradient = [0.0])
            # nor one below its value for a volatility of zero, of a method too coarse for the options in the money
            @test start_of_search(calls_in_the_money(), model, TOO_COARSE) == (loss = Inf, gradient = [0.0])
            @test start_of_search(calls_in_the_money(), model, TOO_COARSE; autodiff = AutoZygote()) == (loss = Inf, gradient = [0.0])
            @test start_of_search(calls_in_the_money(), model, LewisMethod(100.0, 4001)).loss < 1e-10
            # parameters the model rejects (a DomainError of its constructor) too; any other exception propagates (#3)
            negative = Parametrization(x -> -x, p -> [p.σ])
            @test start_of_search(market, model, method; parametrization = negative) == (loss = Inf, gradient = [0.0])
            @test_throws MethodError calibrate_to(market, model, NoPricer())
            # where only the derivatives fail, the values are priced: the exception propagates instead of a zero
            # gradient (#42); where the values cannot be priced, still Inf and a zero gradient
            finite_differences(method) = start_of_search(market, model, method; autodiff = AutoFiniteDiff())
            @test finite_differences(DerivativeFails()).loss ≈ finite_differences(AnalyticMethod()).loss rtol = 1e-13   # the same prices
            @test_throws DomainError start_of_search(market, model, DerivativeFails())
            @test start_of_search(market, model, DerivativeFails(); parametrization = negative) == (loss = Inf, gradient = [0.0])
            # a price that is zero only in the arithmetic of the derivative (#98): Inf and a zero gradient too, in forward and
            # in reverse mode, not a DomainError
            @test isfinite(finite_differences(PriceAtRounding()).loss)
            @test start_of_search(market, model, PriceAtRounding()) == (loss = Inf, gradient = [0.0])
            @test start_of_search(market, model, PriceAtRounding(); autodiff = AutoZygote()) == (loss = Inf, gradient = [0.0])
            # Zygote differentiates the loss (its try through a rule, #40) of a closed form: the prices are one allocating broadcast, not a write into an
            # array (#39). Against the derivative of the same loss written with pricer
            slnm = ShiftedProcess(LogNormalMixture((0.1, 0.2, 0.35), (0.3, 0.4)), -0.1)
            reference = ForwardDiff.gradient(p -> half_squares(market, FinancialMonteCarlo.with_parameters(slnm, p), AnalyticMethod()), parameters(slnm))
            @testset "$(nameof(typeof(autodiff)))" for autodiff in (AutoForwardDiff(), AutoZygote())
                @test start_of_search(market, slnm, AnalyticMethod(); autodiff).gradient ≈ reference rtol = 1e-9
            end
        end

        # The Levenberg–Marquardt polish ends where the gradient of the loss vanishes, on the market surface too.
        @testset "Stationary on the market" begin
            progress("Stationary on the market")
            model = BlackScholesProcess(0.3)
            method = CosMethod(1024)
            res = calibrate_to(market, model, method)
            loss(p) = half_squares(market, FinancialMonteCarlo.with_parameters(model, p), method)
            @test norm(ForwardDiff.gradient(loss, parameters(res.model))) < 1e-9
            # a start point that cannot be priced (a too coarse Lewis gives a negative price): the Inf result (#38), which has no derivatives
            heston = HestonProcess(0.3, 0.2, 0.0, 1.0, -0.5, 0.04)
            stopped = calibrate_to(market, heston, LewisMethod(100.0, 501))
            @test stopped.diagnostics.loss == Inf && all(isnan, stopped.diagnostics.volatilities) && length(stopped.diagnostics.volatilities) == length(vols)
            @test parameters(stopped.model) ≈ parameters(heston) rtol = 1e-12
            @test_throws r"cannot be priced" ForwardDiff.derivative(h -> calibrate(heston, und, rate, LewisMethod(100.0, 501), surface, vols .+ h).model.σ, 0.0)
            # the model volatilities come from the errors of the polish: the same as pricing the surface again
            @test maximum(abs, res.diagnostics.volatilities - model_volatilities(market, res.model, method)) <= 1e-9
            @test res.diagnostics.loss ≈ loss(parameters(res.model))
        end

        # LewisMethod(ε) (#47): the grid of each maturity chosen once, in the plan of the loss, at the start; the loss
        # prices with fixed grids, the values of choosing them at every pricing, and calibrate checks them again at the
        # optimum. The sizes themselves are internal: no public result shows them, only what they cost.
        @testset "Method sizes from a tolerance" begin
            progress("Method sizes from a tolerance")
            method = LewisMethod(1e-8)
            start = BlackScholesProcess(0.3)
            loss_cache(model, method) = FC.loss_cache(model, und, rate, method, FC.QuotedMarket(und, rate, surface, vols))
            # the fixed methods of the plan, by maturity
            sized(cache) = last.(sort(collect(cache.plan.structure.methods); by = first))
            # the prices of the plan are those of choosing the sizes at every pricing
            prices_agree(cache, model, method) = solve(FC.with_model(cache.plan, model), cache.surface) == pricer(model, und, rate, method, surface)
            cache = loss_cache(start, method)
            @test sized(cache) isa Vector{<:LewisMethod{<:FinancialFFT.QuadratureGrid}}
            @test length(sized(cache)) == length(surface.T)
            # a grid per maturity: the short maturities need the wider ones
            @test first(sized(cache)).grid.A > last(sized(cache)).grid.A
            @test prices_agree(cache, start, method)
            # the start parameters are covered by their own grids; at a lower volatility the characteristic function decays
            # more slowly, and the grids are chosen again, wider
            before = sized(cache)
            @test !FC.widen_plan!(cache, start, [0.3], false) && sized(cache) == before
            @test FC.widen_plan!(cache, start, [0.15], false)
            @test all(m.grid.A > c.grid.A for (m, c) in zip(sized(cache), before))
            # widened: they cover the start too
            @test !FC.widen_plan!(cache, start, [0.3], false)
            # calibrate chooses them again at its optimum: the optimum of the closed form
            res = calibrate_to(market, start, method)
            ref = calibrate_to(market, start, AnalyticMethod())
            @test res.model.σ ≈ ref.model.σ rtol = 1e-8
            @test res.diagnostics.loss ≈ ref.diagnostics.loss rtol = 1e-6
            # a vertex of the first simplex that the grids of the start cannot price: the objective widens them, and
            # Nelder–Mead goes on (it stopped after 7 losses at the Inf vertex)
            nelder_mead = CalibrationSettings(optimizer = Optim.NelderMead())
            @test calibrate_to(market, HestonProcess(0.3, 0.2, 0.0, 1.5, -0.6, 0.04), LewisMethod(1e-6), nelder_mead).diagnostics.iterations > 50
            # CosMethod(ε) (#55): the terms and the tail of each maturity chosen once, the fixed form that prices as the
            # tolerance does at the start
            cos = CosMethod(1e-8)
            cache = loss_cache(start, cos)
            # the fixed form, not the tolerance, in one concrete type (its name is internal to FinancialFFT)
            @test isconcretetype(eltype(sized(cache))) && eltype(sized(cache)) <: CosMethod && !(eltype(sized(cache)) <: typeof(cos))
            @test prices_agree(cache, start, cos)
            @test !FC.widen_plan!(cache, start, [0.3], false)
            # Heston at a larger volatility of the variance needs more terms at every maturity (Black–Scholes at a lower
            # volatility no longer does, with a range per strike: FinancialFFT#155)
            heston = HestonProcess(0.3, 0.2, 0.0, 1.5, -0.6, 0.04)
            cache = loss_cache(heston, cos)
            before = sized(cache)
            @test FC.widen_plan!(cache, heston, [1.0, 0.2, 0.0, 1.5, -0.6, 0.04], false)
            @test all(m.grid.N > c.grid.N for (m, c) in zip(sized(cache), before))
            # the optimum of the closed form, to the tolerance of the optimizer (3e-8 here)
            @test calibrate_to(market, start, cos).model.σ ≈ ref.model.σ rtol = 1e-6
            # below the floor of the fixed form (DAX strikes up to 15000, ε = 1e-13): a smaller tail, the same prices (one tail a side
            # after FinancialFFT 0.11.8, rcalxrc08/FinancialFFT.jl#174)
            tiny = CosMethod(1e-13)
            small = loss_cache(start, tiny)
            @test any(minimum(m.grid.tail) < 1e-14 for m in sized(small))
            @test prices_agree(small, start, tiny)
            # Kou, whose range widens towards its DAX optimum (FinancialFFT#101): the terms sized at the start are too
            # few on the way, and the first stage runs again from where it stopped once they are widened (the polish
            # alone ended at 3.6644e-3, choosing the terms at every pricing at 3.6623e-3)
            kou = KouProcess(0.2, 3.0, 0.5, 15.0, 10.0)
            @test calibrate_to(market, kou, CosMethod(1e-6)).diagnostics.loss < 3.6625e-3
            # A vertex of Nelder–Mead that the sizes of the start cannot price, far from its best point: priced with sizes of its own, which
            # the rest of the search does not keep (D-028). NIG ended with 8 times the terms of its optimum, after 185 losses or more.
            nig = NormalInverseGaussianProcess(0.2, -0.03, 0.16)
            variables, evaluations = counted_parametrization(nig)
            calibration = FC.calibrate_values(nig, und, rate, CosMethod(1e-6), surface, vols, CalibrationSettings(optimizer = Optim.NelderMead(), parametrization = variables))
            solution = FC.calibrated_model(calibration, calibration.variables)
            terms(cache) = sum(m.grid.N for m in sized(cache))
            @test terms(calibration.loss_cache) < 1.5 * terms(loss_cache(solution, CosMethod(1e-6)))
            @test evaluations[] < 175   # 135: 111 losses of the search and the refinement
            @test parameters(solution) ≈ parameters(calibrate_to(market, nig, CosMethod(1e-6)).model) rtol = 1e-5
            # Sizes that grow at the optimum without changing the loss there: the polish follows, not the first stage again (30 losses).
            variables, evaluations = counted_parametrization(BlackScholesProcess(0.2))
            res = calibrate_to(market, BlackScholesProcess(0.2), CosMethod(1e-6), CalibrationSettings(optimizer = Optim.NelderMead(), parametrization = variables))
            @test evaluations[] < 36   # 29
            @test res.model.σ ≈ ref.model.σ rtol = 1e-6
            # Kou again, in its flat valley: every polish moves to parameters that need more terms, and the last one ends at sizes that
            # meet the tolerance (three polishes were too few: 3.662353e-3)
            @test calibrate_to(market, kou, CosMethod(1e-6), nelder_mead).diagnostics.loss < 3.66235e-3
            # A trial point of the line search whose size exceeds that of the method: an Inf loss, not the end of the
            # calibration (Variance Gamma stopped with an error with CosMethod(1e-4), in 0.6 too). At the optimum
            # the error of the method is shown.
            vg = VarianceGammaProcess(0.2, -0.03, 0.16)
            cache = loss_cache(vg, CosMethod(1e-4))
            @test !FC.widen_plan!(cache, vg, [0.0001, -1.0, 100.0], true)
            @test_throws ArgumentError FC.widen_plan!(cache, vg, [0.0001, -1.0, 100.0], false)
            @test parameters(calibrate_to(market, vg, CosMethod(1e-4)).model) ≈ parameters(calibrate_to(market, vg, CosMethod(1e-7)).model) rtol = 1e-4
        end

        # The default parametrizations: the inverse of each other on valid parameters, and every variable a valid model
        # (the constraints between the parameters of VG, NIG and the mixtures included), so the loss is finite (#24).
        @testset "Default parametrizations" begin
            progress("Default parametrizations")
            models = (BlackScholesProcess(0.2), MertonProcess(0.15, 0.3, -0.1, 0.2), KouProcess(0.15, 0.5, 0.4, 10.0, 15.0), VarianceGammaProcess(0.2, -0.03, 0.16), NormalInverseGaussianProcess(0.2, -0.03, 0.16), HestonProcess(0.3, 0.2, 0.0, 1.5, -0.6, 0.04), ShiftedProcess(LogNormalMixture((0.2, 0.25, 0.3), (0.2, 0.3)), -0.1), LogNormalMixture((0.2, 0.3), (0.4,)))
            for model in models
                P = default_parametrization(model)
                # from_params reads the parameters by name (FinancialMonteCarlo 0.12), to_params gives the flat vector
                p = FinancialMonteCarlo.get_parameters(model)
                x = P.from_params(p)
                @test P.to_params(x) ≈ FinancialMonteCarlo.parameter_vector(p)
                for y in (x .+ 3, x .- 3, -x, zero(x))
                    @test FinancialMonteCarlo.with_parameters(model, P.to_params(y)) isa typeof(model)
                end
            end
            # Heston: λ is not calibrated, it is zero
            @test default_parametrization(models[6]).to_params(zeros(5))[3] == 0
        end

        # A Hessian that is not that of a minimum is reported, not used in silence (#88)
        @testset "Second derivatives of the method" begin
            progress("Second derivatives of the method")
            in_shift(method) = ForwardDiff.derivative(h -> calibrate(BlackScholesProcess(0.3), und, rate, method, surface, vols .+ h).model.σ, 0.0)
            @test calibrate_to(market, BlackScholesProcess(0.3), WrongSecondDerivative()).model.σ ≈ calibrate_to(market, BlackScholesProcess(0.3), AnalyticMethod()).model.σ rtol = 1e-8
            @test_logs (:warn, r"negative eigenvalue.*WrongSecondDerivative") match_mode = :any in_shift(WrongSecondDerivative())
            @test (@test_logs in_shift(AnalyticMethod())) ≈ 1 rtol = 1e-8
        end

        @testset "Numerical methods agree" begin
            progress("Numerical methods agree")
            model = NormalInverseGaussianProcess(0.2, -0.03, 0.16)
            ref = pricer(model, und, rate, CarrMadanMethod(400.0, 14), surface)
            for m in (CarrMadanLewisMethod(400.0, 14), CosMethod(256))
                @test isapprox(pricer(model, und, rate, m, surface), ref; rtol = 1e-3)
            end
        end

        @testset "Shifted lognormal mixture" begin
            progress("Shifted lognormal mixture")
            Random.seed!(0)
            model = ShiftedProcess(LogNormalMixture(ntuple(_ -> 0.2, 4), Tuple(rand(3) / 4)), -0.22)
            @test length(parameters(model)) == 8
            @test half_squares(market, model, AnalyticMethod()) < 1e4
        end
    end

    @testset "Float32" begin
        progress("Float32")
        market = dax(Float32)
        (; und, rate, surface, vols) = market
        @test und.S0 isa Float32
        @test eltype(surface.T) == eltype(flatview(surface.K)) == Float32
        @test vols isa Vector{Float32}
        slnm = ShiftedProcess(LogNormalMixture(ntuple(_ -> 0.2f0, 4), ntuple(_ -> 0.1f0, 3)), -0.22f0)
        nig = NormalInverseGaussianProcess(0.2f0, -0.03f0, 0.16f0)
        @testset "$(nameof(typeof(model)))" for (model, method) in ((slnm, AnalyticMethod()), (nig, CarrMadanMethod(400.0f0, 14, 0.75f0)))
            @test eltype(parameters(model)) == Float32
            @test pricer(model, und, rate, method, surface) isa Vector{Float32}
            @test half_squares(market, model, method) isa Float32
            (; loss, gradient) = start_of_search(market, model, method)
            @test loss isa Float32 && gradient isa Vector{Float32} && isfinite(loss)
        end
    end

    # The first stage in Float32 stops at the rounding of the loss (D-030). Black–Scholes took 59 losses, 4 in Float64, and
    # the simplex of Nelder–Mead on the mixture was a few ulps wide from 700 losses to its limit of 1000 iterations, 5200 losses.
    @testset "First stage in Float32" begin
        progress("First stage in Float32")
        market, market32 = dax(), dax(Float32)
        variables, evaluations = counted_parametrization(BlackScholesProcess(0.2f0))
        res = calibrate_to(market32, BlackScholesProcess(0.2f0), CosMethod(256), CalibrationSettings(parametrization = variables))
        @test evaluations[] <= 41   # 27; 13 in Float64
        @test res.model.σ ≈ calibrate_to(market, BlackScholesProcess(0.2), CosMethod(256)).model.σ rtol = 1e-3
        mixture(T) = ShiftedProcess(LogNormalMixture((T(0.2), T(0.25), T(0.3)), (T(0.2), T(0.3))), T(-0.1))
        nelder_mead(options...) = CalibrationSettings(; optimizer = Optim.NelderMead(), options...)
        res = @test_logs min_level = Base.CoreLogging.Warn calibrate_to(market32, mixture(Float32), AnalyticMethod(), nelder_mead())
        @test res.diagnostics.converged && res.diagnostics.iterations < 1000
        @test res.diagnostics.loss < 1.02 * calibrate_to(market, mixture(Float64), AnalyticMethod(), nelder_mead()).diagnostics.loss
        # options that are passed are used as they are
        limited = @test_logs (:warn, r"iteration limit") calibrate_to(market32, mixture(Float32), AnalyticMethod(), nelder_mead(:options => Optim.Options(g_tol = 1e-6, iterations = 500)))
        @test !limited.diagnostics.converged && limited.diagnostics.iterations == 500
    end

    @testset "calibrate with the surface and the quotes (#129)" begin
        progress("calibrate with the surface and the quotes")
        raw = retriever(CalibrationID("Dax", "22Aug2016", "EUR"), IOFileInputStrategy())
        (; und, rate, surface, vols, dates) = adapter(raw)
        # the quotes of low vega are out, a maturity without any other would be too, and the options are out of the money
        everything = adapter(raw; min_vega = 0)
        @test length(vols) == length(surface) == length(everything.vols) - 9
        @test length(dates) == length(surface.T) == 9 && issorted(dates)
        forwards = [und.S0 * exp(FinancialMonteCarlo.integral(rate.r, t) - FinancialMonteCarlo.integral(und.d, t)) for t in surface.T]
        @test all(surface.isCall[i] == (surface.K[i] .>= forwards[i]) for i in eachindex(forwards))
        kept, kept_vols = reliable_quotes(und, rate, everything.surface, everything.vols)
        @test flatview(kept.K) == flatview(surface.K) && kept_vols == vols
        short = reliable_quotes(und, rate, everything.surface, everything.vols; min_vega = 0.35)
        @test 0 < length(short[1].T) < 9 && length(short[1]) == length(short[2])
        @test_throws ArgumentError reliable_quotes(und, rate, surface, vols; min_vega = 10)
        # quotes that cannot be used
        @test length(reliable_quotes(und, rate, surface, [NaN; vols[2:end]])[2]) == length(vols) - 1
        @test_throws DomainError calibrate(BlackScholesProcess(0.2), und, rate, AnalyticMethod(), surface, [NaN; vols[2:end]])
        @test_throws DimensionMismatch calibrate(BlackScholesProcess(0.2), und, rate, AnalyticMethod(), surface, vols[2:end])

        last_of = cumsum(length.(surface.K))
        ragged = [vols[(last_of[i]-length(surface.K[i])+1):last_of[i]] for i in eachindex(surface.T)]
        @test_throws DimensionMismatch calibrate(BlackScholesProcess(0.2), und, rate, AnalyticMethod(), surface, ragged[2:end])
        @testset "$(nameof(typeof(model)))" for (model, method, tol) in ((BlackScholesProcess(0.2), AnalyticMethod(), 1e-9), (HestonProcess(0.3, 0.2, 0.0, 1.5, -0.6, 0.04), CosMethod(1e-6), 1e-7))
            res = calibrate(model, und, rate, method, surface, vols)
            @test res.diagnostics.converged && res.diagnostics.iterations > 0
            # the volatilities of the calibrated model by the prices of the surface, and the loss from them. CosMethod(1e-6) chooses its terms at the start in calibrate and
            # at the solution in pricer: the two agree within its tolerance only
            by_prices = implied_vols(und, rate, surface, pricer(res.model, und, rate, method, surface))
            @test maximum(abs, res.diagnostics.volatilities - by_prices) <= tol
            @test res.diagnostics.loss ≈ sum(abs2, by_prices - vols) / 2 rtol = tol
            # quotes by maturity: the same calibration, the volatilities in that shape
            by_maturity = calibrate(model, und, rate, method, surface, ragged)
            @test by_maturity.model == res.model
            @test length.(by_maturity.diagnostics.volatilities) == length.(ragged) && flatview(by_maturity.diagnostics.volatilities) == res.diagnostics.volatilities
            # from the solution, for other quotes
            @test calibrate(res.model, und, rate, method, surface, vols).diagnostics.loss ≈ res.diagnostics.loss rtol = 1e-9
            @test startswith(repr(res), "CalibrationResult($(nameof(typeof(model)))")
        end
        # the flags of the surface are used: the same strikes as calls only
        flat_vols = fill(0.25, length(vols))
        calls = FinancialMonteCarlo.EuropeanOptionSurface(surface.T, [collect(k) for k in surface.K], [fill(true, length(k)) for k in surface.K])
        @test only(FinancialMonteCarlo.get_parameters(calibrate(BlackScholesProcess(0.2), und, rate, AnalyticMethod(), calls, flat_vols).model)) ≈ 0.25 rtol = 1e-9
        @test maximum(abs, implied_vols(und, rate, calls, pricer(BlackScholesProcess(0.25), und, rate, AnalyticMethod(), calls)) .- 0.25) <= 1e-8
        # the settings
        settings = CalibrationSettings(optimizer = FC.Optim.NelderMead(), options = FC.Optim.Options(iterations = 2), autodiff = FC.ADTypes.AutoFiniteDiff())
        @test_logs (:warn, r"iteration limit") match_mode = :any @test !calibrate(BlackScholesProcess(0.2), und, rate, AnalyticMethod(), surface, vols, settings).diagnostics.converged
        # inferred from the arguments, in Float32 too
        @test (@inferred calibrate(BlackScholesProcess(0.2), und, rate, AnalyticMethod(), surface, vols)).model isa BlackScholesProcess{Float64}
        small = adapter(raw, Float32)
        res32 = calibrate(BlackScholesProcess(0.2f0), small.und, small.rate, AnalyticMethod(), small.surface, small.vols)
        @test res32.model isa BlackScholesProcess{Float32} && res32.diagnostics.volatilities isa Vector{Float32} && res32.diagnostics.loss isa Float32
    end

    @testset "Derivatives through calibrate, ForwardDiff (#129)" begin
        progress("Derivatives through calibrate, ForwardDiff")
        (; und, rate, surface) = adapter(retriever(CalibrationID("Dax", "22Aug2016", "EUR"), IOFileInputStrategy()))
        n, T = length(surface), surface.T
        curve(values) = FinancialMonteCarlo.ImpliedCurve(values, T)
        parameters(res) = FinancialMonteCarlo.parameter_vector(FinancialMonteCarlo.get_parameters(res.model))
        @testset "$(nameof(typeof(model)))" for (model, method) in ((BlackScholesProcess(0.2), AnalyticMethod()), (ShiftedProcess(LogNormalMixture((0.15, 0.3), (0.6,)), -0.2), AnalyticMethod()), (HestonProcess(0.3, 0.2, 0.0, 1.5, -0.6, 0.04), CosMethod(1e-6)))
            # quotes near those of the model, which none of its family fits exactly
            vols = implied_vols(und, rate, surface, pricer(model, und, rate, method, surface)) .* (1 .+ 0.01 .* sin.(1:n))
            x0 = [vols; und.S0; collect(values(und.d)); collect(values(rate.r))]
            # a calibration starts from the solution: the derivatives are of the market, not of the start
            start = calibrate(model, und, rate, method, surface, vols).model
            calibrated(x) = parameters(calibrate(start, Underlying(x[n+1], curve(x[(n+2):(n+10)])), ZeroRate(curve(x[(n+11):end])), method, surface, x[1:n]))
            J = ForwardDiff.jacobian(calibrated, x0)
            @test size(J) == (length(parameters((; model))), n + 19) && all(isfinite, J)
            # central differences of whole calibrations: a quote, the spot, a dividend, a rate
            for (i, h) in ((5, 1e-5), (n + 1, 1e-5 * und.S0), (n + 4, 1e-5), (n + 13, 1e-5))
                bump = [j == i ? h : 0.0 for j in eachindex(x0)]
                difference = (calibrated(x0 + bump) - calibrated(x0 - bump)) / 2h
                @test maximum(abs, J[:, i] - difference) <= max(1e-3 * maximum(abs, difference), 1e-9)   # zeros for Black–Scholes, but for the quotes
            end
            # an argument alone, the others plain numbers: a flat rate and dividend too
            flat(d, r) = parameters(calibrate(start, Underlying(und.S0, d), ZeroRate(r), method, surface, vols))
            G = ForwardDiff.jacobian(z -> flat(z[1], z[2]), [0.03, 0.01])
            in_dividend = (flat(0.03 + 1e-5, 0.01) - flat(0.03 - 1e-5, 0.01)) / 2e-5
            in_rate = (flat(0.03, 0.01 + 1e-5) - flat(0.03, 0.01 - 1e-5)) / 2e-5
            @test maximum(abs, G - [in_dividend in_rate]) <= max(1e-3 * maximum(abs, G), 1e-9)
            # second order, along a shift and a slope of the quotes and in the spot, against differences of the first
            slope = range(-1, 1; length = n)
            along(z) = calibrated([vols .+ z[1] .+ z[2] .* slope; und.S0 * (1 + z[3]); x0[(n+2):end]])
            first_order(z) = ForwardDiff.jacobian(along, z)
            second = ForwardDiff.jacobian(z -> vec(first_order(z)), zeros(3))
            h = 1e-4
            differences = reduce(hcat, [vec(first_order(h * e) - first_order(-h * e)) / 2h for e in ([1.0, 0, 0], [0, 1.0, 0], [0, 0, 1.0])])
            @test maximum(abs, second - differences) <= max(1e-3 * maximum(abs, differences), 1e-9)
        end
        # the strikes and the maturities are not differentiated: an error, not a zero
        bs = BlackScholesProcess(0.2)
        in_strikes(h) = only(parameters(calibrate(bs, und, rate, AnalyticMethod(), FinancialMonteCarlo.EuropeanOptionSurface(T, [k .* (1 + h) for k in surface.K], [collect(c) for c in surface.isCall]), fill(0.25, n))))
        @test_throws ArgumentError ForwardDiff.derivative(in_strikes, 0.0)
        in_maturities(h) = only(parameters(calibrate(bs, und, rate, AnalyticMethod(), FinancialMonteCarlo.EuropeanOptionSurface(T .* (1 + h), [collect(k) for k in surface.K], [collect(c) for c in surface.isCall]), fill(0.25, n))))
        @test_throws ArgumentError ForwardDiff.derivative(in_maturities, 0.0)
        # quotes given as prices: the derivatives go through their implied volatilities
        prices = pricer(BlackScholesProcess(0.25), und, rate, AnalyticMethod(), surface)
        from_prices(p) = only(parameters(calibrate(bs, und, rate, AnalyticMethod(), surface, implied_vols(und, rate, surface, p))))
        g = ForwardDiff.gradient(from_prices, prices)
        of_quotes(curve) = reduce(vcat, [fill(FinancialMonteCarlo.integral(curve, t) / t, length(k)) for (t, k) in zip(T, surface.K)])
        maturities = reduce(vcat, [fill(t, length(k)) for (t, k) in zip(T, surface.K)])
        vega = blsvega.(und.S0, flatview(surface.K), of_quotes(rate.r), maturities, 0.25, of_quotes(und.d))
        @test maximum(abs, g .* vega .- 1 / n) <= 1e-6 / n
    end

    @testset "AnalyticMethod on a model without closed form" begin
        progress("AnalyticMethod on a model without closed form")
        und = FinancialMonteCarlo.Underlying(100.0)
        model = NormalInverseGaussianProcess(0.2, -0.03, 0.16)
        @test_throws MethodError pricer(model, und, ZeroRate(0.01), AnalyticMethod(), FinancialMonteCarlo.EuropeanOptionSmile(1.0, [100.0], [true]))
    end
end
