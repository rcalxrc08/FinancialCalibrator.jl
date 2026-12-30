@testset "FinancialCalibrator" begin
    progress("FinancialCalibrator")
    @testset "Data retrieval and adaptation" begin
        progress("Data retrieval and adaptation")
        id = CalibrationID("Dax", "22Aug2016", "EUR")
        raw = retriever(id, IOFileInputStrategy())
        @test raw isa RawMarketData
        @test raw.refDate == Date(2016, 8, 22)
        # the same id by keywords or with a Date; swapped or malformed arguments fail at once (#6)
        @test CalibrationID(currency = "EUR", underlying = "Dax", refDate = "22Aug2016") == id
        @test CalibrationID("Dax", Date(2016, 8, 22), "EUR") == id
        @test_throws ArgumentError CalibrationID("22Aug2016", "Dax", "EUR")
        @test_throws ArgumentError CalibrationID("Dax", "2016-08-22", "EUR")
        @test_throws ArgumentError CalibrationID("EUR", "22Aug2016", "Dax")

        und, mkt = adapter(raw)
        @test und isa FinancialMonteCarlo.AbstractUnderlying
        @test mkt isa MarketData
        @test und.S0 > 0
        nT = length(mkt.TimeToMaturity)
        @test length(mkt.Strikes) == length(mkt.Volatility) == length(mkt.ZeroRates) == nT
        # a smile per maturity (#25): on DAX every maturity has the same 12 strikes
        @test all(length(K) == 12 for K in mkt.Strikes) && all(K == first(mkt.Strikes) for K in mkt.Strikes)
        @test all(issorted, mkt.Strikes)
        @test all(isfinite(FC.implied_dividend(und, t)) for t in mkt.TimeToMaturity)
        @test issorted(mkt.TimeToMaturity)
        @test all(0.1 .< mkt.TimeToMaturity .< 5.0)
        @test all(flatview(mkt.Volatility) .> 0)
    end

    # A strike grid per maturity (#25): MarketData holds a smile per maturity, its strikes and its quotes as the strikes of
    # FinancialMonteCarlo's OptionSurface (ArraysOfArrays, one flat vector each), and the quotes enter the loss and the
    # derivatives flat, maturity by maturity.
    @testset "A strike grid per maturity" begin
        progress("A strike grid per maturity")
        S0, r, d = 100.0, 0.01, 0.02
        und = FinancialMonteCarlo.Underlying(S0, d)
        T = [0.25, 1.0, 2.0]
        dates = Date(2020) .+ Day.(round.(Int, 365 .* T))
        # the short maturity narrower (but for a strike far out of the money, of low vega), the long one wider
        K = [[90.0, 95.0, 100.0, 105.0, 150.0], [80.0, 90.0, 100.0, 110.0, 120.0], [60.0, 70.0, 80.0, 90.0, 100.0, 110.0, 120.0, 140.0]]
        smile(t, k) = 0.2 + 0.1 * log(k / S0)^2 / sqrt(t) - 0.02 * log(k / S0)
        V = [smile.(t, k) for (t, k) in zip(T, K)]
        mkt = MarketData(T, dates, fill(r, 3), K, V)
        @test mkt isa MarketData{Float64}
        @test mkt.Strikes[2] == K[2] && mkt.Volatility[3] == V[3]
        @test flatview(mkt.Volatility) == reduce(vcat, V)
        @test FC.quote_range(mkt, 2) == 6:10
        @test MarketData(Float32.(T), dates, fill(0.01f0, 3), K, V) isa MarketData{Float64}
        @test MarketData(Float32.(T), dates, fill(0.01f0, 3), [Float32.(k) for k in K], [Float32.(v) for v in V]) isa MarketData{Float32}
        # one grid for every maturity, from a matrix: the layout before #25
        grid = MarketData(T, dates, fill(r, 3), K[2], [smile(t, k) for t in T, k in K[2]])
        @test all(k == K[2] for k in grid.Strikes) && grid.Volatility[3] == smile.(T[3], K[2])
        # the sizes are checked
        @test_throws DimensionMismatch MarketData(T, dates, fill(r, 3), K, V[1:2])
        @test_throws DimensionMismatch MarketData(T, dates, fill(r, 3), K, [V[1], V[2][1:4], V[3]])
        @test_throws DimensionMismatch MarketData(T, dates[1:2], fill(r, 3), K, V)
        @test_throws DimensionMismatch MarketData(T, dates, fill(r, 3), K[2], ones(3, 4))
        @test_throws ArgumentError MarketData(T, dates, fill(r, 3), [K[1], Float64[], K[3]], [V[1], Float64[], V[3]])
        # every quote in the loss, maturity by maturity, at its position in the flat quotes
        model = BlackScholesProcess(0.2)
        cache = FC.loss_cache(model, und, AnalyticMethod(), mkt; min_vega = 0)
        @test cache.flat.positions == 1:length(flatview(mkt.Volatility))
        @test length.(cache.surface.K) == length.(K)
        @test cache.flat.strikes == flatview(mkt.Strikes)
        # the errors of a Black and Scholes surface, the same with the quotes flat or shaped as the surface; any other
        # number of quotes is rejected
        flat = fill(0.25, length(flatview(mkt.Volatility)))
        bs = MarketData(T, dates, fill(r, 3), K, [fill(0.25, length(k)) for k in K])
        e = vol_errors([0.3], model, AnalyticMethod(), bs, cache)
        @test e ≈ fill(0.05, length(flat)) atol = 1e-12
        @test vol_errors([0.3], model, AnalyticMethod(), mkt, cache; vols = flat) == e
        @test vol_errors([0.3], model, AnalyticMethod(), mkt, cache; vols = bs.Volatility) == e
        @test_throws DimensionMismatch vol_errors([0.3], model, AnalyticMethod(), mkt, cache; vols = flat[2:end])
        @test_throws DimensionMismatch vol_errors([0.3], model, AnalyticMethod(), mkt, cache; vols = grid.Volatility)
        # the calibration recovers it, and the model volatilities have the shape of the surface
        res = calibrate(model, und, AnalyticMethod(), bs)
        @test res.OptimalParam ≈ [0.25] rtol = 1e-8
        @test length.(res.ModelVolatility) == length.(K)
        @test flatview(res.ModelVolatility) ≈ flat rtol = 1e-8
        # a model in Float64 on quotes in Float32: the result in the type of the parameters, the volatilities converted
        bs32 = MarketData(Float32.(bs.TimeToMaturity), bs.MaturityDates, Float32.(bs.ZeroRates), [Float32.(k) for k in bs.Strikes], [Float32.(v) for v in bs.Volatility])
        res64 = calibrate(model, und, AnalyticMethod(), bs32)
        @test res64 isa CalibratedData{Float64}
        @test res64.OptimalParam ≈ [0.25] rtol = 1e-5
        @test eltype(flatview(res64.ModelVolatility)) == Float64
        # the smiles, with the quote of low vega left out: NaN there, the errors of the polish elsewhere
        calibration = init(CalibrationProblem(model, und, AnalyticMethod(), mkt))
        res = solve!(calibration)
        cache = FC.loss_cache(model, und, AnalyticMethod(), mkt)
        @test cache.quoted[1] == 1:4 && isnan(res.ModelVolatility[1][5])
        @test count(isnan, flatview(res.ModelVolatility)) == 1
        @test res.model === FinancialMonteCarlo.with_parameters(model, res.OptimalParam)
        @test maximum(abs, flatview(res.ModelVolatility)[cache.flat.positions] - surface_volatilities(res.model, und, AnalyticMethod(), mkt, cache.flat.positions)) <= 1e-9
        # the derivatives of the calibrated parameters, a column per quote: on Black–Scholes every quote in the loss weighs
        # the same, the quotes left out nothing
        n = sum(length, cache.quoted)
        x0 = market_inputs(und, mkt)
        J = ForwardDiff.jacobian(x -> calibrated_parameters(calibration, x), x0)
        @test size(J) == (1, length(x0))
        ∂σ_∂v = J[1:length(flatview(mkt.Volatility))]
        @test ∂σ_∂v[cache.flat.positions] ≈ fill(1 / n, n) rtol = 1e-8
        @test count(iszero, ∂σ_∂v) == length(∂σ_∂v) - n
        # the closed form does not see the market: a volatility for a volatility, whatever the spot, the dividends and the rates
        @test norm(J[(length(∂σ_∂v)+1):end]) < 1e-10
        @test Zygote.gradient(x -> sum(calibrated_parameters(calibration, x)), x0)[1] ≈ vec(J) rtol = 1e-10
        # the result is numbers (#97): it goes to a file and comes back
        file = IOBuffer()
        serialize(file, res)
        saved = deserialize(seekstart(file))
        @test saved.model == res.model && saved.OptimalParam == res.OptimalParam && isequal(flatview(saved.ModelVolatility), flatview(res.ModelVolatility))
        # the implicit function is inferred (Enzyme's rules need it): ArraysOfArrays' flatview is a Union, the package reads
        # the storage of the quotes, which MarketData checks to hold the quotes only
        setup = (calibration, FC.default_backend(), (x = FC.default_backend(), y = FC.default_backend()))
        @test only(Base.return_types(FC.calibrated_variables, (Vector{Float64}, typeof.(setup)...))) == Vector{Float64}
        longer = FC.vectors_between(zeros(30), FC.maturity_offsets(mkt.Volatility))
        @test_throws ArgumentError MarketData(mkt.TimeToMaturity, mkt.MaturityDates, mkt.ZeroRates, mkt.Strikes, longer)
        # Adapt moves the flat vectors and keeps the offsets of the maturities
        moved = FC.Adapt.adapt(Array, mkt)
        @test FC.maturity_offsets(moved.Volatility) === FC.maturity_offsets(mkt.Volatility) && flatview(moved.Strikes) == flatview(mkt.Strikes)
    end

    # The market data as an option surface of FinancialMonteCarlo, and back (#56, D-018): the zero rates become one curve
    # (ZeroRate(mkt)), the quotes the out of the money options of the loss (EuropeanOptionSurface(mkt, und)), and a surface
    # priced on them has the prices of the loss, which prices the same surface on its plan (D-037).
    @testset "Option surfaces (#56)" begin
        progress("Option surfaces (#56)")
        und, mkt = adapter(retriever(CalibrationID("Dax", "22Aug2016", "EUR"), IOFileInputStrategy()))
        surface = FinancialMonteCarlo.EuropeanOptionSurface(mkt, und)
        zero_rate = ZeroRate(mkt)
        @test surface.T == mkt.TimeToMaturity && length.(surface.K) == length.(mkt.Strikes) && flatview(surface.K) == flatview(mkt.Strikes)
        @test [FinancialMonteCarlo.integral(zero_rate.r, t) for t in mkt.TimeToMaturity] ≈ mkt.ZeroRates .* mkt.TimeToMaturity rtol = 1e-13
        # copies, not views of mkt
        @test flatview(surface.K) !== flatview(mkt.Strikes) && surface.T !== mkt.TimeToMaturity
        # the prices of the loss, with its call flags: closed form, COS and Lewis (2026-12-14: equal to 1e-13, 0 and 0)
        @testset "$(nameof(typeof(model))) / $(nameof(typeof(method)))" for (model, method) in ((BlackScholesProcess(0.2), AnalyticMethod()), (HestonProcess(0.3, 0.2, 0.0, 1.5, -0.6, 0.04), CosMethod(256)), (VarianceGammaProcess(0.2, -0.1, 0.2), LewisMethod(100.0, 4001)))
            cache = FC.loss_cache(model, und, method, mkt; min_vega = 0)
            @test cache.flat.is_call == flatview(surface.isCall) == flatview(cache.surface.isCall)
            @test pricer(model, und, zero_rate, method, surface) ≈ solve(FC.with_model(cache.plan, model), cache.surface) rtol = 1e-12 atol = 1e-12 * und.S0
        end
        # back: the same maturities, rates, strikes and quotes; the dates from refDate in days of 365 (informational)
        back = MarketData(surface, und, zero_rate; vols = flatview(mkt.Volatility), refDate = Date(2016, 8, 22))
        @test back.TimeToMaturity == mkt.TimeToMaturity
        @test back.ZeroRates ≈ mkt.ZeroRates rtol = 1e-13
        @test length.(back.Strikes) == length.(mkt.Strikes) && flatview(back.Strikes) == flatview(mkt.Strikes) && flatview(back.Volatility) == flatview(mkt.Volatility)
        @test first(back.MaturityDates) == Date(2016, 8, 22) + Day(round(Int, 365 * first(mkt.TimeToMaturity)))
        # with the dates of mkt, the round trip is exact in them
        @test MarketData(surface, und, zero_rate; vols = flatview(mkt.Volatility), maturityDates = mkt.MaturityDates).MaturityDates == mkt.MaturityDates
        @test_throws ArgumentError MarketData(surface, und, zero_rate; vols = flatview(mkt.Volatility))
        @test_throws ArgumentError MarketData(surface, und, zero_rate; vols = flatview(mkt.Volatility), refDate = Date(2016, 8, 22), maturityDates = mkt.MaturityDates)
        @test_throws DimensionMismatch MarketData(surface, und, zero_rate; vols = flatview(mkt.Volatility), maturityDates = mkt.MaturityDates[2:end])
        @test calibrate(BlackScholesProcess(0.3), und, AnalyticMethod(), back).OptimalParam ≈ calibrate(BlackScholesProcess(0.3), und, AnalyticMethod(), mkt).OptimalParam rtol = 1e-10
        # from prices: those of a Black–Scholes model give its volatility back
        prices = pricer(BlackScholesProcess(0.2), und, zero_rate, AnalyticMethod(), surface)
        @test maximum(abs.(flatview(MarketData(surface, und, zero_rate; prices = prices, refDate = Date(2016, 8, 22)).Volatility) .- 0.2)) < 1e-10
        # a surface of FinancialMonteCarlo built directly, with a constant rate: a rate per maturity, and Float32 kept
        direct = FinancialMonteCarlo.EuropeanOptionSurface([0.5f0, 1.0f0], [[90.0f0, 110.0f0], [80.0f0, 100.0f0, 120.0f0]], [[false, true], [false, true, true]])
        small = MarketData(direct, FinancialMonteCarlo.Underlying(100.0f0, 0.0f0), ZeroRate(0.01f0); vols = fill(0.2f0, 5), refDate = Date(2020))
        @test small isa MarketData{Float32} && flatview(small.Volatility) == fill(0.2f0, 5)
        @test small.ZeroRates ≈ [0.01f0, 0.01f0]
        @test_throws ArgumentError MarketData(direct, FinancialMonteCarlo.Underlying(100.0f0, 0.0f0), ZeroRate(0.01f0); refDate = Date(2020))
        @test_throws ArgumentError MarketData(direct, FinancialMonteCarlo.Underlying(100.0f0, 0.0f0), ZeroRate(0.01f0); vols = fill(0.2f0, 5), prices = fill(1.0f0, 5), refDate = Date(2020))
        @test_throws DimensionMismatch MarketData(direct, FinancialMonteCarlo.Underlying(100.0f0, 0.0f0), ZeroRate(0.01f0); vols = fill(0.2f0, 4), refDate = Date(2020))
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
        mkt = MarketData([0.5, 1.0, 2.0], Date(2020) .+ Day.([182, 365, 730]), fill(r, 3), strikes[4:10], fill(0.25, 3, 7))
        @test calibrate(bs, und, AnalyticMethod(), mkt).OptimalParam ≈ [0.25] rtol = 1e-8
    end

    @testset "Calibration" begin
        progress("Calibration")
        und, mkt = adapter(retriever(CalibrationID("Dax", "22Aug2016", "EUR"), IOFileInputStrategy()))

        @testset "Carr-Madan / NIG" begin
            progress("Carr-Madan / NIG")
            model = NormalInverseGaussianProcess(0.2, -0.03, 0.16)
            method = CarrMadanMethod(400.0, 14)
            p0 = FinancialMonteCarlo.parameter_vector(FinancialMonteCarlo.get_parameters(model))
            prices = smile_prices(model, und, method, p0, collect(mkt.Strikes[1]), mkt.ZeroRates[1], mkt.TimeToMaturity[1])
            @test length(prices) == length(mkt.Strikes[1])
            @test all(prices .> 0)
            loss0 = FC.loss(p0, model, und, method, mkt)
            @test loss0 < 1e4
            res = calibrate(model, und, method, mkt)
            @test res isa CalibratedData
            @test res.OptimalValue <= loss0
            @test length.(res.ModelVolatility) == length.(mkt.Volatility)
        end

        # Every AbstractMethod can calibrate (FinancialMonteCarlo 0.6): a Monte Carlo configuration, with the same seed at
        # every evaluation of the loss. On the strikes near the money and the longer maturities: far out of the money a few
        # thousand paths price zero, which the loss penalises.
        @testset "Monte Carlo / Black Scholes" begin
            progress("Monte Carlo / Black Scholes")
            m, k = 4:length(mkt.TimeToMaturity), 4:9
            near = MarketData(mkt.TimeToMaturity[m], mkt.MaturityDates[m], mkt.ZeroRates[m], [mkt.Strikes[i][k] for i in m], [mkt.Volatility[i][k] for i in m])
            model = BlackScholesProcess(0.25)
            mc = MonteCarloConfiguration(2_000, 1; sampling = FinancialMonteCarlo.AntitheticMC())
            loss0 = FC.loss(FinancialMonteCarlo.parameter_vector(FinancialMonteCarlo.get_parameters(model)), model, und, mc, near)
            @test loss0 < 1e4
            @test FC.loss(FinancialMonteCarlo.parameter_vector(FinancialMonteCarlo.get_parameters(model)), model, und, mc, near) == loss0
            res = calibrate(model, und, mc, near, FC.Optim.NelderMead(), FC.Optim.Options(iterations = 10))
            @test res.OptimalValue <= loss0
        end

        # calibrate says when the optimizer stops at its iteration or time limit (#46), and the result keeps its status
        @testset "Optimizer at its limit" begin
            progress("Optimizer at its limit")
            bs = BlackScholesProcess(0.2)
            res = @test_logs calibrate(bs, und, AnalyticMethod(), mkt)
            @test res.Converged && res.Iterations > 0 && res.LossCalls >= res.Iterations
            short = @test_logs (:warn, r"iteration limit") calibrate(bs, und, AnalyticMethod(), mkt, FC.Optim.NelderMead(), FC.Optim.Options(iterations = 2))
            @test !short.Converged && short.Iterations == 2
            @test short.OptimalParam ≈ res.OptimalParam rtol = 1e-8   # the polish still reaches the optimum
            # the default first stage (#33, #52, D-012): LBFGS with MoreThuente when autodiff differentiates, Nelder–Mead
            # with finite differences; an optimizer passed is used as is
            default = @inferred FC.first_stage(FC.DEFAULT_OPTIMIZER, FC.ADTypes.AutoForwardDiff(), Float64)
            @test default isa FC.Optim.LBFGS && default.linesearch! isa FC.Optim.LineSearches.MoreThuente
            @test FC.first_stage(FC.DEFAULT_OPTIMIZER, FC.ADTypes.AutoFiniteDiff(), Float64) isa FC.Optim.NelderMead
            @test FC.first_stage(FC.Optim.BFGS(), FC.ADTypes.AutoFiniteDiff(), Float64) isa FC.Optim.BFGS
            fd = calibrate(bs, und, AnalyticMethod(), mkt; autodiff = FC.ADTypes.AutoFiniteDiff())
            @test fd.OptimalParam ≈ res.OptimalParam rtol = 1e-8
            # a line search that needs many losses per iteration gets the hint about the pricing method
            rosenbrock(x) = (1 - x[1])^2 + 100 * (x[2] - x[1]^2)^2
            wrong = FC.Optim.optimize(rosenbrock, x -> [1.0, 1.0], [-1.2, 1.0], FC.Optim.LBFGS(), FC.Optim.Options(iterations = 3); inplace = false)
            @test_logs (:warn, r"iteration limit.*inaccurate pricing method") FC.warn_if_stopped_by_limit(wrong)
            slow = FC.Optim.optimize(x -> (sleep(0.02); rosenbrock(x)), [-1.2, 1.0], FC.Optim.NelderMead(), FC.Optim.Options(time_limit = 0.2))
            @test_logs (:warn, r"time limit") FC.warn_if_stopped_by_limit(slow)
        end

        # A Jacobian that leaves the domain where the residuals do not stops the polish instead of throwing (#33): ForwardDiff
        # 1 fails `sum(λ) <= 1` for mixture weights that sum to 1 in value with a positive partial, where Nelder–Mead takes
        # this mixture on DAX.
        @testset "Jacobian outside the domain" begin
            progress("Jacobian outside the domain")
            no_jacobian(x) = eltype(x) <: AbstractFloat ? x .- 1 : throw(DomainError(x, "outside the domain"))
            x, e = FC.levenberg_marquardt_and_errors(no_jacobian, [3.0, 2.0])
            @test x == [3.0, 2.0] && e == [2.0, 1.0]
            res = calibrate(ShiftedProcess(LogNormalMixture((0.2, 0.25, 0.3), (0.2, 0.3)), -0.1), und, AnalyticMethod(), mkt)
            @test isfinite(res.OptimalValue)
        end

        # The polish learns the curvature of the residuals from its own Jacobians: 5 of them where the residuals at the
        # solution are of size 1 (13 with Gauss–Newton steps). It ends along a flat valley, e = exp(x₂) → 0, where it
        # took all of its 100 iterations (D-024).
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

        # The polish tries no rejected step twice: from these starts of Kou it went through the same few steps in turn until its 100
        # iterations were over, in Float64 too (D-029). Counted by a parametrization, which sees every point.
        @testset "Rejected steps of the polish" begin
            progress("Rejected steps of the polish")
            raw = retriever(CalibrationID("Dax", "22Aug2016", "EUR"), IOFileInputStrategy())
            for (T, start) in ((Float64, (0.1399235934874398, 1.588924841490483, 0.6167170010077083, 14.374314965657968, 11.24653046196999)), (Float32, (0.27145630337957155, 3.535932472475004, 0.6041615819026762, 20.20099899487118, 13.641554542309947)))
                und_T, mkt_T = adapter(raw, T)
                model = KouProcess(T.(start)...)
                variables = default_parametrization(model)
                losses = Dict{Vector{T}, Int}()
                counted = Parametrization(x -> (eltype(x) === T && (losses[collect(x)] = get(losses, collect(x), 0) + 1); variables.to_params(x)), variables.from_params)
                res = calibrate(model, und_T, CosMethod(T(1e-4)), mkt_T; parametrization = counted)
                @test isfinite(res.OptimalValue)
                @test sum(values(losses)) - length(losses) <= 30   # 84 and 386 repeated losses, now 4 and 9
            end
        end

        # The loss and the closed-form pricer are inferred: with_parameters is not, hence the function barrier in loss.
        @testset "Inferred" begin
            progress("Inferred")
            model = NormalInverseGaussianProcess(0.2, -0.03, 0.16)
            p0 = FinancialMonteCarlo.parameter_vector(FinancialMonteCarlo.get_parameters(model))
            # the cache once, from a curve of the rates whose type is known, then the loss at each evaluation
            zero_rate = ZeroRate(mkt)
            nig_cache = @inferred FC.loss_cache(model, und, CosMethod(256), mkt; zero_rate = zero_rate)
            @test (@inferred FC.loss(p0, model, und, CosMethod(256), mkt, nig_cache)) isa Float64
            # also with dual numbers, in the parameters and in the quotes (the derivatives of the implicit function)
            dual = ForwardDiff.Dual{Nothing}.(p0, 1.0)
            @test (@inferred FC.vol_errors(dual, model, und, CosMethod(256), mkt, nig_cache)) isa Vector{eltype(dual)}
            @test (@inferred FC.vol_errors(p0, model, und, CosMethod(256), mkt, nig_cache; vols = ForwardDiff.Dual{Nothing}.(flatview(mkt.Volatility), 1.0))) isa Vector{eltype(dual)}
            slnm = ShiftedProcess(LogNormalMixture((0.2, 0.25, 0.3), (0.2, 0.3)), -0.1)
            smile = FinancialMonteCarlo.EuropeanOptionSmile(1.0, collect(mkt.Strikes[1]), fill(true, length(mkt.Strikes[1])))
            @test (@inferred pricer(slnm, und, ZeroRate(0.01), AnalyticMethod(), smile)) isa Vector{Float64}
            @test (@inferred pricer(slnm, und, ZeroRate(0.01), AnalyticMethod(), FinancialMonteCarlo.EuropeanOption(1.0, 100.0))) isa Float64
            slnm_cache = @inferred FC.loss_cache(slnm, und, AnalyticMethod(), mkt; zero_rate = zero_rate)
            @test (@inferred FC.loss(FinancialMonteCarlo.parameter_vector(FinancialMonteCarlo.get_parameters(slnm)), slnm, und, AnalyticMethod(), mkt, slnm_cache)) isa Float64
            # and the calibration of a user, which builds the curve itself
            @test (@inferred calibrate(slnm, und, AnalyticMethod(), mkt)) isa CalibratedData{Float64}
            # the solver of calibrated_parameters (Optim, then the polish): Enzyme's rules for the implicit function need it
            # inferred
            bs = BlackScholesProcess(0.2)
            cache = init(CalibrationProblem(bs, und, CosMethod(256), mkt; parametrization = Parametrization()), FC.DEFAULT_OPTIMIZER, FC.Optim.Options(iterations = 5))
            @test (@inferred FC.optimal_variables(cache, mkt, cache.loss_cache, cache.variables)) isa Vector{Float64}
            # the polish (#36): the ForwardDiff chunk from the number of parameters of the model, so the prepared Jacobian,
            # and the loop computed from it, are inferred; a parametrization that changes the number of variables keeps
            # the backend as given
            x0 = FinancialMonteCarlo.parameter_vector(FinancialMonteCarlo.get_parameters(slnm))
            # (a Union of the two backends, split at the call of the polish: the length of x is a run-time value)
            backend = FC.fixed_chunk_backend(FC.default_backend(), slnm, x0)
            @test backend isa FC.ADTypes.AutoForwardDiff{6}
            @test FC.fixed_chunk_backend(FC.default_backend(), slnm, x0[1:5]) === FC.default_backend()
            @test FC.fixed_chunk_backend(FC.ADTypes.AutoFiniteDiff(), slnm, x0) === FC.ADTypes.AutoFiniteDiff()
            errors(x) = FC.vol_errors(x, slnm, und, AnalyticMethod(), mkt)
            @test isconcretetype(only(Base.return_types(FC.DI.prepare_jacobian, (typeof(errors), typeof(backend), typeof(x0)))))
        end

        # The volatility errors: one per quote, maturity by maturity, out of the money options only, generic in the quotes.
        @testset "vol_errors" begin
            progress("vol_errors")
            model = BlackScholesProcess(0.2)
            method = CosMethod(1024)
            nquotes = length(flatview(mkt.Volatility))
            cache = FC.loss_cache(model, und, method, mkt)
            # the quotes of tiny vega are left out (9 on this surface, at the short maturities and high strikes), and none
            # with min_vega = 0
            @test sum(length, cache.quoted) == nquotes - 9
            @test sum(length, FC.loss_cache(model, und, method, mkt; min_vega = 0).quoted) == nquotes
            # out of the money: puts below the forward, calls above
            @test all(!first(c) && last(c) for c in cache.surface.isCall)
            e = vol_errors([0.2], model, method, mkt, cache)
            quoted = reduce(vcat, [mkt.Volatility[i][q] for (i, q) in enumerate(cache.quoted)])
            @test length(e) == length(quoted)
            # Black-Scholes prices invert to its own volatility, puts and calls alike
            @test e ≈ 0.2 .- quoted atol = 1e-12
            @test FC.loss([0.2], model, und, method, mkt) ≈ sum(abs2, e) / 2
            # derivatives with respect to the quotes: minus the selection of the quotes in the loss
            J = ForwardDiff.jacobian(v -> vol_errors([0.2], model, method, mkt, cache; vols = v), flatview(mkt.Volatility))
            @test count(==(-1), J) == length(e) && count(iszero, J) == length(J) - length(e)
            @test all(==(-1), sum(J; dims = 2))
            @test count(iszero, sum(J; dims = 1)) == 9
            # a price that is not positive is a DomainError: the loss is Inf there
            @test_throws DomainError vol_errors([0.2], model, und, MonteCarloConfiguration(10, 1), mkt)
            @test FC.loss([0.2], model, und, MonteCarloConfiguration(10, 1), mkt) == Inf
            # parameters the model rejects (a DomainError of its constructor) too; any other exception propagates (#3)
            @test FC.loss([-0.2], model, und, method, mkt) == Inf
            @test_throws MethodError FC.loss([0.2], model, und, NoPricer(), mkt)
            # where only the derivatives fail, the values are priced: the exception propagates instead of a zero
            # gradient (#42); where the values cannot be priced, still Inf and a zero gradient
            # (the same prices)
            @test FC.loss([0.2], model, und, DerivativeFails(), mkt) ≈ FC.loss([0.2], model, und, AnalyticMethod(), mkt) rtol = 1e-13
            @test_throws DomainError ForwardDiff.gradient(x -> FC.loss(x, model, und, DerivativeFails(), mkt), [0.2])
            @test ForwardDiff.gradient(x -> FC.loss(x, model, und, DerivativeFails(), mkt), [-0.2]) == [0.0]
            # a price that is zero only in the arithmetic of the derivative (#98): Inf and a zero gradient too, in forward and
            # in reverse mode, not a DomainError
            rounding_loss(x) = FC.loss(x, model, und, PriceAtRounding(), mkt)
            @test isfinite(rounding_loss([0.2]))
            @test ForwardDiff.gradient(rounding_loss, [0.2]) == [0.0]
            @test Zygote.withgradient(rounding_loss, [0.2]) == (val = Inf, grad = ([0.0],))
            # Zygote differentiates the volatility errors and the loss (its try through a rule, #40) of a closed form: the prices
            # are one allocating broadcast, not a write into an array (#39)
            slnm = ShiftedProcess(LogNormalMixture((0.1, 0.2, 0.35), (0.3, 0.4)), -0.1)
            p = [0.1, 0.2, 0.35, 0.3, 0.4, -0.1]
            scache = FC.loss_cache(slnm, und, AnalyticMethod(), mkt)
            half_squares(x) = sum(abs2, vol_errors(x, slnm, AnalyticMethod(), mkt, scache)) / 2
            reference = ForwardDiff.gradient(half_squares, p)
            @test Zygote.gradient(half_squares, p)[1] ≈ reference rtol = 1e-12
            @test Zygote.gradient(x -> FC.loss(x, slnm, AnalyticMethod(), mkt, scache), p)[1] ≈ reference rtol = 1e-12
        end

        # The Levenberg–Marquardt polish ends where the gradient of the loss vanishes, on the market surface too.
        @testset "Stationary on the market" begin
            progress("Stationary on the market")
            model = BlackScholesProcess(0.3)
            method = CosMethod(1024)
            res = calibrate(model, und, method, mkt)
            g = ForwardDiff.gradient(p -> FC.loss(p, model, und, method, mkt), res.OptimalParam)
            @test norm(g) < 1e-9
            # without it, the first stage stops at its own tolerances: not below the polished value, up to roundoff (when
            # the first stage reaches the optimum too, the two agree to ~1e-14 and either can be the lower one: with
            # ForwardDiff's duals on FinancialToolbox's vectorized broadcasts, rcalxrc08/FinancialToolbox.jl#100,
            # 0.049177790509088895 against 0.049177790509089304)
            @test calibrate(model, und, method, mkt; polish = false).OptimalValue >= res.OptimalValue * (1 - 1e-12)
            # a start point that cannot be priced (a too coarse Lewis gives a negative price): the Inf result, with and
            # without the polish (#38; with it, calibrate used to throw the DomainError of the loss)
            unpriceable(polish) = init(CalibrationProblem(HestonProcess(0.3, 0.2, 0.0, 1.0, -0.5, 0.04), und, LewisMethod(100.0, 501), mkt); polish = polish)
            stopped = unpriceable(true)
            @test solve!(unpriceable(false)).OptimalValue == solve!(stopped).OptimalValue == Inf
            @test_throws r"cannot be priced" sensitivities(stopped)
            # no model volatility at the quotes left out of the loss
            @test count(isnan, flatview(res.ModelVolatility)) == 9
            # the model volatilities come from the errors of the polish: the same as pricing the surface again
            cache = FC.loss_cache(model, und, method, mkt)
            @test maximum(abs, flatview(res.ModelVolatility)[cache.flat.positions] - surface_volatilities(res.model, und, method, mkt, cache.flat.positions)) <= 1e-9
            @test res.OptimalValue ≈ FC.loss(res.OptimalParam, model, und, method, mkt)
        end

        # LewisMethod(ε) (#47): the grid of each maturity chosen once, in the plan of the cache, at the start; the loss
        # prices with fixed grids, the values of choosing them at every pricing, and calibrate checks them again at the
        # optimum.
        @testset "Method sizes from a tolerance" begin
            progress("Method sizes from a tolerance")
            method = LewisMethod(1e-8)
            start = BlackScholesProcess(0.3)
            # the fixed methods of the plan, by maturity
            sized(cache) = last.(sort(collect(cache.plan.structure.methods); by = first))
            # the prices of the plan are those of choosing the sizes at every pricing
            prices_agree(cache, model, method) = solve(FC.with_model(cache.plan, model), cache.surface) == pricer(model, und, ZeroRate(mkt), method, cache.surface)
            cache = FC.loss_cache(start, und, method, mkt)
            @test sized(cache) isa Vector{<:LewisMethod{<:FinancialFFT.QuadratureGrid}}
            @test length(sized(cache)) == length(cache.active)
            # a grid per maturity: the short maturities need the wider ones
            @test first(sized(cache)).grid.A > last(sized(cache)).grid.A
            @test prices_agree(cache, start, method)
            # the start parameters are covered by their own grids; at a lower volatility the characteristic function decays
            # more slowly, and the grids are chosen again, wider
            p0 = FinancialMonteCarlo.parameter_vector(FinancialMonteCarlo.get_parameters(start))
            before = sized(cache)
            @test !FC.widen_plan!(cache, start, p0, false) && sized(cache) == before
            @test FC.widen_plan!(cache, start, [0.15], false)
            @test all(m.grid.A > c.grid.A for (m, c) in zip(sized(cache), before))
            # widened: they cover the start too
            @test !FC.widen_plan!(cache, start, p0, false)
            # calibrate chooses them again at its optimum: the optimum of the closed form
            res = calibrate(start, und, method, mkt)
            ref = calibrate(start, und, AnalyticMethod(), mkt)
            @test res.OptimalParam ≈ ref.OptimalParam rtol = 1e-8
            @test res.OptimalValue ≈ ref.OptimalValue rtol = 1e-6
            # a vertex of the first simplex that the grids of the start cannot price: the objective widens them, and
            # Nelder–Mead goes on (it stopped after 7 losses at the Inf vertex)
            @test calibrate(HestonProcess(0.3, 0.2, 0.0, 1.5, -0.6, 0.04), und, LewisMethod(1e-6), mkt, FC.Optim.NelderMead()).LossCalls > 100
            # CosMethod(ε) (#55): the terms and the tail of each maturity chosen once, the fixed form that prices as the
            # tolerance does at the start
            cos = CosMethod(1e-8)
            cache = FC.loss_cache(start, und, cos, mkt)
            # the fixed form, not the tolerance, in one concrete type (its name is internal to FinancialFFT)
            @test isconcretetype(eltype(sized(cache))) && eltype(sized(cache)) <: CosMethod && !(eltype(sized(cache)) <: typeof(cos))
            @test prices_agree(cache, start, cos)
            @test !FC.widen_plan!(cache, start, p0, false)
            # Heston at a larger volatility of the variance needs more terms at every maturity (Black–Scholes at a lower
            # volatility no longer does, with a range per strike: FinancialFFT#155)
            heston = HestonProcess(0.3, 0.2, 0.0, 1.5, -0.6, 0.04)
            cache = FC.loss_cache(heston, und, cos, mkt)
            before = sized(cache)
            @test FC.widen_plan!(cache, heston, [1.0, 0.2, 0.0, 1.5, -0.6, 0.04], false)
            @test all(m.grid.N > c.grid.N for (m, c) in zip(sized(cache), before))
            # the optimum of the closed form, to the tolerance of the optimizer (3e-8 here)
            @test calibrate(start, und, cos, mkt).OptimalParam ≈ ref.OptimalParam rtol = 1e-6
            # below the floor of the fixed form (DAX strikes up to 15000, ε = 1e-13): a smaller tail, the same prices (one tail a side
            # after FinancialFFT 0.11.8, rcalxrc08/FinancialFFT.jl#174)
            tiny = CosMethod(1e-13)
            small = FC.loss_cache(start, und, tiny, mkt)
            @test any(minimum(m.grid.tail) < 1e-14 for m in sized(small))
            @test prices_agree(small, start, tiny)
            # Kou, whose range widens towards its DAX optimum (FinancialFFT#101): the terms sized at the start are too
            # few on the way, and the first stage runs again from where it stopped once they are widened (the polish
            # alone ended at 3.6644e-3, choosing the terms at every pricing at 3.6623e-3)
            @test calibrate(KouProcess(0.2, 3.0, 0.5, 15.0, 10.0), und, CosMethod(1e-6), mkt).OptimalValue < 3.6625e-3
            # A vertex of Nelder–Mead that the sizes of the start cannot price, far from its best point: priced with sizes of its own, which
            # the rest of the search does not keep (D-028). NIG ended with 8 times the terms of its optimum, after 185 losses or more.
            nig = NormalInverseGaussianProcess(0.2, -0.03, 0.16)
            calibration = init(CalibrationProblem(nig, und, CosMethod(1e-6), mkt), FC.Optim.NelderMead())
            res = solve!(calibration)
            terms(cache) = sum(m.grid.N for m in sized(cache))
            @test terms(calibration.loss_cache) < 1.5 * terms(FC.loss_cache(FinancialMonteCarlo.with_parameters(nig, res.OptimalParam), und, CosMethod(1e-6), mkt))
            @test res.LossCalls < 150
            @test res.OptimalParam ≈ calibrate(nig, und, CosMethod(1e-6), mkt).OptimalParam rtol = 1e-5
            # Sizes that grow at the optimum without changing the loss there: the polish follows, not the first stage again (30 losses).
            res = calibrate(BlackScholesProcess(0.2), und, CosMethod(1e-6), mkt, FC.Optim.NelderMead())
            @test res.LossCalls < 25
            @test res.OptimalParam ≈ ref.OptimalParam rtol = 1e-6
            # Kou again, in its flat valley: every polish moves to parameters that need more terms, and the last one ends at sizes that
            # meet the tolerance (three polishes were too few: 3.662353e-3)
            @test calibrate(KouProcess(0.2, 3.0, 0.5, 15.0, 10.0), und, CosMethod(1e-6), mkt, FC.Optim.NelderMead()).OptimalValue < 3.66235e-3
            # A trial point of the line search whose size exceeds that of the method: an Inf loss, not the end of the
            # calibration (Variance Gamma stopped with an error with CosMethod(1e-4), in 0.6 too). At the optimum
            # the error of the method is shown.
            vg = VarianceGammaProcess(0.2, -0.03, 0.16)
            cache = FC.loss_cache(vg, und, CosMethod(1e-4), mkt)
            @test !FC.widen_plan!(cache, vg, [0.0001, -1.0, 100.0], true)
            @test_throws ArgumentError FC.widen_plan!(cache, vg, [0.0001, -1.0, 100.0], false)
            @test calibrate(vg, und, CosMethod(1e-4), mkt).OptimalParam ≈ calibrate(vg, und, CosMethod(1e-7), mkt).OptimalParam rtol = 1e-4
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

        # The calibrated parameters as a function of the market, through the implicit function theorem. On Black-Scholes
        # every quote in the loss weighs the same: ∂σ*/∂vᵢ = 1/n.
        @testset "calibrated_parameters" begin
            progress("calibrated_parameters")
            model = BlackScholesProcess(0.3)
            method = CosMethod(1024)
            n = sum(length, FC.loss_cache(model, und, method, mkt).quoted)
            calibration = init(CalibrationProblem(model, und, method, mkt))
            x0 = market_inputs(und, mkt)
            # before solve! there is no solution to differentiate
            @test_throws r"run solve!" calibrated_parameters(calibration, x0)
            res = solve!(calibration)
            @test calibrated_parameters(calibration, x0) == res.OptimalParam
            i = FC.quote_range(mkt, 4)[5]
            bump(h) = (x = x0 .+ zero(h); x[i] += h; x)
            ∂σ = ForwardDiff.derivative(h -> calibrated_parameters(calibration, bump(h)), 0.0)
            @test ∂σ ≈ [1 / n] rtol = 1e-8
            h = 1e-4
            @test ∂σ ≈ (calibrated_parameters(calibration, bump(h)) - calibrated_parameters(calibration, bump(-h))) / 2h rtol = 1e-4
            @test_throws DimensionMismatch calibrated_parameters(calibration, x0[2:end])
            # a Hessian that is not that of a minimum is reported, not used in silence (#88)
            wrong, right = [init(CalibrationProblem(BlackScholesProcess(0.3), und, method, mkt)) for method in (WrongSecondDerivative(), AnalyticMethod())]
            @test solve!(wrong).OptimalParam ≈ solve!(right).OptimalParam rtol = 1e-8
            @test_logs (:warn, r"negative eigenvalue.*WrongSecondDerivative") sensitivities(wrong)
            @test_logs sensitivities(right)
            # the dividend of DAX is a curve: its flat equivalent at every maturity
            parts = split_market_inputs(mkt, x0)
            @test parts.vols == mkt.Volatility && parts.spot == und.S0 && parts.rates == mkt.ZeroRates
            @test parts.dividends == [FC.implied_dividend(und, t) for t in mkt.TimeToMaturity]
        end

        @testset "Numerical methods agree" begin
            progress("Numerical methods agree")
            p0 = [0.2, -0.03, 0.16]
            model = NormalInverseGaussianProcess(0.2, -0.03, 0.16)
            args = (collect(mkt.Strikes[1]), mkt.ZeroRates[1], mkt.TimeToMaturity[1])
            ref = smile_prices(model, und, CarrMadanMethod(400.0, 14), p0, args...)
            for m in (CarrMadanLewisMethod(400.0, 14), CosMethod(256))
                @test isapprox(smile_prices(model, und, m, p0, args...), ref; rtol = 1e-3)
            end
        end

        @testset "Shifted lognormal mixture" begin
            progress("Shifted lognormal mixture")
            Random.seed!(0)
            model = ShiftedProcess(LogNormalMixture(ntuple(_ -> 0.2, 4), Tuple(rand(3) / 4)), -0.22)
            method = AnalyticMethod()
            p0 = FinancialMonteCarlo.parameter_vector(FinancialMonteCarlo.get_parameters(model))
            @test length(p0) == 8
            @test FC.loss(p0, model, und, method, mkt) < 1e4
        end
    end

    @testset "Float32" begin
        progress("Float32")
        raw = retriever(CalibrationID("Dax", "22Aug2016", "EUR"), IOFileInputStrategy())
        und, mkt = adapter(raw, Float32)
        @test und.S0 isa Float32
        @test mkt isa MarketData{Float32}
        @test eltype(flatview(mkt.Volatility)) == Float32

        model = ShiftedProcess(LogNormalMixture(ntuple(_ -> 0.2f0, 4), ntuple(_ -> 0.1f0, 3)), -0.22f0)
        p0 = FinancialMonteCarlo.parameter_vector(FinancialMonteCarlo.get_parameters(model))
        @test eltype(p0) == Float32
        prices = smile_prices(model, und, AnalyticMethod(), p0, collect(mkt.Strikes[1]), mkt.ZeroRates[1], mkt.TimeToMaturity[1])
        @test eltype(prices) == Float32
        @test FC.loss(p0, model, und, AnalyticMethod(), mkt) isa Float32

        nig = NormalInverseGaussianProcess(0.2f0, -0.03f0, 0.16f0)
        method = CarrMadanMethod(400.0f0, 14, 0.75f0)
        @test FC.loss(FinancialMonteCarlo.parameter_vector(FinancialMonteCarlo.get_parameters(nig)), nig, und, method, mkt) isa Float32
    end

    # The first stage in Float32 stops at the rounding of the loss (D-030). Black–Scholes took 59 losses, 4 in Float64, and
    # the simplex of Nelder–Mead on the mixture was a few ulps wide from 700 losses to its limit of 1000 iterations, 5200 losses.
    @testset "First stage in Float32" begin
        progress("First stage in Float32")
        raw = retriever(CalibrationID("Dax", "22Aug2016", "EUR"), IOFileInputStrategy())
        (und, mkt), (und32, mkt32) = adapter(raw, Float64), adapter(raw, Float32)
        res = calibrate(BlackScholesProcess(0.2f0), und32, CosMethod(256), mkt32)
        @test res.LossCalls <= 35
        @test res.OptimalParam ≈ calibrate(BlackScholesProcess(0.2), und, CosMethod(256), mkt).OptimalParam rtol = 1e-3
        mixture(T) = ShiftedProcess(LogNormalMixture((T(0.2), T(0.25), T(0.3)), (T(0.2), T(0.3))), T(-0.1))
        res = @test_logs min_level = Base.CoreLogging.Warn calibrate(mixture(Float32), und32, AnalyticMethod(), mkt32, FC.Optim.NelderMead())
        @test res.Converged && res.Iterations < 1000
        @test res.OptimalValue < 1.02 * calibrate(mixture(Float64), und, AnalyticMethod(), mkt, FC.Optim.NelderMead()).OptimalValue
        # options that are passed are used as they are
        limited = @test_logs (:warn, r"iteration limit") calibrate(mixture(Float32), und32, AnalyticMethod(), mkt32, FC.Optim.NelderMead(), FC.Optim.Options(g_tol = 1e-6, iterations = 500))
        @test !limited.Converged && limited.Iterations == 500
    end

    @testset "calibrate with the surface and the quotes (#129)" begin
        progress("calibrate with the surface and the quotes")
        raw = retriever(CalibrationID("Dax", "22Aug2016", "EUR"), IOFileInputStrategy())
        (; und, rate, surface, vols, dates) = FC.adapted_quotes(raw)
        # the quotes of low vega are out, a maturity without any other would be too, and the options are out of the money
        everything = FC.adapted_quotes(raw; min_vega = 0)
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

        ragged = [vols[FC.maturity_offsets(surface.K)[i]:(FC.maturity_offsets(surface.K)[i+1]-1)] for i in eachindex(surface.T)]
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
        small = FC.adapted_quotes(raw, Float32)
        res32 = calibrate(BlackScholesProcess(0.2f0), small.und, small.rate, AnalyticMethod(), small.surface, small.vols)
        @test res32.model isa BlackScholesProcess{Float32} && res32.diagnostics.volatilities isa Vector{Float32} && res32.diagnostics.loss isa Float32
    end

    @testset "Derivatives through calibrate, ForwardDiff (#129)" begin
        progress("Derivatives through calibrate, ForwardDiff")
        (; und, rate, surface) = FC.adapted_quotes(retriever(CalibrationID("Dax", "22Aug2016", "EUR"), IOFileInputStrategy()))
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
        vega = blsvega.(und.S0, flatview(surface.K), FC.spread_over_quotes([FC.zero_rate_to(rate, t) for t in T], surface.K), FC.spread_over_quotes(T, surface.K), 0.25, FC.spread_over_quotes([FC.implied_dividend(und, t) for t in T], surface.K))
        @test maximum(abs, g .* vega .- 1 / n) <= 1e-6 / n
    end

    @testset "AnalyticMethod on a model without closed form" begin
        progress("AnalyticMethod on a model without closed form")
        und = FinancialMonteCarlo.Underlying(100.0)
        model = NormalInverseGaussianProcess(0.2, -0.03, 0.16)
        @test_throws MethodError smile_prices(model, und, AnalyticMethod(), [0.2, -0.03, 0.16], [100.0], 0.01, 1.0)
    end
end
