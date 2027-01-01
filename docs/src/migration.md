# Move from 0.8 to 0.9

Version 0.9 has one function, `calibrate`. It takes the arguments of `pricer` and the quotes, and you differentiate it directly. The types for the market and the problem, and the functions for the derivatives, are gone. Find your old name in the lists below.

With version 0.8:

```julia
und, mkt = adapter(raw)
calibration = init(CalibrationProblem(model, und, method, mkt))
res = solve!(calibration)
sensitivities(calibration) do model, und, rate
    pricer(model, und, rate, mc, payoff)
end.vols
```

With version 0.9:

```@example migration
using FinancialCalibrator, FinancialMonteCarlo, FinancialFFT, ForwardDiff

raw = retriever(CalibrationID("Dax", "22Aug2016", "EUR"), IOFileInputStrategy())
(; und, rate, surface, vols, dates) = adapter(raw)
model, method = NormalInverseGaussianProcess(0.2, -0.03, 0.16), CosMethod(1e-6)
res = calibrate(model, und, rate, method, surface, vols)

mc, payoff = MonteCarloConfiguration(10_000, 50), AsianFixedStrikeOption(1.0, 10_500.0)
fit(v) = calibrate(res.model, und, rate, method, surface, v).model
exotic(v) = pricer(fit(v), und, rate, mc, payoff)
ForwardDiff.gradient(exotic, vols)
nothing # hide
```

The new calls below use these variables, and the site runs each of them when it is built. They also use:

```@example migration
using FinancialMonteCarlo: parameter_vector
using ForwardDiff: derivative, gradient, jacobian
parameters(model) = parameter_vector(get_parameters(model))
prices = pricer(res.model, und, rate, method, surface)
maturities, strikes, is_call = surface.T, surface.K, surface.isCall
curve(rates) = ZeroRate(ImpliedCurve(rates, maturities))
rates = fill(0.01, length(maturities))
und2, vols2 = Underlying(1.01 * und.S0, und.d), vols .+ 0.001   # another market
model_prices(p) = pricer(with_parameters(model, p), und, rate, method, surface)
model_vols(p) = implied_vols(und, rate, surface, model_prices(p))
p = parameters(res.model)
settings = CalibrationSettings()
using FinancialCalibrator: Optim, NelderMead, AutoForwardDiff # hide
nothing # hide
```

## The market

`MarketData` is gone. A market is the four values `und`, `rate`, `surface` and `vols`.

| Version 0.8 | Version 0.9 |
|:--|:--|
| `und, mkt = adapter(raw)` | `(; und, rate, surface, vols, dates) = adapter(raw)` |
| `MarketData(T, dates, rates, strikes, vols)` | `EuropeanOptionSurface(maturities, strikes, is_call)`, `curve(rates)` |
| `MarketData(surface, und, rate; vols, refDate)` | `surface`, `vols` |
| `MarketData(surface, und, rate; prices, refDate)` | `implied_vols(und, rate, surface, prices)` |
| `mkt.TimeToMaturity`, `mkt.Strikes` | `surface.T`, `surface.K` |
| `mkt.MaturityDates` | `dates` |
| `mkt.ZeroRates`, `ZeroRate(mkt)` | `rate` |
| `flatview(mkt.Volatility)` | `vols` |
| `EuropeanOptionSurface(mkt, und)` | `surface` |
| `RawMarketData(date, spot, rates, dividends, vols)` | `RawMarketData(raw.SpotString, raw.RfString, raw.ImplDivString, raw.VolatString)`, the date is in the spot |
| `min_vega = 1e-3` | `reliable_quotes(und, rate, surface, vols; min_vega = 1e-3)`, `adapter(raw; min_vega = 1e-3)` |

`calibrate` used to leave out the quotes below `min_vega`. Now it uses every quote it gets, so choose them before.

## The calibration

`CalibrationProblem`, `init`, `solve`, `solve!` and `with_market` are gone. The options of `calibrate` are in `CalibrationSettings`, its last argument.

| Version 0.8 | Version 0.9 |
|:--|:--|
| `calibrate(model, und, method, mkt)` | `calibrate(model, und, rate, method, surface, vols)` |
| `solve(CalibrationProblem(model, und, method, mkt))` | `calibrate(model, und, rate, method, surface, vols)` |
| `solve!(with_market(calibration, mkt2))` | `calibrate(res.model, und, rate, method, surface, vols2)` |
| `solve!(with_market(calibration, und2, mkt2))` | `calibrate(res.model, und2, rate, method, surface, vols2)` |
| the keywords | `calibrate(model, und, rate, method, surface, vols, settings)` |
| `opt_method`, `opt_options` | `CalibrationSettings(optimizer = NelderMead(), options = Optim.Options(iterations = 500))` |
| `parametrization` | `CalibrationSettings(parametrization = default_parametrization(model))` |
| `autodiff`, `polish_backend` | `CalibrationSettings(autodiff = AutoForwardDiff(), polish_backend = AutoForwardDiff())` |
| `conditions_backend`, `implicit_backends` | `CalibrationSettings(conditions_backend = AutoForwardDiff(), hessian_backend = AutoForwardDiff())` |
| `polish = true` | always |
| `verbose = true` | `res.diagnostics` |

Load Optim.jl for its optimizers and ADTypes.jl for the names of the backends.

## The result

`CalibratedData` is gone. The result has the `model` and its `diagnostics`.

| Version 0.8 | Version 0.9 |
|:--|:--|
| `res.model` | `res.model` |
| `res.OptimalParam` | `parameters(res.model)` |
| `res.OptimalValue` | `res.diagnostics.loss` |
| `res.ModelVolatility` | `res.diagnostics.volatilities` |
| `res.Converged`, `res.Iterations` | `res.diagnostics.converged`, `res.diagnostics.iterations` |
| `res.LossCalls` | none |

## The derivatives

`sensitivities`, `calibrated_parameters`, `market_inputs` and `split_market_inputs` are gone. Differentiate a function that calls `calibrate`.

| Version 0.8 | Version 0.9 |
|:--|:--|
| `sensitivities(f, calibration).vols` | `gradient(exotic, vols)` |
| `sensitivities(calibration).κ.vols` | `gradient(v -> fit(v).κ, vols)` |
| `sensitivities(calibration).κ.spot` | `derivative(S0 -> calibrate(res.model, Underlying(S0, und.d), rate, method, surface, vols).model.κ, und.S0)` |
| `sensitivities(calibration).κ.rates` | `gradient(r -> calibrate(res.model, und, curve(r), method, surface, vols).model.κ, rates)` |
| `calibrated_parameters(calibration, x)` | `parameters(fit(vols))` |
| `ForwardDiff.jacobian(x -> calibrated_parameters(calibration, x), x)` | `jacobian(v -> parameters(fit(v)), vols)` |
| `market_inputs(und, mkt)`, `split_market_inputs(mkt, x)` | `und`, `rate`, `vols` |
| `vol_errors(p, model, method, mkt, cache)` | `model_vols(p) .- vols` |
| `FinancialCalibrator.loss(p, model, method, mkt, cache)` | `sum(abs2, model_vols(p) .- vols) / 2` |

```@example migration
Main.DocumentationFigures.run_tables("migration.md", @__MODULE__)  # hide
```

## The GPU

Move the options and the quotes, in place of the market: `adapt(CuArray, mkt)` becomes `adapt(CuArray, surface)` and `CuArray(vols)`.
