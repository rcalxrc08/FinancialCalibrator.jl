```@raw html
<div class="fc-page-head">
<p class="fc-kicker"><span>Guide</span> A breaking release</p>
```

# From 0.8 to 0.9

```@raw html
<p class="fc-page-lede">Version 0.9.0 has one function, <a href="../api/#FinancialCalibrator.calibrate"><code>calibrate</code></a>, with the arguments of <code>pricer</code> and the quotes. An
automatic differentiation package differentiates it directly. The types for the market, the problem and the result, and the functions for the derivatives, are gone.</p>
</div>
```

## In short

With version 0.8:

```julia
raw = retriever(CalibrationID("Dax", "22Aug2016", "EUR"), IOFileInputStrategy())
und, mkt = adapter(raw)
calibration = init(CalibrationProblem(model, und, method, mkt))
res = solve!(calibration)
s = sensitivities(calibration) do model, und, rate
    pricer(model, und, rate, mc, payoff)
end
s.vols
```

With version 0.9:

```@example migration
using FinancialCalibrator, FinancialMonteCarlo, FinancialFFT, ForwardDiff
using FinancialMonteCarlo: parameter_vector
using ForwardDiff: gradient, jacobian

raw = retriever(CalibrationID("Dax", "22Aug2016", "EUR"), IOFileInputStrategy())
(; und, rate, surface, vols, dates) = adapter(raw)
model, method = HestonProcess(0.3, 0.2, 0.0, 1.0, -0.5, 0.04), CosMethod(512)
res = calibrate(model, und, rate, method, surface, vols)

mc, payoff = MonteCarloConfiguration(10_000, 50), AsianFixedStrikeOption(1.0, 10_500.0)
function exotic(v)
    model = calibrate(res.model, und, rate, method, surface, v).model
    return pricer(model, und, rate, mc, payoff)
end
gradient(exotic, vols)
```

## Every old name

The lines on the right use the variables of the block above and those here. Each of them is run when this site is built.

```@example migration
p = parameter_vector(get_parameters(res.model))                # the parameters, a vector
prices = pricer(res.model, und, rate, method, surface)         # quotes given as prices
und2, vols2 = Underlying(1.01 * und.S0, und.d), vols .+ 0.001    # the next market
# a market of your own
maturities, strikes = [0.5, 1.0], [9_000.0, 10_500.0, 12_000.0]
is_call = [strikes .>= 10_500 for T in maturities]
settings = CalibrationSettings()
using FinancialCalibrator: Optim, NelderMead, AutoForwardDiff # hide
nothing # hide
```

### The market

| 0.8 | 0.9 |
|:--|:--|
| `und, mkt = adapter(raw)` | `(; und, rate, surface, vols, dates) = adapter(raw)` |
| `MarketData(T, dates, rates, strikes, vols)` | `EuropeanOptionSurface(maturities, [strikes, strikes], is_call)`, `ZeroRate(ImpliedCurve([0.01, 0.02], maturities))` |
| `mkt.TimeToMaturity`, `mkt.Strikes` | `surface.T`, `surface.K` |
| `mkt.MaturityDates` | `dates` |
| `mkt.ZeroRates` | `rate` |
| `flatview(mkt.Volatility)` | `vols` |
| `ZeroRate(mkt)`, `EuropeanOptionSurface(mkt, und)` | `rate`, `surface` |
| `MarketData(surface, und, rate; vols, refDate)` | `surface`, `vols` |
| `MarketData(surface, und, rate; prices, refDate)` | `implied_vols(und, rate, surface, prices)` |

The quotes are flat, or a vector per maturity. No date is needed.

### The calibration

| 0.8 | 0.9 |
|:--|:--|
| `calibrate(model, und, method, mkt)` | `calibrate(model, und, rate, method, surface, vols)` |
| `CalibrationProblem(model, und, method, mkt)` with `init`, `solve!` or `solve` | `calibrate(model, und, rate, method, surface, vols)` |
| `solve!(with_market(calibration, mkt2))` | `calibrate(res.model, und, rate, method, surface, vols2)` |
| `solve!(with_market(calibration, und2, mkt2))` | `calibrate(res.model, und2, rate, method, surface, vols2)` |

### Its keywords

| 0.8 | 0.9 |
|:--|:--|
| `calibrate(model, und, method, mkt, opt_method)` | `CalibrationSettings(optimizer = NelderMead())` |
| `calibrate(model, und, method, mkt, opt_method, opt_options)` | `CalibrationSettings(optimizer = NelderMead(), options = Optim.Options(iterations = 500))` |
| `parametrization = …` | `CalibrationSettings(parametrization = default_parametrization(model))` |
| `autodiff = …`, `polish_backend = …` | `CalibrationSettings(autodiff = AutoForwardDiff(), polish_backend = AutoForwardDiff())` |
| `calibrated_parameters(c, x; conditions_backend, implicit_backends)` | `CalibrationSettings(conditions_backend = AutoForwardDiff(), implicit_backends = (x = AutoForwardDiff(), y = AutoForwardDiff()))` |
| `min_vega = 1e-3` | `reliable_quotes(und, rate, surface, vols; min_vega = 1e-3)`, `adapter(raw; min_vega = 1e-3)` |
| `polish = true` | always |
| `verbose = true` | `res.diagnostics` |

The settings are the last argument: `calibrate(model, und, rate, method, surface, vols, settings)`. Load Optim for its optimizers and options, and ADTypes for the names of the backends.
`min_vega` chose the quotes at each calibration. Now `calibrate` uses every quote that it gets, in or out of the money, and `reliable_quotes` or `adapter` chooses them before.

### The result

| 0.8, `CalibratedData` | 0.9 |
|:--|:--|
| `res.model` | `res.model` |
| `res.OptimalParam` | `parameter_vector(get_parameters(res.model))` |
| `res.OptimalValue` | `res.diagnostics.loss` |
| `res.ModelVolatility` | `res.diagnostics.volatilities` |
| `res.Converged`, `res.Iterations` | `res.diagnostics.converged`, `res.diagnostics.iterations` |
| `res.LossCalls` | none |

The volatilities have the shape of `vols`. There is no `NaN` for a quote left out, since no quote is.

### The derivatives

| 0.8 | 0.9 |
|:--|:--|
| `calibrated_parameters(calibration, x)` | `parameter_vector(get_parameters(calibrate(res.model, und, rate, method, surface, vols).model))` |
| `ForwardDiff.jacobian(x -> calibrated_parameters(calibration, x), x)` | `jacobian(v -> parameter_vector(get_parameters(calibrate(res.model, und, rate, method, surface, v).model)), vols)` |
| `sensitivities(calibration).κ.vols` | `gradient(v -> calibrate(res.model, und, rate, method, surface, v).model.κ, vols)` |
| `sensitivities(calibration).κ.spot` | `ForwardDiff.derivative(S0 -> calibrate(res.model, Underlying(S0, und.d), rate, method, surface, vols).model.κ, und.S0)` |
| `sensitivities(calibration).κ.rates` | `gradient(r -> calibrate(res.model, und, ZeroRate(ImpliedCurve(r, surface.T)), method, surface, vols).model.κ, fill(0.01, length(surface.T)))` |
| `sensitivities(f, calibration).vols` | `gradient(v -> pricer(calibrate(res.model, und, rate, method, surface, v).model, und, rate, mc, payoff), vols)` |
| `market_inputs(und, mkt)`, `split_market_inputs(mkt, x)` | `und`, `rate`, `vols` |
| `vol_errors(p, model, method, mkt, cache)` | `implied_vols(und, rate, surface, pricer(with_parameters(model, p), und, rate, method, surface)) .- vols` |
| `FinancialCalibrator.loss(p, model, method, mkt, cache)` | `sum(abs2, implied_vols(und, rate, surface, pricer(with_parameters(model, p), und, rate, method, surface)) .- vols) / 2` |

```@example migration
Main.DocumentationFigures.run_tables("migration.md", @__MODULE__)  # hide
```

The vector of market inputs is gone: a function of any inputs builds the arguments of `calibrate` from them, and is differentiated.

### On the GPU

| 0.8 | 0.9 |
|:--|:--|
| `gmkt = adapt(CuArray, mkt)` | `gsurface, gvols = adapt(CuArray, surface), CuArray(vols)` |
