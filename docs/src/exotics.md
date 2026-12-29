```@raw html
<div class="fc-page-head">
<p class="fc-kicker"><span>Guide</span> Quote-to-risk</p>
```

# Sensitivities of exotics to the surface

```@raw html
<p class="fc-page-lede">A calibrated model is used to price what the quotes do not contain: American and Asian
options, barriers, a whole position. The price of such a contract depends on the quotes only through the calibration,
so its sensitivity to every quoted volatility, <strong>the bucketed vega of the contract with respect to the
surface</strong>, follows from the chain rule.</p>
</div>
```

```math
V^*(v) = V\big(p^*(v)\big), \qquad
\frac{\partial V^*}{\partial v_i} = \nabla_p V\big(p^*\big)^\top \frac{\partial p^*}{\partial v_i} .
```

``\partial p^* / \partial v`` comes from the implicit function theorem (see [Calibration](calibration.md)), and
``\nabla_p V`` from automatic differentiation through the pricer of the contract. Since
[`calibrated_parameters`](@ref) carries the rules of the first factor, both are one gradient of the composition, with
no matrix assembled by hand.

## The calibrated model

The Heston calibration of the [Calibration](calibration.md) page, on the same quotes:

```@example exotics
using FinancialCalibrator, FinancialMonteCarlo, FinancialFFT, FinancialToolbox, ForwardDiff, Dates

S0, r, d = 100.0, 0.02, 0.01
zero_rate = ZeroRate(r)
underlying = Underlying(S0, d)
maturities = [0.25, 0.5, 1.0, 2.0]
strikes = collect(70.0:5.0:130.0)
method = CosMethod(2^9)
heston_market = HestonProcess(0.5, 0.2, 0.0, 1.5, -0.7, 0.04)
function quoted_vols(T, row)
    calls = strikes .>= S0 * exp((r - d) * T)
    prices = pricer(heston_market, underlying, zero_rate, method, EuropeanOptionSmile(T, strikes, calls))
    prices = prices .* (1 .+ 0.01 .* sin.((row - 1) * length(strikes) .+ (1:length(strikes))))
    return blsimpv.(S0, strikes, r, T, prices, d, calls)
end
vols = reduce(vcat, [permutedims(quoted_vols(T, i)) for (i, T) in enumerate(maturities)])
dates = [Date(2026) + Day(round(Int, 365 * T)) for T in maturities]
mkt = MarketData(maturities, dates, fill(r, length(maturities)), strikes, vols)
variables = Parametrization(x -> [exp(x[1]), exp(x[2]), zero(x[1]), exp(x[3]), tanh(x[4]), exp(x[5])],
                            p -> [log(p[1]), log(p[2]), log(p[4]), atanh(p[5]), log(p[6])])
start = HestonProcess(0.3, 0.25, 0.0, 1.0, -0.3, 0.06)
calibration = init(CalibrationProblem(start, underlying, method, mkt; parametrization = variables, min_vega = 0))
solve!(calibration)
x₀ = market_inputs(underlying, mkt)
quotes = flatview(mkt.Volatility)   # every quote, maturity by maturity: the first entries of x₀
calibrated(w) = calibrated_parameters(calibration, [w; x₀[length(w)+1:end]])   # at the spot, dividends and rates of the market
nothing # hide
```

## A position, priced by Monte Carlo

FinancialMonteCarlo simulates the calibrated Heston and prices any of its payoffs, alone or combined into a position
with `+`, `-` and `*`. The position here is long an American put (strike 95, one year, Longstaff–Schwartz), short half
an Asian call (strike 100, one year, arithmetic average on the simulation dates) and long two European calls with a
maturity that no quote has (strike 110, eighteen months):

```@raw html
<div class="fc-grid fc-grid-3">
<div class="fc-card"><span class="fc-card-k">long 1 ×</span><h3>American put</h3><p>Strike 95, one year, exercised by Longstaff–Schwartz regressions.</p></div>
<div class="fc-card"><span class="fc-card-k is-amber">short ½ ×</span><h3>Asian call</h3><p>Strike 100, one year, arithmetic average on the simulation dates.</p></div>
<div class="fc-card"><span class="fc-card-k">long 2 ×</span><h3>European call</h3><p>Strike 110, eighteen months: a maturity that no quote has.</p></div>
</div>
```

```@example exotics
put, asian = AmericanOption(1.0, 95.0, false), AsianFixedStrikeOption(1.0, 100.0)
position = put - 0.5 * asian + 2 * EuropeanOption(1.5, 110.0)
mc = MonteCarloConfiguration(20_000, 50)
price(p) = pricer(with_parameters(start, p), underlying, zero_rate, mc, position)
value(w) = price(calibrated(w))
value(quotes)
```

The configuration reseeds its generator at every pricing, so `value` is a deterministic function of the quotes: its
derivative is the pathwise derivative of the estimator on fixed paths. One gradient gives the sensitivity to every
quote, through the simulation, the regressions of the American option and the calibration:

```@example exotics
∂V_∂v = ForwardDiff.gradient(value, quotes)
```

``\partial V^* / \partial v`` for every quote, maturity by maturity (the figure puts them back on the grid of the
surface: maturities in rows, strikes in columns). Its sum is the sensitivity to a parallel shift of the whole surface:

```@example exotics
(parallel_shift = sum(∂V_∂v), largest = maximum(abs, ∂V_∂v))
```

```@example exotics
Main.DocumentationFigures.exotic_tiles(∂V_∂v, maturities, strikes)  # hide
```

![Sensitivity of the position to every quoted volatility](assets/figures/exotic-light.svg)![Sensitivity of the position to every quoted volatility](assets/figures/exotic-dark.svg)

## Every market input, by name

[`sensitivities`](@ref) takes the price as a function of the model, the underlying and the zero rate, and gives its
derivatives in the whole market: the quotes, and the spot, the dividends and the rates, which enter the price twice,
directly and through the calibrated parameters.

```@example exotics
s = sensitivities(calibration) do model, und, rate
    pricer(model, und, rate, mc, position)
end
(value = s.value, spot = s.spot, dividends = s.dividends, rates = s.rates)
```

`s.spot` is the delta with the model calibrated again: the strikes and the quoted volatilities stay fixed as the spot
moves. `s.vols[i]` are the entries of `∂V_∂v` of the maturity `i`:

```@example exotics
maximum(abs, reduce(vcat, s.vols) - ∂V_∂v)
```

It differentiates the price once, in the variables of the calibration, the spot and the two curves, ``5 + 1 + 2 \times 4 = 14``
numbers here, and multiplies by the derivatives of the calibration. The gradient of the composition above carries one
direction per market input, ``52 + 1 + 2 \times 4 = 61``, through the simulation.

ForwardDiff differentiates the price by default. With more maturities a reverse backend is faster, four times on the DAX surface of nine
([the times](backends.md#From-the-market-to-an-exotic)): `sensitivities(f, calibration; autodiff = AutoEnzyme(; mode = Enzyme.Reverse, function_annotation = Enzyme.Const))`.

## The chain rule

Written out, it gives the same numbers: the sensitivities of the price to the parameters, at the calibrated point, times
those of the parameters to the quotes.

```@example exotics
p = calibrated(quotes)
∂p_∂v = ForwardDiff.jacobian(calibrated, quotes)
maximum(abs, ∂V_∂v - transpose(∂p_∂v) * ForwardDiff.gradient(price, p))
```

The test suite also checks the gradient of an Asian option against recalibrating and repricing with a quote moved
both ways.

## Caveats

- The derivative is that of the Monte Carlo estimator, with its own statistical error: more paths make it converge to
  the derivative of the price, and the same seed for the two sides of a finite difference makes the check above
  meaningful.
- The pathwise derivative misses what moves a discontinuity of the payoff: the knock-out of a barrier, the jump of a
  binary option. Their sensitivities from the pathwise derivative are biased; the likelihood ratio and Vibrato
  estimators of [VibratoMonteCarlo.jl](https://github.com/rcalxrc08/VibratoMonteCarlo.jl) are the remedy for the
  payoffs they cover.
- The calibrated Heston of this example does not satisfy the Feller condition (``2 \kappa \theta < \sigma^2``), so the
  simulated variance reaches its floor, and the price has kinks in the parameters. The derivative is exact between
  them, but a finite difference that crosses them is not: a check needs small bumps (``10^{-6}`` in volatility).
