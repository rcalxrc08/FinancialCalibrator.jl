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
[`calibrate`](@ref) carries the rules of the first factor, both are one gradient of a function that calibrates and prices:

```julia
v -> pricer(calibrate(solution, und, rate, method, surface, v).model, und, rate, mc, payoff)
```

## The calibrated model

The market and the model of the [Calibration](calibration.md) page:

```@example exotics
using FinancialCalibrator, FinancialMonteCarlo, FinancialFFT, ForwardDiff

S0, r, d = 100.0, 0.02, 0.01
und, rate = Underlying(S0, d), ZeroRate(r)
maturities = [0.25, 0.5, 1.0, 2.0]
strikes = collect(70.0:5.0:130.0)
is_call = [strikes .>= S0 * exp((r - d) * T) for T in maturities]
surface = EuropeanOptionSurface(maturities, fill(strikes, length(maturities)), is_call)
method = CosMethod(2^9)
prices = pricer(HestonProcess(0.5, 0.2, 0.0, 1.5, -0.7, 0.04), und, rate, method, surface)
vols = implied_vols(und, rate, surface, prices .* (1 .+ 0.01 .* sin.(eachindex(prices))))

start = HestonProcess(0.3, 0.25, 0.0, 1.0, -0.3, 0.06)
solution = calibrate(start, und, rate, method, surface, vols).model
```

The functions below calibrate again, from `solution`: a calibration that starts from its solution takes few iterations.

## A position, priced by Monte Carlo

FinancialMonteCarlo simulates the calibrated model and prices any of its payoffs, alone or combined into a position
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
function value(v)
    model = calibrate(solution, und, rate, method, surface, v).model
    return pricer(model, und, rate, mc, position)
end
value(vols)
```

The configuration reseeds its generator at every pricing, so `value` is a deterministic function of the quotes: its
derivative is the pathwise derivative of the estimator on fixed paths. One gradient gives the sensitivity to every
quote, through the simulation, the regressions of the American option and the calibration:

```@example exotics
∂V_∂v = ForwardDiff.gradient(value, vols)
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

## The same gradient in reverse mode

ForwardDiff carries one direction for each quote through the simulation, and runs the calibration and the simulation once for each chunk of up to 12 quotes. A reverse mode
runs them once, whatever the number of quotes. On a surface of a hundred quotes that is the difference between seconds and a few prices of the exotic
([the times](backends.md#From-the-market-to-an-exotic)). `value` stays as it is:

```julia
using Enzyme, Mooncake
import DifferentiationInterface as DI
DI.gradient(value, DI.AutoMooncake(; config = nothing), vols)
mode = Enzyme.set_runtime_activity(Enzyme.Reverse)
DI.gradient(value, DI.AutoEnzyme(; mode), vols)
```

Enzyme needs its runtime activity for a position, a sum of payoffs. For a single payoff, such as `asian`, `Enzyme.Reverse` is enough.

Zygote does not differentiate the simulation, which writes into its arrays.

## The spot, the dividends and the rates

They enter the price twice, directly and through the calibrated parameters. The function builds the `Underlying` and the `ZeroRate` once and gives them to both calls. The inputs are
few, a case for ForwardDiff:

```@example exotics
function value_at((S0, d, r))
    und, rate = Underlying(S0, d), ZeroRate(r)
    model = calibrate(solution, und, rate, method, surface, vols).model
    return pricer(model, und, rate, mc, position)
end
delta, ∂V_∂d, ∂V_∂r = ForwardDiff.gradient(value_at, [S0, d, r])
(; delta, ∂V_∂d, ∂V_∂r)
```

`delta` is that of the model calibrated again: the strikes and the quoted volatilities stay fixed as the spot
moves. With the model fixed it is another number:

```@example exotics
ForwardDiff.derivative(S0 -> pricer(solution, Underlying(S0, d), rate, mc, position), S0)
```

### Second derivatives

ForwardDiff differentiates the calibration twice. The gamma of the European call of the position, priced by `method` and with the model calibrated again at each spot:

```@example exotics
function call_at(S0)
    und = Underlying(S0, d)
    model = calibrate(solution, und, rate, method, surface, vols).model
    return pricer(model, und, rate, method, EuropeanOption(1.5, 110.0))
end
call_delta(S0) = ForwardDiff.derivative(call_at, S0)
(delta = call_delta(S0), gamma = ForwardDiff.derivative(call_delta, S0))
```

Not by Monte Carlo: the pathwise second derivative misses the kink of the payoff.

## The chain rule

Written out, it gives the same numbers: the sensitivities of the price to the parameters, at the calibrated point, times
those of the parameters to the quotes.

```@example exotics
parameters(model) = collect(get_parameters(model))
calibrated(v) = parameters(calibrate(solution, und, rate, method, surface, v).model)
price(p) = pricer(with_parameters(solution, p), und, rate, mc, position)
∂p_∂v = ForwardDiff.jacobian(calibrated, vols)
∇V = ForwardDiff.gradient(price, parameters(solution))
maximum(abs, ∂V_∂v - transpose(∂p_∂v) * ∇V)
```

This way the simulation carries one direction per parameter, six, and `∂p_∂v` serves every contract priced with the same calibration.

## Caveats

- The derivative is that of the Monte Carlo estimator, with its own statistical error: more paths make it converge to
  the derivative of the price.
- The pathwise derivative misses what moves a discontinuity of the payoff: the knock-out of a barrier, the jump of a
  binary option. Their sensitivities from the pathwise derivative are biased; the likelihood ratio and Vibrato
  estimators of [VibratoMonteCarlo.jl](https://github.com/rcalxrc08/VibratoMonteCarlo.jl) are the remedy for the
  payoffs they cover.
- The estimator is not smooth in its inputs: the simulated variance of this example reaches its floor, since the calibrated model does not satisfy the Feller condition
  (``2 \kappa \theta < \sigma^2``), and the exercise of the American put is decided path by path. The derivative is exact between these points,
  but a finite difference that crosses one is not. A calibration, on the other side, ends within a tolerance, and a bump of a quote below ``10^{-6}`` can be lost in it. So check the two factors
  of the chain rule one at a time: the calibration with a bump of ``10^{-5}``, the price with a bump of ``10^{-7}`` of the parameters, with the same seed on the two sides.
- Variance Gamma and NIG draw their random times by rejection: the same seed gives other draws after a small move of a parameter, and a finite difference on few paths is mostly noise.
  Automatic differentiation has the derivative of each draw. A check needs many paths and a wide bump.
