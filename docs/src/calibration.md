```@raw html
<div class="fc-page-head">
<p class="fc-kicker"><span>Guide</span> From quotes to parameters to sensitivities</p>
```

# Calibration

```@raw html
<p class="fc-page-lede">Calibrating a model means choosing its parameters so that its prices reproduce the quoted
ones. This page calibrates a model to four smiles with <a href="../api/#FinancialCalibrator.calibrate"><code>calibrate</code></a>,
explains each step, and differentiates the calibrated parameters with respect to the quotes, the spot, the dividends and the rates:
<code>calibrate</code> is a function like any other for an automatic differentiation package, <strong>which does not see the optimizer</strong>.</p>
</div>
```

## The problem

The market quotes prices ``m_1, \dots, m_n`` of European options with strikes ``K_i`` and maturities ``T_i``: here 13
strikes on each of four maturities, out of the money (puts below the forward, calls above it), whose prices hold no
intrinsic value. Their implied volatilities ``v_i`` invert the formula of Black and Scholes ``C_{bs}``:
``C_{bs}(S_0, K_i, r, T_i, v_i, d) = m_i``.

A model with parameters ``p`` gives the prices ``C_i(p)``, computed with the `pricer` of FinancialMonteCarlo by any
pricing method. Their implied volatilities ``\sigma_i(p)`` are the model volatilities, and the
calibration minimises the volatility errors

```math
e_i(p) = \sigma_i(p) - v_i, \qquad L(p, v) = \frac{1}{2} \sum_{i=1}^n e_i(p)^2 .
```

Volatilities rather than prices put the errors of all the strikes on one scale: the price of a far out of the money
option is a small number, and an error on it of the size of the error at the money would be a large error in
volatility.

The model here is Heston's; any other takes the same calls. The variance ``V`` of the log-price reverts at the speed ``\kappa`` to the level
``\theta``,

```math
\frac{dS_t}{S_t} = (r - d)\,dt + \sqrt{V_t}\,dW_t, \qquad dV_t = \kappa (\theta - V_t)\,dt + \sigma \sqrt{V_t}\,dZ_t,
\qquad d\langle W, Z\rangle_t = \rho\,dt, \qquad V_0 = \sigma_0^2,
```

`HestonProcess(σ, σ₀, λ, κ, ρ, θ)`, with no market price of volatility risk (``\lambda = 0``).

## The market

A market is made of the arguments of `pricer`, the underlying, the zero rate and the options, and of the quotes:

- `und`, an `Underlying`: the spot and the dividends, flat or a curve;
- `rate`, a `ZeroRate`: flat or a curve;
- `surface`, an `EuropeanOptionSurface`: the maturities, and the strikes and the call flags of each. The maturities need not have the same strikes;
- `vols`: one implied volatility per option, flat in the order of `flatview(surface.K)`, maturity by maturity, or a vector per maturity.

[`adapter`](@ref) returns them for the market data that it can read ([Market data](api.md#Market-data)). Here they are written out. The quotes are prices
of the model itself, with ``p = (0.5, 0.2, 0, 1.5, -0.7, 0.04)``, moved by up to 1%, which no Heston model fits exactly, and [`implied_vols`](@ref) turns them into volatilities:

```@example calibration
using FinancialCalibrator, FinancialMonteCarlo, FinancialFFT
using ForwardDiff, LinearAlgebra

S0, r, d = 100.0, 0.02, 0.01
und, rate = Underlying(S0, d), ZeroRate(r)
maturities = [0.25, 0.5, 1.0, 2.0]
strikes = collect(70.0:5.0:130.0)
is_call = [strikes .>= S0 * exp((r - d) * T) for T in maturities]   # out of the money
surface = EuropeanOptionSurface(maturities, fill(strikes, length(maturities)), is_call)

method = CosMethod(2^9)
truth = HestonProcess(0.5, 0.2, 0.0, 1.5, -0.7, 0.04)
prices = pricer(truth, und, rate, method, surface)
vols = implied_vols(und, rate, surface, prices .* (1 .+ 0.01 .* sin.(eachindex(prices))))
length(vols)
```

### The quotes to leave out

[`calibrate`](@ref) uses every quote that it gets. Two kinds of quotes harm it:

- an option in the money is mostly intrinsic value, and its implied volatility is ill-conditioned: put only the options out of the money in `surface`;
- a price far below the accuracy of the pricing method gives an implied volatility that moves erratically with the parameters, and a loss that is not smooth.
  [`reliable_quotes`](@ref) leaves out the quotes whose vega, at the quoted volatility, is below `min_vega` times the spot (`1e-3` by default):

```@example calibration
reliable_surface, reliable_vols = reliable_quotes(und, rate, surface, vols)
length(reliable_vols)
```

`adapter` does both. The method of this page prices every one of the 52 quotes to rounding, so it keeps them all.

## The variables of the search

The parameters are constrained: ``\sigma``, ``\sigma_0``, ``\kappa`` and ``\theta`` are positive, and ``|\rho| < 1``;
and ``\lambda`` is not determined by the quotes at all, since only ``\kappa + \lambda`` enters the prices. A
[`Parametrization`](@ref) searches over unconstrained variables ``x``, with
``p = (e^{x_1}, e^{x_2}, 0, e^{x_3}, \tanh x_4, e^{x_5})``, so that every step gives a valid model, and ``\lambda`` stays
at zero. Each model has a [`default_parametrization`](@ref), which the calibration uses when no other is given. That of Heston is this one,
spelled out here to show how one is written:

```@example calibration
variables = Parametrization(
    x -> [exp(x[1]), exp(x[2]), zero(x[1]), exp(x[3]), tanh(x[4]), exp(x[5])],
    p -> [log(p.σ), log(p.σ₀), log(p.κ), atanh(p.ρ), log(p.θ)])
settings = CalibrationSettings(parametrization = variables)
start = HestonProcess(0.3, 0.25, 0.0, 1.0, -0.3, 0.06)
nothing # hide
```

The search starts from the parameters of `start`. [`CalibrationSettings`](@ref) holds everything about how the calibration works, the optimizer included, and is optional.

## Derivatives of the model volatilities

The model volatility ``\sigma_i(p)`` solves ``C_{bs}(S_0, K_i, r, T_i, \sigma_i, d) = C_i(p)``. By the implicit function
theorem its derivatives are those of the price, divided by the vega ``\nu_i = \partial_\sigma C_{bs}`` at
``\sigma_i``:

```math
\frac{\partial \sigma_i}{\partial p_j} = \frac{1}{\nu_i} \frac{\partial C_i}{\partial p_j},
```

and this is how the rules of `blsimpv` (FinancialToolbox) differentiate it, without going through the iterations of its
solver. The model volatilities are two calls, and their Jacobian ``J = \partial_x \sigma = \partial_x e`` is one evaluation of them in dual numbers, through
the characteristic exponent, the pricing method and the implied volatility:

```@example calibration
function model_volatilities(x)   # of the variables of the search
    model = with_parameters(start, variables.to_params(x))
    return implied_vols(und, rate, surface, pricer(model, und, rate, method, surface))
end
size(ForwardDiff.jacobian(model_volatilities, variables.from_params(get_parameters(start))))
```

## Levenberg–Marquardt

[`calibrate`](@ref) minimises ``L`` in two stages. An Optim optimizer (by default `LBFGS(linesearch = MoreThuente())`, with
the gradients of `autodiff`, or `NelderMead()` when `autodiff` is finite differences; any other, with its options, as
`optimizer` and `options` of the settings) finds the basin; Levenberg–Marquardt then brings the solution to where the
gradient of ``L`` vanishes, which an optimizer stopped by its own tolerances does not reach, and which the
sensitivities below need. The default options stop the optimizer early (`g_tol = 1e-6`, against Optim's `1e-8`), since
the refinement converges from there in a few steps: on DAX the same optimum for every model tried, in half the time for
Kou and Merton. In `Float32` the gradient is not known to `1e-6`: there the optimizer stops where the loss changes by its rounding only. Where the parameters cannot be priced, ``L = \infty``, which the optimizer ranks as the worst point. Gauss–Newton linearises the errors around the current point,
``e(x + \delta) \approx e(x) + J \delta``, and takes the least squares solution of ``J \delta = -e``. Levenberg and
Marquardt add a damping ``\mu > 0``:

```math
\left(J^\top J + \mu D\right) \delta = -J^\top e, \qquad D = \operatorname{diag}\left(J^\top J\right).
```

For ``\mu \to 0`` the step is the Gauss–Newton one; for a large ``\mu`` it is a short step along the gradient
``-J^\top e`` of the loss, scaled by ``D`` (Marquardt's choice, which makes the step independent of the units of the
parameters). ``\mu`` is divided after a step that decreases the loss, which is accepted, and multiplied after one that
does not, or whose parameters are invalid (the pricing throws), which is rejected.

```@example calibration
res = calibrate(start, und, rate, method, surface, vols, settings)
```

`res.model` is the calibrated model, ready for `pricer`. Its parameters, next to those that generated the quotes:

```@example calibration
parameters(model) = collect(get_parameters(model))   # σ, σ₀, λ, κ, ρ, θ
[parameters(truth) parameters(res.model)]
```

```@example calibration
Main.DocumentationFigures.calibration_tiles(res, vols, model_volatilities, variables)  # hide
```

`res.diagnostics` has the `loss`, whether the optimizer `converged` and in how many `iterations`, and the `volatilities` of the calibrated model at the quotes:

![Implied volatilities of the quotes and of the calibrated Heston model](assets/figures/calibration-light.svg)![Implied volatilities of the quotes and of the calibrated Heston model](assets/figures/calibration-dark.svg)

## Identifiability

How well the quotes determine the parameters shows in the singular values of ``J``: near the optimum the loss is
about ``\frac{1}{2} \|e + J \delta\|^2``, so a move ``\delta`` along a right singular vector of ``J`` changes the
volatilities by its singular value times ``\|\delta\|``. A small singular value is a combination of parameters that the
quotes hardly see.

```@example calibration
J = ForwardDiff.jacobian(model_volatilities, variables.from_params(get_parameters(res.model)))
F = svd(J)
[F.S F.V[:, end]]   # the singular values, and the direction of the smallest
```

![Singular values of the Jacobian and the weakest direction](assets/figures/identifiability-light.svg)![Singular values of the Jacobian and the weakest direction](assets/figures/identifiability-dark.svg)

The weakest direction, in the variables ``x = (\log \sigma, \log \sigma_0, \log \kappa, \operatorname{artanh} \rho,
\log \theta)``, is mostly ``\log \kappa``, with the volatility of the variance and the level ``\theta``
compensating it: the speed of mean reversion shows only in how the smile changes with the maturity, and four
maturities up to two years see it weakly.

## Sensitivity of the calibrated parameters to the quotes

How do the calibrated parameters ``x^*`` move when a quote moves? The implicit function theorem
([Dini's theorem](references.md#Implicit-function-theorem)) gives the derivatives of the calibration without differentiating the optimizer. At the optimum the gradient of the loss vanishes,

```math
g(x^*, v) = \partial_x L(x^*, v) = J^\top e(x^*) = 0,
```

and where ``\partial_x g`` is invertible

```math
\frac{\partial x^*}{\partial v} = -\left(\partial_x g\right)^{-1} \partial_v g = H^{-1} J^\top,
\qquad H = \partial^2_x L = J^\top J + \sum_{i=1}^n e_i \, \partial^2_x e_i ,
```

since ``\partial_v g = -J^\top``.
These are the rules that [`calibrate`](@ref) has for ForwardDiff, Zygote, Mooncake and Enzyme: forward mode
multiplies by ``H^{-1} J^\top``, reverse mode by its transpose, both with the factors of one Hessian. So a derivative of the calibration is a derivative of a function that calls it. The
Jacobian ``\partial p^* / \partial v``, a row per parameter and a column per quote:

```@example calibration
calibrated(v) = parameters(calibrate(res.model, und, rate, method, surface, v).model)
∂p_∂v = ForwardDiff.jacobian(calibrated, vols)
size(∂p_∂v)
```

The settings are left out from here on, since the default variables are the same. The function starts from `res.model`, the solution, not from `start`: ForwardDiff calls it once for each chunk of inputs, five times here, and each call is a calibration.

One parameter is a gradient, here the speed of mean reversion:

```@example calibration
κ_of(v) = calibrate(res.model, und, rate, method, surface, v).model.κ
∂κ_∂v = ForwardDiff.gradient(κ_of, vols)
∂κ_∂v ≈ ∂p_∂v[4, :]
```

The columns go maturity by maturity: the strikes of the first maturity, then those of the second, and
so on. Row by row, on the grid of the quotes:

![The sensitivity of each calibrated parameter to each quote](assets/figures/implicit-light.svg)![The sensitivity of each calibrated parameter to each quote](assets/figures/implicit-dark.svg)

The quoted volatilities depend on the prices
through the inverse of the vega, ``\partial v_i / \partial m_i = 1 / \nu_i``, so the sensitivities to the quoted
prices are

```math
\frac{\partial p^*}{\partial m} = \frac{\partial p^*}{\partial v} \operatorname{diag}\left(\frac{1}{\nu_1}, \dots, \frac{1}{\nu_n}\right).
```

[`implied_vols`](@ref) is differentiable too, so `m -> calibrated(implied_vols(und, rate, surface, m))` has these derivatives.

A check on one quote, the put with strike 85 at one year, against moving its volatility by a basis point both ways and
recalibrating:

```@example calibration
i = 2 * length(strikes) + 4   # the fourth strike of the third maturity
recalibrate(h) = calibrated(vols .+ h .* (eachindex(vols) .== i))
h = 1e-4
[∂p_∂v[:, i] (recalibrate(h) - recalibrate(-h)) / 2h]   # implicit, recalibrated
```

The implicit derivatives match the recalibration to the accuracy of the finite difference. The parameter ``\lambda`` (row 3), which the
parametrization fixes, has no sensitivity.

### The spot, the dividends and the rates

They move the model prices of the quotes, at fixed strikes and fixed quoted volatilities. `calibrate` is differentiable in them as well: build the `Underlying` and the
`ZeroRate` from the variables.

```@example calibration
function calibrated_at((S0, d, r))
    und, rate = Underlying(S0, d), ZeroRate(r)
    return parameters(calibrate(res.model, und, rate, method, surface, vols).model)
end
# columns: the spot, the dividend yield, the rate
ForwardDiff.jacobian(calibrated_at, [S0, d, r])
```

A curve goes the same way, with a derivative for each of its nodes. The rows of the four rates sum to the column of the flat rate:

```@example calibration
function on_curve(rates)
    rate = ZeroRate(ImpliedCurve(rates, maturities))
    return parameters(calibrate(res.model, und, rate, method, surface, vols).model)
end
∂p_∂r = ForwardDiff.jacobian(on_curve, fill(r, length(maturities)))
[∂p_∂r sum(∂p_∂r; dims = 2)]
```

The strikes and the maturities have no derivatives: dual numbers there are an error. Of the result only `res.model` has derivatives: the diagnostics are plain numbers, and
a function of them has a derivative of zero.

### Which package to differentiate with

- **Many inputs, few outputs: a reverse mode.** The gradient of one number in all the quotes of a surface, with Zygote, Mooncake or Enzyme, runs one calibration, however many the quotes are. Zygote does not differentiate a Monte Carlo simulation: for an exotic priced by one, Mooncake or Enzyme.
- **Few inputs, or second derivatives: ForwardDiff.** It runs one calibration for each chunk of up to 12 inputs, so start it from `res.model`. It is the only one with second derivatives.

The first case is the same function under another backend, here through [DifferentiationInterface.jl](https://github.com/JuliaDiff/DifferentiationInterface.jl):

```julia
using Mooncake, Enzyme
import DifferentiationInterface as DI
# not `res.model` inside of the function: Enzyme asks for runtime activity
# where a function reads a field of a global variable
solution = res.model
κ_of(v) = calibrate(solution, und, rate, method, surface, v).model.κ
DI.gradient(κ_of, DI.AutoMooncake(; config = nothing), vols)
DI.gradient(κ_of, DI.AutoEnzyme(; mode = Enzyme.Reverse), vols)
```

[Methods, backends and arrays](backends.md#Automatic-differentiation) has the times, and what each backend needs.

## Calibrating again as the market moves

The next market is another call that starts from the last solution. To first order the derivatives give the new parameters without it; the second derivative along the move,
a derivative of a derivative, gives the next term:

```@example calibration
move = 0.002   # every quote 20 bp higher
tomorrow = calibrate(res.model, und, rate, method, surface, vols .+ move)

shifted(h) = calibrated(vols .+ h)
slope(h) = ForwardDiff.derivative(shifted, h)
curvature = ForwardDiff.derivative(slope, 0.0)
first_order = muladd.(move, slope(0.0), parameters(res.model))
second_order = muladd.(move^2 / 2, curvature, first_order)
[first_order second_order parameters(tomorrow.model)]   # the last column: calibrated again
```

```@example calibration
# iterations of the optimizer
(today = res.diagnostics.iterations, tomorrow = tomorrow.diagnostics.iterations)
```

!!! note "A smooth loss at the optimum"
    The theorem holds where ``g = 0`` and ``L`` is twice differentiable. [`calibrate`](@ref) reaches ``g = 0`` with the
    Levenberg–Marquardt refinement, and the choice of the quotes keeps ``L`` smooth. The
    pricing method must give derivatives that are those of its prices, as every method of FinancialFFT does: the
    truncation range of `CosMethod` depends on the parameters and is differentiated with them. The derivatives converge
    later than the prices, so the sensitivities need a tighter tolerance than the parameters: see
    [Choosing the size](backends.md#Choosing-the-size).
