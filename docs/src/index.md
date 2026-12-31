```@raw html
<div class="fc-hero">
<div class="fc-hero-text">
<p class="fc-eyebrow"><img src="assets/logo.png" alt="" width="28" height="28"> FinancialCalibrator.jl</p>
```

# Differentiable Calibration of Option Pricing Models

```@raw html
<p class="fc-lede">Calibrate volatility surfaces, compute sensitivities, and obtain quote-to-risk derivatives through
automatic differentiation in Julia.</p>
<nav class="fc-cta">
<a class="fc-btn fc-btn-primary" href="#Quick-start">Get Started <span aria-hidden="true">→</span></a>
<a class="fc-btn" href="https://github.com/rcalxrc08/FinancialCalibrator.jl"><svg viewBox="0 0 16 16" aria-hidden="true"><path d="M8 0C3.58 0 0 3.58 0 8c0 3.54 2.29 6.53 5.47 7.59.4.07.55-.17.55-.38 0-.19-.01-.82-.01-1.49-2.01.37-2.53-.49-2.69-.94-.09-.23-.48-.94-.82-1.13-.28-.15-.68-.52-.01-.53.63-.01 1.08.58 1.23.82.72 1.21 1.87.87 2.33.66.07-.52.28-.87.51-1.07-1.78-.2-3.64-.89-3.64-3.95 0-.87.31-1.59.82-2.15-.08-.2-.36-1.02.08-2.12 0 0 .67-.21 2.2.82.64-.18 1.32-.27 2-.27.68 0 1.36.09 2 .27 1.53-1.04 2.2-.82 2.2-.82.44 1.1.16 1.92.08 2.12.51.56.82 1.27.82 2.15 0 3.07-1.87 3.75-3.65 3.95.29.25.54.73.54 1.48 0 1.07-.01 1.93-.01 2.2 0 .21.15.46.55.38A8.013 8.013 0 0016 8c0-4.42-3.58-8-8-8z"/></svg> View on GitHub</a>
</nav>
<pre class="fc-hero-code"><code><span class="k">res</span> = calibrate(model, und, rate,
    method, surface, vols)  <span class="c"># p*</span>
<span class="k">price(v)</span> = pricer(calibrate(res.model,
    und, rate, method, surface, v).model,
    und, rate, mc, exotic)
ForwardDiff.gradient(price, vols)  <span class="c"># ∂V/∂v</span></code></pre>
</div>
<figure class="fc-hero-figure">
<img src="assets/figures/hero-surface-dark.svg" alt="Implied volatility surface of a Heston model calibrated to the DAX, with the market quotes as dots">
<img src="assets/figures/hero-surface-light.svg" alt="Implied volatility surface of a Heston model calibrated to the DAX, with the market quotes as dots">
<figcaption><span class="fc-legend"><i class="fc-dot"></i>DAX quote <i class="fc-dot fc-dot-hollow"></i>left out of the loss (low vega) <i class="fc-ramp"></i>calibrated Heston surface, coloured by implied volatility</span>
Heston calibrated to the DAX surface of 22 August 2016, rendered from the package's output when this site was built.</figcaption>
</figure>
</div>
```

```@example home
Main.DocumentationFigures.hero_stats()  # hide
```

## Quick start

```@raw html
<p class="fc-section-lede">From the installation to the sensitivities of an exotic, on a real surface. Every output is computed when this site is built.</p>
<div class="fc-step"><span class="fc-step-n">1</span><div><h3>Install the package</h3><p>FinancialCalibrator.jl and FinancialFFT.jl are in a registry of their own, added once.</p></div></div>
```

```julia
] registry add https://github.com/rcalxrc08/LocalRegistry.git
] add FinancialCalibrator, FinancialMonteCarlo, FinancialFFT, ForwardDiff
```

```@raw html
<div class="fc-step"><span class="fc-step-n">2</span><div><h3>Load market data</h3><p>The bundled DAX surface: the
underlying, the zero rate, the options and their implied volatilities.</p></div></div>
```

```@example quickstart
using FinancialCalibrator, FinancialMonteCarlo, FinancialFFT, ForwardDiff

raw = retriever(CalibrationID("Dax", "22Aug2016", "EUR"), IOFileInputStrategy())
(; und, rate, surface, vols) = adapter(raw)
(quotes = length(vols), maturities = surface.T)
```

```@raw html
<div class="fc-step"><span class="fc-step-n">3</span><div><h3>Choose a model and a pricing method</h3><p>A model at its
starting point, and how to price the quotes.</p></div></div>
```

```@example quickstart
model = NormalInverseGaussianProcess(0.2, -0.03, 0.16)   # σ, θ, κ: the starting point
method = CosMethod(1e-6)                                  # prices accurate to 1e-6
nothing # hide
```

```@raw html
<div class="fc-step"><span class="fc-step-n">4</span><div><h3>Calibrate</h3><p>LBFGS by default, then
a Levenberg–Marquardt refinement to a stationary point.</p></div></div>
```

```@example quickstart
res = calibrate(model, und, rate, method, surface, vols)
res.model
```

```@example quickstart
e = 1e4 .* (res.diagnostics.volatilities .- vols)   # the errors in bp, quote by quote
(rms = sqrt(sum(abs2, e) / length(e)), largest = maximum(abs, e))
```

```@raw html
<div class="fc-step"><span class="fc-step-n">5</span><div><h3>Price an exotic</h3><p>The calibrated model goes to
<code>pricer</code>: here an Asian call by Monte Carlo.</p></div></div>
```

```@example quickstart
exotic = AsianFixedStrikeOption(1.0, 10_500.0)   # one year, strike 10500
mc = MonteCarloConfiguration(20_000, 50)
pricer(res.model, und, rate, mc, exotic)
```

```@raw html
<div class="fc-step"><span class="fc-step-n">6</span><div><h3>Differentiate the whole of it</h3><p>The price as a function of the
quotes, through the simulation and the calibration: one sensitivity for each quote.</p></div></div>
```

```@example quickstart
function price(v)
    calibrated = calibrate(res.model, und, rate, method, surface, v).model
    return pricer(calibrated, und, rate, mc, exotic)
end
∂V_∂v = ForwardDiff.gradient(price, vols)
```

With this many quotes a reverse mode, Enzyme or Mooncake, is faster ([which one, and when](calibration.md#Which-package-to-differentiate-with)). The spot, the dividends and the rates go the
same way: the delta of the exotic, with the model calibrated again at each spot, is

```@example quickstart
function price_at(S0)
    moved = Underlying(S0, und.d)
    calibrated = calibrate(res.model, moved, rate, method, surface, vols).model
    return pricer(calibrated, moved, rate, mc, exotic)
end
ForwardDiff.derivative(price_at, und.S0)
```

Code written for version 0.8: [From 0.8 to 0.9](migration.md) has every old name.

## The mathematics in short

The market quotes the implied volatilities ``v_1, \dots, v_n`` of options with strikes ``K_i`` and maturities ``T_i``, and a model with parameters ``p`` gives ``\sigma_i(p)``. Calibrating is the
nonlinear least squares problem

```math
p^*(v) = \arg\min_p L(p, v), \qquad L(p, v) = \frac12 \sum_{i=1}^n \left(\sigma_i(p) - v_i\right)^2 .
```

A gradient optimizer finds the basin of the minimum. The Levenberg–Marquardt method then solves, with ``J = \partial \sigma / \partial p`` and ``e = \sigma(p) - v``,

```math
\left(J^\top J + \mu \operatorname{diag}(J^\top J)\right) \delta = -J^\top e,
```

until the gradient ``J^\top e`` is zero to rounding. That is the condition the derivatives need: where ``\partial_p L(p^*, v) = 0`` and the Hessian is invertible, the implicit function theorem gives

```math
\frac{\partial p^*}{\partial v} = H^{-1} J^\top, \qquad H = J^\top J + \sum_{i=1}^n e_i\, \partial^2_p \sigma_i ,
```

without differentiating the optimizer. The same holds in the spot, the dividends and the rates. For a contract of value ``V(p)`` priced with the calibrated model, the chain rule gives its
sensitivity to every quote, ``\nabla_p V^\top H^{-1} J^\top``: one linear system and one product, whatever the number of quotes.

[Calibration](calibration.md) derives each step on Heston and checks it against recalibrating, and shows from the singular values of ``J`` which parameters the quotes determine.
[Sensitivities of exotics](exotics.md) applies the last formula to a position priced by Monte Carlo.

## Results on a real surface

```@raw html
<p class="fc-section-lede">Computed by the package when this site is built, from the DAX surface that ships with it:
9 maturities from two months to four years, 12 strikes from 0.8 to 1.75 times the spot.</p>
<div class="fc-tabs">
<input type="radio" name="fc-results" id="fc-results-1" checked><label for="fc-results-1">Smiles</label>
<input type="radio" name="fc-results" id="fc-results-2"><label for="fc-results-2">Errors</label>
<input type="radio" name="fc-results" id="fc-results-3"><label for="fc-results-3">Parameter sensitivities</label>
<input type="radio" name="fc-results" id="fc-results-4"><label for="fc-results-4">Loss landscape</label>
<div class="fc-tab-panels">
<figure class="fc-tab-panel"><img src="assets/figures/home-smiles-dark.svg" alt="Model smiles and quotes for the nine maturities"><img src="assets/figures/home-smiles-light.svg" alt="Model smiles and quotes for the nine maturities"><figcaption><b>The smile at every maturity.</b> Closest around the money; the far wings are where one Heston model gives way.</figcaption></figure>
<figure class="fc-tab-panel"><img src="assets/figures/home-errors-dark.svg" alt="Heatmap of model minus market volatility in basis points"><img src="assets/figures/home-errors-light.svg" alt="Heatmap of model minus market volatility in basis points"><figcaption><b>Where the error is.</b> Model minus quoted volatility, in bp; the 9 quotes with too little vega are blank.</figcaption></figure>
<figure class="fc-tab-panel"><img src="assets/figures/home-sensitivities-dark.svg" alt="Heatmaps of the sensitivity of each Heston parameter to each quote"><img src="assets/figures/home-sensitivities-light.svg" alt="Heatmaps of the sensitivity of each Heston parameter to each quote"><figcaption><b>Which quotes move which parameter.</b> ∂p*/∂v from one ForwardDiff call: ρ follows the right wing, σ₀ the short end; κ is the weakest direction.</figcaption></figure>
<figure class="fc-tab-panel"><img src="assets/figures/home-landscape-dark.svg" alt="Contour lines of the loss over kappa and sigma"><img src="assets/figures/home-landscape-light.svg" alt="Contour lines of the loss over kappa and sigma"><figcaption><b>The landscape the optimizer sees.</b> The long valley in (κ, σ) is why κ is hard to pin down, and why the polish to a stationary point matters.</figcaption></figure>
</div>
</div>
```

## What it does

- **Any model of FinancialMonteCarlo.jl**: Black–Scholes, Merton, Kou, Variance Gamma, NIG, Heston and lognormal mixtures. A [`Parametrization`](@ref) keeps every step inside the domain of the model, and fixes
  the parameters you want fixed.
- **Any pricing method**: Fourier, closed form, Monte Carlo or Vibrato, one argument of [`calibrate`](@ref).
- **Differentiable**: ForwardDiff, Zygote, Mooncake and Enzyme differentiate [`calibrate`](@ref) in the quotes, the spot, the dividends and the rates, by the implicit function theorem. ForwardDiff gives second derivatives too.
- **The quotes that can be priced**: [`adapter`](@ref) keeps the out of the money options with enough vega, and [`reliable_quotes`](@ref) selects them in any market.
- **On the GPU too**: strikes and quotes as `CuArray`s, prices, implied volatilities and derivatives included, in `Float64` or `Float32`.

## How it fits together

```@raw html
<p class="fc-section-lede">Quotes flow left to right into risk; derivatives flow back along the same path. Each box is one function
call, and each arrow is differentiable.</p>
<div class="fc-arch">
<ol class="fc-flow">
<li><span class="fc-node-k">01</span><b>Market quotes</b><span>CBOE delayed quotes, JSON snapshots<br><code>retriever</code></span></li>
<li><span class="fc-node-k">02</span><b>Volatility surface</b><span>OTM vols, rates, implied dividends<br><code>adapter</code>, <code>reliable_<wbr>quotes</code></span></li>
<li class="fc-core"><span class="fc-node-k">03</span><b>Financial<wbr>Calibrator.jl</b><span>Optim + Levenberg–Marquardt; implicit function theorem<br><code>calibrate</code></span></li>
<li><span class="fc-node-k">04</span><b>Calibrated parameters</b><span>p*(v), with ∂p*/∂v<br><code>res.model</code></span></li>
<li><span class="fc-node-k">05</span><b>Pricing engines</b><span>FinancialFFT, closed form, Monte Carlo<br><code>pricer</code></span></li>
<li class="fc-out"><span class="fc-node-k">06</span><b>Risk sensitivities</b><span>∂V/∂vᵢ for every quote<br>one gradient</span></li>
</ol>
<div class="fc-backflow"><span>∂V/∂v</span> = <span>∇ₚV(p*)ᵀ</span> · <span>∂p*/∂v</span> <em>← chain rule through the pricer, then the implicit function theorem through the calibration</em></div>
</div>
```

## Benchmarks

```@raw html
<p class="fc-section-lede">Measured on a laptop CPU and GPU with version 0.8.0, medians after compilation: which choice to make, not a
headline number. Scaling, AD backends and pricing engines in detail: <a href="backends/">Methods, backends and
arrays</a>.</p>
```

```@example home
Main.DocumentationFigures.benchmark_cards()  # hide
```

```@raw html
<div class="fc-figure"><div class="fc-figure-head"><h3>Optimizers</h3><p>Every optimizer ends at the same optimum: the
Levenberg–Marquardt polish takes over from wherever it stops. <b>Insight:</b> the default first stage is
<code>LBFGS</code> (MoreThuente line search) whenever a gradient backend is loaded: 2.6 to 4.7× faster than Nelder–Mead on
Merton, Variance Gamma and Heston (14× on NIG), and it does not miss Kou's optimum from far starts.</p></div>
<img src="assets/figures/bench-optimizers-dark.svg" alt="Calibration time per model and optimizer"><img src="assets/figures/bench-optimizers-light.svg" alt="Calibration time per model and optimizer"></div>
```

## The ecosystem

[FinancialMonteCarlo.jl](https://github.com/rcalxrc08/FinancialMonteCarlo.jl) defines the models, the payoffs and the
`pricer` interface, [FinancialFFT.jl](https://github.com/rcalxrc08/FinancialFFT.jl) the Fourier pricing methods, and
[FinancialToolbox.jl](https://github.com/rcalxrc08/FinancialToolbox.jl) the implied volatility `blsimpv`.
FinancialCalibrator.jl adds the loss, the optimization and the derivatives of the calibration. Market data comes from
the bundled DAX surface or from the free delayed quotes of the CBOE, see [Market data](api.md#Market-data). More
projects at [rcalxrc08.github.io](https://rcalxrc08.github.io/). How it compares with other libraries, and which of them differentiate the calibration, is in
[Similar packages](comparison.md).

```@raw html
<div class="fc-next">
<a href="calibration/"><b>Calibration, step by step</b><span>The loss, the polish, identifiability and the implicit derivatives, on Heston.</span></a>
<a href="backends/"><b>Methods, backends and arrays</b><span>Pricing engines, AD backends inside and out, GPU and Float32.</span></a>
<a href="exotics/"><b>Sensitivities of exotics</b><span>Monte Carlo positions and their vega to every quote.</span></a>
<a href="migration/"><b>From 0.8 to 0.9</b><span>Every old name and what replaces it.</span></a>
<a href="api/"><b>API reference</b><span>Every exported function and type.</span></a>
</div>
```
