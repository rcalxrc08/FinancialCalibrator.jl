```@raw html
<div class="fc-hero fc-hero-wide">
<div class="fc-hero-text">
```

# Option model calibration that you can differentiate

```@raw html
<p class="fc-lede">FinancialCalibrator.jl fits an option pricing model to implied volatility quotes. The fitted model is a differentiable function of those quotes. So one gradient gives the sensitivity of a contract, an exotic included, to each quote.</p>
<nav class="fc-cta" aria-label="Start here">
<a class="fc-btn fc-btn-primary" href="tutorial/">Read the tutorial</a>
<a class="fc-btn" href="https://github.com/rcalxrc08/FinancialCalibrator.jl">View the source on GitHub</a>
</nav>
</div>
<div class="fc-pair">
<div class="fc-pair-code">
```

```@example home
using FinancialCalibrator, FinancialMonteCarlo
using FinancialFFT, ForwardDiff

# the quotes: DAX options, 22 August 2016
id = CalibrationID("Dax", "22Aug2016", "EUR")
raw = retriever(id, IOFileInputStrategy())
(; und, rate, surface, vols) = adapter(raw)

# fit a model, from a starting point
model = NormalInverseGaussianProcess(0.2, -0.03, 0.16)
method = CosMethod(1e-6)
function fit(start, v)
    result = calibrate(start, und, rate, method, surface, v)
    return result.model
end
fitted = fit(model, vols)

# the price of an Asian call, as a function of the quotes
asian = AsianFixedStrikeOption(1.0, 10_500.0)
mc = MonteCarloConfiguration(20_000, 50)
price(v) = pricer(fit(fitted, v), und, rate, mc, asian)

# its sensitivity to each quote: the dots of the picture
sensitivities = ForwardDiff.gradient(price, vols)
(price = price(vols), quotes = length(sensitivities))
```

```@raw html
</div>
<figure class="fc-pair-figure">
<img src="assets/figures/hero-dark.svg" width="960" height="720" alt="The implied volatility surface of the fitted model, with a dot at each DAX quote. Most dots are amber; those at high strikes and short maturities are blue.">
<img src="assets/figures/hero-light.svg" width="960" height="720" alt="The implied volatility surface of the fitted model, with a dot at each DAX quote. Most dots are amber; those at high strikes and short maturities are blue.">
<figcaption>The surface is the fitted model. Each dot is a quote, and its size shows how much the price of the Asian call moves with that quote. The line from a dot to the surface is the error of the fit. <span class="fc-key"><i class="fc-dot is-up"></i>the price rises with the quote</span> <span class="fc-key"><i class="fc-dot is-down"></i>the price falls</span></figcaption>
</figure>
</div>
</div>
```

The code on this page runs each time the site is built, and the picture shows its result.

## Install

You need Julia 1.11 or later. The package is in a registry of its own, which you add once. Type `]` in the Julia prompt, then:

```julia-repl
pkg> registry add https://github.com/rcalxrc08/LocalRegistry.git
pkg> add FinancialCalibrator FinancialMonteCarlo FinancialFFT ForwardDiff
```

## What it does

### The derivatives match a new calibration

The usual way to find a sensitivity is to move one quote, calibrate again and price again, once for every quote. Here one gradient gives them all, and the optimizer is not differentiated. This is the largest sensitivity of a European call that is not among the quotes, next to the result of moving that quote by a basis point both ways:

```@example home
european = EuropeanOption(1.3, 11_000.0)
value(v) = pricer(fit(fitted, v), und, rate, method, european)
gradient = ForwardDiff.gradient(value, vols)

i = argmax(abs.(gradient))
moved(h) = value(vols .+ h .* (eachindex(vols) .== i))
h = 1e-4
(gradient = gradient[i], recalibrated = (moved(h) - moved(-h)) / 2h)
```

[The mathematics](mathematics.md#The-derivatives-of-the-calibration) explains why this works.

### The model and the pricing method are arguments

`calibrate` takes the arguments of `pricer` and the quotes. To try another model, change the first argument. This is the root mean square error in volatility, in basis points, of four models on the same quotes:

```@example home
models = (
    Heston = HestonProcess(0.3, 0.2, 0.0, 1.0, -0.5, 0.04),
    Kou = KouProcess(0.2, 0.3, 0.4, 10.0, 8.0),
    Merton = MertonProcess(0.2, 0.3, -0.1, 0.2),
    NIG = model)
function error_bp(start)
    result = calibrate(start, und, rate, method, surface, vols)
    errors = result.diagnostics.volatilities .- vols
    return round(1e4 * sqrt(sum(abs2, errors) / length(errors)); digits = 1)
end
map(error_bp, models)
```

[Choose a pricing method](methods.md) lists the models and the methods: Fourier, closed form and Monte Carlo.

### The spot, the dividends and the rates work the same way

A delta must follow the calibration too: when the spot moves, the fitted parameters move. ForwardDiff also gives second derivatives, here the gamma of the same European call:

```@example home
dividends = und.d
function value_at(S0)
    moved = Underlying(S0, dividends)
    refitted = calibrate(fitted, moved, rate, method, surface, vols).model
    return pricer(refitted, moved, rate, method, european)
end
delta(S0) = ForwardDiff.derivative(value_at, S0)
(delta = delta(und.S0), gamma = ForwardDiff.derivative(delta, und.S0))
```

## Is it for you?

It is, if you have quotes of European options on one underlying and you want:

- the parameters of a Lévy model, Heston or a lognormal mixture that fits them
- the price of a contract that the quotes do not contain
- the hedge of that contract in the quoted options

It is not the package for interest rate curves, for models of several assets, or for local volatility. It does not define models either: they come from [FinancialMonteCarlo.jl](https://github.com/rcalxrc08/FinancialMonteCarlo.jl). [Similar packages](comparison.md) lists alternatives.

The sensitivities of a simulated price have limits: for barriers, and for exotics in the Merton, Kou and Heston models, they can be wrong. [Check the simulation first](exotics.md#Check-the-simulation-first) explains when to trust them.

## Where to go next

- New to the package: the [tutorial](tutorial.md) goes from the quotes to the risk of an exotic, one step at a time
- With your own quotes: [Prepare your quotes](quotes.md)
- With code for version 0.8: [Move from 0.8 to 0.9](migration.md)
