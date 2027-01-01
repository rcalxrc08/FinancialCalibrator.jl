# FinancialCalibrator.jl <img src="etc/logo.png" width="40">

[![](https://img.shields.io/badge/docs-dev-blue.svg)](https://rcalxrc08.github.io/FinancialCalibrator.jl/)
[![codecov](https://codecov.io/gh/rcalxrc08/FinancialCalibrator.jl/graph/badge.svg)](https://codecov.io/gh/rcalxrc08/FinancialCalibrator.jl)
[![CI](https://github.com/rcalxrc08/FinancialCalibrator.jl/actions/workflows/CI.yml/badge.svg)](https://github.com/rcalxrc08/FinancialCalibrator.jl/actions/workflows/CI.yml)
[![Aqua](https://raw.githubusercontent.com/JuliaTesting/Aqua.jl/master/badge.svg)](https://github.com/JuliaTesting/Aqua.jl)

FinancialCalibrator.jl fits an option pricing model (Lévy processes, Heston, lognormal mixtures) to implied volatility quotes. The fitted model is a differentiable function of the quotes, the spot, the dividends and the rates. So one gradient gives the sensitivity of a contract that you price with it, an exotic included, to each quote.

**[Documentation](https://rcalxrc08.github.io/FinancialCalibrator.jl/)** · [Tutorial](https://rcalxrc08.github.io/FinancialCalibrator.jl/tutorial/) · [Move from 0.8 to 0.9](https://rcalxrc08.github.io/FinancialCalibrator.jl/migration/)

## Install

You need Julia 1.11 or later. The package is in a registry of its own, which you add once:

```julia-repl
pkg> registry add https://github.com/rcalxrc08/LocalRegistry.git
pkg> add FinancialCalibrator FinancialMonteCarlo FinancialFFT ForwardDiff
```

## Calibrate, price, differentiate

```julia
using FinancialCalibrator, FinancialMonteCarlo, FinancialFFT, ForwardDiff

# the quotes: DAX options, 22 August 2016, in the package
raw = retriever(CalibrationID("Dax", "22Aug2016", "EUR"), IOFileInputStrategy())
(; und, rate, surface, vols) = adapter(raw)

# fit a model, from a starting point
start = NormalInverseGaussianProcess(0.2, -0.03, 0.16)
method = CosMethod(1e-6)
fitted = calibrate(start, und, rate, method, surface, vols).model

# the price of an Asian option, as a function of the quotes
asian = AsianFixedStrikeOption(1.0, 10_500.0)
mc = MonteCarloConfiguration(20_000, 50)
function price(v)
    model = calibrate(fitted, und, rate, method, surface, v).model
    return pricer(model, und, rate, mc, asian)
end

# its sensitivity to each quote
ForwardDiff.gradient(price, vols)
```

The derivatives come from the solution of the calibration, by the implicit function theorem. The optimizer is not differentiated. The sensitivities of a simulated price [have limits](https://rcalxrc08.github.io/FinancialCalibrator.jl/exotics/#Check-the-simulation-first), for barriers and for the Merton, Kou and Heston models.

- **Other models and methods**: change the first argument, or the method (Fourier, closed form, Monte Carlo)
- **Other differentiation packages**: Zygote, Mooncake and Enzyme differentiate `calibrate` too. For many quotes and a simulated price, [Enzyme or Mooncake is faster](https://rcalxrc08.github.io/FinancialCalibrator.jl/backends/)
- **Your own quotes**: from volatilities, from prices, or [from the CBOE](https://rcalxrc08.github.io/FinancialCalibrator.jl/quotes/)
- **`Float32` and GPU**: the [same call](https://rcalxrc08.github.io/FinancialCalibrator.jl/gpu/), with other arrays

The documentation also lists [similar packages](https://rcalxrc08.github.io/FinancialCalibrator.jl/comparison/) and explains [the mathematics](https://rcalxrc08.github.io/FinancialCalibrator.jl/mathematics/). To cite the package, use "Cite this repository" on GitHub.
