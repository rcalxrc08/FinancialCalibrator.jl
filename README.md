# FinancialCalibrator.jl <img src="etc/logo.png" width="40">

[![](https://img.shields.io/badge/docs-dev-blue.svg)](https://rcalxrc08.github.io/FinancialCalibrator.jl/)
[![codecov](https://codecov.io/gh/rcalxrc08/FinancialCalibrator.jl/graph/badge.svg)](https://codecov.io/gh/rcalxrc08/FinancialCalibrator.jl)
[![CI](https://github.com/rcalxrc08/FinancialCalibrator.jl/actions/workflows/CI.yml/badge.svg)](https://github.com/rcalxrc08/FinancialCalibrator.jl/actions/workflows/CI.yml)
[![Aqua](https://raw.githubusercontent.com/JuliaTesting/Aqua.jl/master/badge.svg)](https://github.com/JuliaTesting/Aqua.jl)

Calibration of option pricing models (Lévy processes, Heston, shifted lognormal mixture, ...) to implied volatility
surfaces, with any pricing method of FinancialMonteCarlo's `pricer` interface, and differentiable: the calibrated
parameters are a function of the quotes whose derivatives come from the implicit function theorem.

## Installation

The package is in a registry of its own, added once:

```julia
] registry add https://github.com/rcalxrc08/LocalRegistry.git
] add FinancialCalibrator, FinancialMonteCarlo, FinancialFFT, FinancialClosedForms
```

## Calibration

```julia
using FinancialCalibrator, FinancialMonteCarlo, FinancialFFT, FinancialClosedForms
und, mkt = adapter(retriever(CalibrationID("Dax", "22Aug2016", "EUR"), IOFileInputStrategy()))
model = NormalInverseGaussianProcess(0.2, -0.03, 0.16)  # spot and dividends come from the underlying, not from the quotes

# the pricing method decides how each smile is priced (the sample market data are in data/json/)
calibrate(model, und, LewisMethod(400.0, 8001), mkt)         # any FinancialFFT method; sizes per model in the docs
calibrate(ShiftedProcess(LogNormalMixture(...), α), und, AnalyticMethod(), mkt)  # closed form, FinancialClosedForms.jl
```

Spot and dividends are those of the `Underlying` passed next to the model. `calibrate(model, und, method, mkt, opt_method, opt_options;
parametrization, autodiff, polish, polish_backend, min_vega, verbose)` accepts any Optim optimizer and `Optim.Options`,
and polishes the result with Levenberg–Marquardt. The loss is half the sum of the squared implied volatility errors of
the out of the money quotes whose vega is at least `min_vega * S0`.

The same calibration on the next market starts from the last solution:

```julia
calibration = init(CalibrationProblem(model, und, LewisMethod(400.0, 8001), mkt))
res = solve!(calibration)                                               # what calibrate returns
res2 = solve!(with_market(calibration, mkt2))                           # with_market(calibration, und2, mkt2) if the spot moved
```

## Market data from the CBOE

```julia
id = CalibrationID("SPX", today(), "USD")
und, mkt = adapter(retriever(id, CboeWebInputStrategy(rate = 0.04, dir = "market_data")))  # downloaded (and saved)
und, mkt = adapter(retriever(id, CboeInputStrategy(rate = 0.04, dir = "market_data")))     # the saved chain, offline
```

The forward and the dividends of every expiry are implied by put–call parity, and every expiry keeps the out of the
money implied volatilities of its own listed strikes (within a moneyness range): `MarketData` holds a smile per maturity.

## Sensitivities to the market

```julia
using ForwardDiff
calibration = init(CalibrationProblem(model, und, LewisMethod(400.0, 8001), mkt))
res = solve!(calibration)          # what calibrate returns: res.model is the calibrated model
s = sensitivities(calibration)     # of every calibrated parameter, by name
s.κ.vols[3]                        # to the quotes of the third maturity; also s.κ.spot, s.κ.dividends, s.κ.rates

mc = MonteCarloConfiguration(100_000, 50)
s = sensitivities(calibration) do model, und, rate      # of any price of the calibrated model
    pricer(model, und, rate, mc, AsianFixedStrikeOption(1.0, 100.0))
end
s.value, s.vols, s.spot, s.dividends, s.rates
```

`calibrated_parameters(calibration, market_inputs(und, mkt))` is the calibration as a function of the whole market, to compose with your own
code: ForwardDiff, Zygote, Mooncake and Enzyme differentiate it. See the documentation.

### GPU

With CUDA.jl loaded, strikes and volatilities can live on the device; the smiles are then priced there, with every
FinancialFFT method and `AnalyticMethod` (the execution mode of the method is moved to `CudaMode`):

```julia
using CUDA, Adapt
calibrate(model, und, CosMethod(1024), adapt(CuArray, mkt))
```

The execution mode is part of the method: `CosMethod(1024; mode = CudaMode())`
prices on the GPU with the market data on the host too.


## Similar packages

- [Open Source Risk Engine (ORE)](https://github.com/OpenSourceRisk/Engine): C++ with Python bindings, built on
  QuantLib; exotics through a payoff scripting language and American Monte Carlo, sensitivities by bump and revalue
  or adjoint AD, XVA, and an OpenCL/CUDA compute environment for the simulations.
- [Derivatives Algorithms Library (DAL)](https://github.com/wegamekinglc/Derivatives-Algorithms-Lib): C++17 with
  Python and Excel bindings; adjoint AD built in, a scripting language for exotic payoffs, curve and short-rate
  calibration with adjoint Jacobians.
- [finmath-lib](https://github.com/finmath/finmath-lib): Java; Monte Carlo models (LIBOR market model, Bermudans by
  American Monte Carlo) with stochastic adjoint AD, conditional expectations included, and CUDA and OpenCL
  extensions for the simulations.
- [QuantLibAAD](https://github.com/auto-differentiation/QuantLib-Risks-Cpp) (formerly QuantLib-Risks): QuantLib
  compiled with the XAD adjoint AD tool, for the sensitivities of QuantLib's pricing engines in C++ and Python.
- [stochastic-rs](https://github.com/rust-dd/stochastic-rs): Rust with Python bindings; stochastic processes, pricers
  with Greeks, volatility surface calibrators, simulations on CUDA and Metal.
- [Hedgehog.jl](https://github.com/aleCombi/Hedgehog.jl): Julia, on SciML; Black–Scholes and Heston, European and
  American options, Greeks with ForwardDiff, implied volatility calibration.

FinancialCalibrator.jl differentiates through the calibration itself (implicit function theorem): the sensitivity of
any contract priced with the calibrated model to every quote is one gradient, with ForwardDiff, Zygote, Mooncake or
Enzyme, with the smiles priced on the CPU or on CUDA arrays.
Of the packages above, only QuantLibAAD differentiates a least-squares smile calibration, as a sample program. On
Heston and DAX it takes 0.61 s for the calibration plus the sensitivities, against 0.25 s here with `CosMethod(1024)`.
The comparison and its caveats are in the documentation (Similar packages).
