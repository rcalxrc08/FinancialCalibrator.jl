# FinancialCalibrator.jl <img src="etc/logo.png" width="40">

[![](https://img.shields.io/badge/docs-dev-blue.svg)](https://rcalxrc08.github.io/FinancialCalibrator.jl/)
[![codecov](https://codecov.io/gh/rcalxrc08/FinancialCalibrator.jl/graph/badge.svg)](https://codecov.io/gh/rcalxrc08/FinancialCalibrator.jl)
[![CI](https://github.com/rcalxrc08/FinancialCalibrator.jl/actions/workflows/CI.yml/badge.svg)](https://github.com/rcalxrc08/FinancialCalibrator.jl/actions/workflows/CI.yml)
[![Aqua](https://raw.githubusercontent.com/JuliaTesting/Aqua.jl/master/badge.svg)](https://github.com/JuliaTesting/Aqua.jl)

Calibration of option pricing models (Lévy processes, Heston, shifted lognormal mixture, ...) to implied volatility
surfaces, with any pricing method of FinancialMonteCarlo's `pricer` interface, and differentiable: ForwardDiff, Zygote,
Mooncake and Enzyme differentiate the calibration in the quotes, the spot, the dividends and the rates, by the implicit
function theorem.

## Installation

The package is in a registry of its own, added once:

```julia
] registry add https://github.com/rcalxrc08/LocalRegistry.git
] add FinancialCalibrator, FinancialMonteCarlo, FinancialFFT, FinancialClosedForms
```

## Calibration

```julia
using FinancialCalibrator, FinancialMonteCarlo, FinancialFFT, FinancialClosedForms

# the sample market data are in data/json/
(; und, rate, surface, vols) = adapter(retriever(CalibrationID("Dax", "22Aug2016", "EUR"), IOFileInputStrategy()))
model = NormalInverseGaussianProcess(0.2, -0.03, 0.16)      # the starting point
method = CosMethod(1e-6)
res = calibrate(model, und, rate, method, surface, vols)
res.model                                                   # the calibrated model, ready for pricer
res.diagnostics                                             # loss, volatilities, converged, iterations
```

The arguments are those of `pricer` and the quotes: the `Underlying` (spot and dividends), the `ZeroRate`, the pricing method, an
`EuropeanOptionSurface` and one implied volatility per option. The method can be any of FinancialFFT, `AnalyticMethod()` of
FinancialClosedForms or a Monte Carlo configuration:

```julia
mixture = ShiftedProcess(LogNormalMixture((0.2, 0.25), (0.5,)), -0.1)
calibrate(mixture, und, rate, AnalyticMethod(), surface, vols)
```

The loss is half the sum of the squared errors in implied volatility, over every quote given. `adapter` returns only the out of the
money quotes that can be priced accurately. For a market of your own `reliable_quotes(und, rate, surface, vols)` makes that selection, and
`implied_vols(und, rate, surface, prices)` turns prices into volatilities.

`CalibrationSettings(; optimizer, options, parametrization, autodiff, ...)`, the last argument, takes any Optim optimizer and
`Optim.Options`; a Levenberg–Marquardt refinement follows. The next market starts from the last solution:

```julia
calibrate(res.model, und, rate, method, surface, vols .+ 0.001)
```

## An exotic and its sensitivities

The price of an exotic is a function of the quotes, and one gradient goes through the simulation and the calibration:

```julia
using Enzyme
import DifferentiationInterface as DI
mc = MonteCarloConfiguration(20_000, 50)
payoff = AsianFixedStrikeOption(1.0, 10_500.0)
solution = res.model                                                  # the start of the calibrations below
price(v) = pricer(calibrate(solution, und, rate, method, surface, v).model, und, rate, mc, payoff)
DI.gradient(price, DI.AutoEnzyme(; mode = Enzyme.Reverse), vols)      # to every quote
```

Use a reverse mode, Enzyme, Mooncake or Zygote (which does not differentiate the simulation), for the many quotes of a surface. For few inputs, or for second
derivatives, use ForwardDiff. It calibrates once for each chunk of inputs, so start it from the solution, as here:

```julia
using ForwardDiff
function price_at(S0)
    moved = Underlying(S0, und.d)
    return pricer(calibrate(solution, moved, rate, method, surface, vols).model, moved, rate, mc, payoff)
end
ForwardDiff.derivative(price_at, und.S0)                              # the delta, the model calibrated again
```

Version 0.9 is a breaking release: the documentation has [a table from every old name to the new way](https://rcalxrc08.github.io/FinancialCalibrator.jl/migration/).

## Market data from the CBOE

```julia
using Dates
id = CalibrationID("SPX", today(), "USD")
(; und, rate, surface, vols) = adapter(retriever(id, CboeWebInputStrategy(rate = 0.04, dir = "market_data")))  # downloaded (and saved)
(; und, rate, surface, vols) = adapter(retriever(id, CboeInputStrategy(rate = 0.04, dir = "market_data")))     # the saved chain, offline
```

The forward and the dividends of every expiry are implied by put–call parity, and every expiry keeps the out of the
money implied volatilities of its own listed strikes (within a moneyness range).

### GPU

With CUDA.jl loaded, the strikes and the volatilities can live on the device; the surface is then priced there, with every
FinancialFFT method and `AnalyticMethod` (the execution mode of the method is moved to `CudaMode`):

```julia
using CUDA, Adapt
calibrate(model, und, rate, CosMethod(1024), adapt(CuArray, surface), CuArray(vols))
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
any contract priced with the calibrated model to every quote is one gradient, with ForwardDiff, Mooncake or
Enzyme, and with Zygote where the contract is not priced by simulation. The smiles are priced on the CPU or on CUDA arrays.
Of the packages above, only QuantLibAAD differentiates a least-squares smile calibration, as a sample program. On
Heston and DAX it takes 0.61 s for the calibration plus the sensitivities, against 0.25 s here with `CosMethod(1024)`.
The comparison and its caveats are in the documentation (Similar packages).
