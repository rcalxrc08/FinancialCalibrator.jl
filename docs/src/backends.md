# Choose a differentiation package

The choice depends on how many inputs you differentiate in, and on how the contract is priced.

- **Few inputs, such as the spot, or second derivatives**: ForwardDiff
- **The quotes of a whole surface, and a price by simulation**: Enzyme or Mooncake
- **The quotes of a whole surface, and a price by a formula, or the parameters themselves**: Zygote, Mooncake or Enzyme

ForwardDiff works in all these cases and compiles in the shortest time. Start with it, and change when the gradient takes too long. The function that you differentiate stays the same.

## What the choice costs

These are the times for the gradient of an Asian option in every input of the DAX market: the quotes, the spot, the dividends and the rates. The price comes from a simulation of the Heston model.

![Left, the time of one gradient with three packages, next to the time of one price. Right, the time of the first call](assets/figures/backends-time-light.svg)![Left, the time of one gradient with three packages, next to the time of one price. Right, the time of the first call](assets/figures/backends-time-dark.svg)

```@example backends
Main.DocumentationFigures.stages_measured_on()  # hide
```

ForwardDiff repeats the simulation for groups of inputs, so its time grows with their number. A reverse mode runs it once, forward and back, whatever the number of inputs. It pays with a long first call, once for each Julia session.

ForwardDiff also repeats the calibration, once for each group of up to 12 inputs. Start each calibration from the fitted model, where it takes few steps. A reverse mode runs one calibration.

## Code for each package

The examples use this function, the price of an Asian option in the quotes:

```@example backends
using FinancialCalibrator, FinancialMonteCarlo, FinancialFFT

raw = retriever(CalibrationID("Dax", "22Aug2016", "EUR"), IOFileInputStrategy())
(; und, rate, surface, vols) = adapter(raw)
method = CosMethod(1e-6)
start = NormalInverseGaussianProcess(0.2, -0.03, 0.16)
fitted = calibrate(start, und, rate, method, surface, vols).model

asian = AsianFixedStrikeOption(1.0, 10_500.0)
mc = MonteCarloConfiguration(20_000, 50)
function price(v)
    model = calibrate(fitted, und, rate, method, surface, v).model
    return pricer(model, und, rate, mc, asian)
end
price(vols)
```

### ForwardDiff

```@example backends
using ForwardDiff
gradient = ForwardDiff.gradient(price, vols)
extrema(gradient)
```

### Mooncake

Call it through [DifferentiationInterface.jl](https://github.com/JuliaDiff/DifferentiationInterface.jl):

```julia
using Mooncake
import DifferentiationInterface as DI
DI.gradient(price, DI.AutoMooncake(; config = nothing), vols)
```

### Enzyme

```julia
using Enzyme
import DifferentiationInterface as DI
DI.gradient(price, DI.AutoEnzyme(; mode = Enzyme.Reverse), vols)
```

If Enzyme throws an `EnzymeRuntimeActivityError`, one of these is the cause:

- The function reads a field of a global variable, such as `result.model`. Give the field a name of its own first, as `fitted` here.
- The arguments of `calibrate` are inside a tuple or a struct. Pass them one by one.
- The contract is a sum of payoffs. Use `mode = Enzyme.set_runtime_activity(Enzyme.Reverse)`.

### Zygote

Zygote does not support code that changes arrays, so it cannot differentiate a simulation. It differentiates the calibration, and a price by a Fourier method or a closed form:

```julia
using Zygote
european = EuropeanOption(1.3, 11_000.0)
function european_price(v)
    model = calibrate(fitted, und, rate, method, surface, v).model
    return pricer(model, und, rate, method, european)
end
Zygote.gradient(european_price, vols)[1]
```

## What has a derivative

`calibrate` has derivatives in the quotes, the spot, the dividends and the rates. Only `result.model` carries them: the diagnostics are plain numbers. The strikes and the maturities have none, and `calibrate` throws an error for them.

## The derivatives inside `calibrate`

The optimizer needs derivatives too, in the parameters of the model. There are few of them, so ForwardDiff is a good choice there and you can keep the defaults, whichever package you use outside. Load ForwardDiff in your code: without it `calibrate` uses finite differences, and the sensitivities are less accurate. [`CalibrationSettings`](@ref) has the names of the settings.
