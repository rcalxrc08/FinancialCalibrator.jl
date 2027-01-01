# Choose a differentiation package

The choice depends on how many inputs you differentiate in, and on how the contract is priced.

- **Few inputs, such as the spot, or second derivatives**: ForwardDiff
- **The quotes of a whole surface, and a price by simulation**: Enzyme or Mooncake
- **The quotes of a whole surface, and a price by a formula, or the parameters themselves**: any of them. With ForwardDiff, put all the inputs [in one group](#ForwardDiff)

ForwardDiff works in all these cases. Start with it, and change when the gradient takes too long. The function that you differentiate stays the same.

## What the choice costs

These are the times for the gradient of an Asian option in every input of the DAX market: the quotes, the spot, the dividends and the rates. The price comes from a simulation of the Heston model.

![The time of one gradient with three packages, next to the time of one price](assets/figures/backends-time-light.svg)![The time of one gradient with three packages, next to the time of one price](assets/figures/backends-time-dark.svg)

```@example backends
Main.DocumentationFigures.stages_measured_on()  # hide
```

ForwardDiff carries one derivative for each input through the whole simulation, so its time grows with the number of inputs. A reverse mode runs the simulation once, forward and back, whatever their number.

The calibration runs again inside each gradient. Start it from the fitted model, where it takes few steps.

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
one_group = ForwardDiff.Chunk{length(vols)}()
config = ForwardDiff.GradientConfig(price, vols, one_group)
gradient = ForwardDiff.gradient(price, vols, config)
extrema(gradient)
```

By default ForwardDiff works on groups of up to 12 inputs, and calls the function once for each group. Here each call contains a calibration, so one group for all the inputs is faster. `ForwardDiff.gradient(price, vols)` gives the same numbers.

One group needs more memory in a long simulation: every simulated value carries all the derivatives. With 100 inputs, 10,000 paths of 50 steps take about 0.4 GB, and 50,000 paths of 100 steps about 4 GB. Use a reverse mode there.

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

If you write your own [`Parametrization`](@ref), let it return an `SVector` of StaticArrays.jl, `x -> SVector(exp(x[1]), x[2])`. With an array written as `[exp(x[1]), x[2]]` Enzyme can crash Julia ([EnzymeAD/Enzyme.jl#3698](https://github.com/EnzymeAD/Enzyme.jl/issues/3698)).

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
