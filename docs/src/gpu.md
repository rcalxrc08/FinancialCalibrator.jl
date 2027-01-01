# Use Float32 or a GPU

Stay with `Float64` on the CPU for the quotes of one underlying. Try `Float32` when you have a thousand quotes or more and four digits are enough. A GPU can help when you have thousands of strikes for each maturity and a fast card.

![The time of a calibration on the CPU and on a GPU, in Float64 and Float32, for a small and a large surface](assets/figures/gpu-time-light.svg)![The time of a calibration on the CPU and on a GPU, in Float64 and Float32, for a small and a large surface](assets/figures/gpu-time-dark.svg)

```@example gpu
Main.DocumentationFigures.backends_measured_on()  # hide
```

This is a small laptop GPU. A faster one moves the point where it wins.

## Float32

Everything is computed in the type of the arguments. Read the market and write the model in `Float32`:

```@example gpu
using FinancialCalibrator, FinancialMonteCarlo, FinancialFFT, ForwardDiff

raw = retriever(CalibrationID("Dax", "22Aug2016", "EUR"), IOFileInputStrategy())
(; und, rate, surface, vols) = adapter(raw, Float32)
start = NormalInverseGaussianProcess(0.2f0, -0.03f0, 0.16f0)
calibrate(start, und, rate, CosMethod(512), surface, vols).model
```

Compare with the result in `Float64`:

```@example gpu
(; und, rate, surface, vols) = adapter(raw)
start = NormalInverseGaussianProcess(0.2, -0.03, 0.16)
calibrate(start, und, rate, CosMethod(512), surface, vols).model
```

For some models and starting points a search in `Float32` stops at other parameters. Check the result once in `Float64`.

## GPU

Load CUDA.jl, and move the strikes and the quotes to the device. The prices, the implied volatilities and the derivatives are then computed there:

```julia
using CUDA, Adapt
gpu_surface, gpu_vols = adapt(CuArray, surface), CuArray(vols)
fitted = calibrate(start, und, rate, CosMethod(1024), gpu_surface, gpu_vols).model
```

It works with every method of FinancialFFT.jl and with `AnalyticMethod`. For the sensitivities to the quotes use a reverse mode:

```julia
using Zygote
σ_of(v) = calibrate(fitted, und, rate, CosMethod(1024), gpu_surface, v).model.σ
Zygote.gradient(σ_of, gpu_vols)[1]
```
