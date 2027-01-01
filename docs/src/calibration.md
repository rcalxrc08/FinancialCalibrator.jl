# Adjust the calibration

The defaults of `calibrate` suit most calibrations. This page shows how to check a result, how to hold a parameter fixed, how to change the optimizer, and how to find out which parameters your quotes determine.

The examples fit the Heston model to the DAX, and work the same way for the other models:

```@example calibration
using FinancialCalibrator, FinancialMonteCarlo, FinancialFFT, ForwardDiff, LinearAlgebra

raw = retriever(CalibrationID("Dax", "22Aug2016", "EUR"), IOFileInputStrategy())
(; und, rate, surface, vols) = adapter(raw)
method = CosMethod(1e-6)
start = HestonProcess(0.3, 0.2, 0.0, 1.0, -0.5, 0.04)
result = calibrate(start, und, rate, method, surface, vols)
```

## Check the result

Look at two things: whether the optimizer converged, and the largest error in volatility, here in basis points.

```@example calibration
errors = 1e4 .* (result.diagnostics.volatilities .- vols)
(converged = result.diagnostics.converged, largest_error = maximum(abs, errors))
```

A large error at a few quotes usually means that the model cannot follow the market there. Try a model with more parameters. If you suspect that the search stopped at a local minimum, start from other parameters and compare the `loss` in the diagnostics.

## Hold a parameter fixed

The search does not run over the parameters themselves but over variables without constraints. A [`Parametrization`](@ref) has two functions: from the variables to the parameters, and back. To fix a parameter, leave it out of the variables.

This one fixes the correlation of Heston, `ρ`, at -0.7. The parameters are in the order `σ, σ₀, λ, κ, ρ, θ`:

```@example calibration
fixed_ρ = Parametrization(
    x -> [exp(x[1]), exp(x[2]), zero(x[1]), exp(x[3]), oftype(x[1], -0.7), exp(x[4])],
    p -> [log(p.σ), log(p.σ₀), log(p.κ), log(p.θ)])
settings = CalibrationSettings(parametrization = fixed_ρ)
calibrate(start, und, rate, method, surface, vols, settings).model
```

`exp` keeps a parameter positive. [`default_parametrization`](@ref) lists the variables that each model uses by default.

## Change the optimizer or its limits

The search has two stages. An optimizer of Optim.jl finds the region of the solution, then a refinement goes to the exact minimum. The second stage always runs, so another optimizer changes the time and not the result, as long as it reaches the same region.

Keep the default, `LBFGS`, unless it stops early. `NelderMead` uses no gradients. It comes from Optim.jl, which you add to your project:

```@example calibration
using FinancialCalibrator: Optim # hide
settings = CalibrationSettings(
    optimizer = Optim.NelderMead(),
    options = Optim.Options(iterations = 500))
other = calibrate(start, und, rate, method, surface, vols, settings)
other.model.κ - result.model.κ
```

`calibrate` warns when the optimizer stops at a limit.

## [See what the quotes determine](@id See-what-the-quotes-determine)

A model can fit well with quite different parameters. The quotes then do not determine some combination of them, and its value can jump from one day to the next.

To see it, compute how the model volatilities move with the variables of the search. The singular values of this matrix tell how strongly the quotes react to each combination:

```@example calibration
variables = default_parametrization(start)
function model_volatilities(x)
    model = with_parameters(start, variables.to_params(x))
    return implied_vols(und, rate, surface, pricer(model, und, rate, method, surface))
end
x = variables.from_params(get_parameters(result.model))
F = svd(ForwardDiff.jacobian(model_volatilities, x))
F.S
```

The last value is the smallest. Its column of `F.V` is the combination that the quotes see least:

![Left, the five singular values. Right, the weights of the parameters in the weakest combination](assets/figures/calibration-weakest-light.svg)![Left, the five singular values. Right, the weights of the parameters in the weakest combination](assets/figures/calibration-weakest-dark.svg)

Here it is mostly the speed of mean reversion `κ`, together with the volatility of the variance `σ`. If a value like this one matters to you, add quotes at other maturities or hold one of the parameters fixed. [What the quotes determine](mathematics.md#identifiability-mathematics) has the mathematics.
