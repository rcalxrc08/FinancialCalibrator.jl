# Choose a pricing method

Use `CosMethod(1e-6)`. It is fast and accurate for every model that has a characteristic function: Black–Scholes, Merton, Kou, NIG and Heston. The number is the largest error you accept in a price, in the unit of the spot.

Take another method in these cases:

- **Variance Gamma**: `CosMethod(1e-4)`. For this model its errors in volatility are as small, and it takes less time.
- **A lognormal mixture, shifted or not**: `AnalyticMethod()`, a closed form. It is in the package [FinancialClosedForms.jl](https://github.com/rcalxrc08/FinancialClosedForms.jl).
- **A model that can only be simulated**: `MonteCarloConfiguration`, with quotes near the money.

The method is an argument of [`calibrate`](@ref), so nothing else in your code changes:

```@example methods
using FinancialCalibrator, FinancialMonteCarlo, FinancialFFT, ForwardDiff

raw = retriever(CalibrationID("Dax", "22Aug2016", "EUR"), IOFileInputStrategy())
(; und, rate, surface, vols) = adapter(raw)
start = VarianceGammaProcess(0.2, -0.1, 0.2)
calibrate(start, und, rate, CosMethod(1e-4), surface, vols).model
```

The same call with a closed form, here for the Black–Scholes model:

```julia
using FinancialClosedForms
calibrate(BlackScholesProcess(0.2), und, rate, AnalyticMethod(), surface, vols).model
```

A mixture suits smiles that are close to symmetric. The steep smiles of an equity index push the shift to a very large negative number, and the search does not converge: use a Lévy model or Heston there.

## How long a calibration takes

![The time of a calibration for six models, with the recommended method and the default optimizer](assets/figures/methods-time-light.svg)![The time of a calibration for six models, with the recommended method and the default optimizer](assets/figures/methods-time-dark.svg)

```@example methods
Main.DocumentationFigures.measured_on()  # hide
```

## Why a tolerance and not a size

You can also fix the size of a method: `CosMethod(512)` uses 512 terms, and `LewisMethod(200, 4001)` uses 4001 points up to the frequency 200. The right size depends on the model, its parameters and the maturity. A size that is accurate at the starting point can be too small at the solution, and the calibration then stops at wrong parameters. A tolerance chooses the size for each maturity, and `calibrate` adapts it during the search.

The next figure compares them. Each mark is one setting. The best ones are at the bottom left: a small error in a short time. The figure leaves out the sizes that fail at the solution.

![For six models, the time of one loss against the largest error in volatility, for tolerances and fixed sizes](assets/figures/methods-accuracy-light.svg)![For six models, the time of one loss against the largest error in volatility, for tolerances and fixed sizes](assets/figures/methods-accuracy-dark.svg)

A looser tolerance does not make a calibration faster. The loss becomes noisy, and the optimizer needs more steps.

[The sizes of the methods](mathematics.md#The-sizes-of-the-methods) explains where the errors come from.

## If you compute sensitivities

Derivatives need more accuracy than parameters do. To check yours, compute them again with a tolerance ten times smaller. If they change, use the smaller one:

```@example methods
fitted = calibrate(NormalInverseGaussianProcess(0.2, -0.03, 0.16), und, rate, CosMethod(1e-6), surface, vols).model
function sensitivities(method)
    σ_of(v) = calibrate(fitted, und, rate, method, surface, v).model.σ
    return ForwardDiff.gradient(σ_of, vols)
end
reference = sensitivities(CosMethod(1e-7))
relative_change(method) = maximum(abs, sensitivities(method) .- reference) / maximum(abs, reference)
(tolerance = relative_change(CosMethod(1e-6)), small_size = relative_change(CosMethod(256)))
```

## Calibrate by simulation

Give a Monte Carlo configuration in place of the Fourier method. It uses the same random numbers at each step of the search, so the loss is smooth enough for the optimizer. Keep the strikes near the spot: far from it no path ends in the money, the price is zero, and a price of zero has no implied volatility.

```@example methods
near = [0.9 * und.S0 .<= K .<= 1.1 * und.S0 for K in surface.K]
near_surface = EuropeanOptionSurface(surface.T, [K[k] for (K, k) in zip(surface.K, near)], [c[k] for (c, k) in zip(surface.isCall, near)])
near_vols = vols[reduce(vcat, near)]
start = BlackScholesProcess(0.2)
simulated = calibrate(start, und, rate, MonteCarloConfiguration(10_000, 10), near_surface, near_vols).model
exact = calibrate(start, und, rate, CosMethod(1e-6), near_surface, near_vols).model
(simulated = simulated.σ, exact = exact.σ)
```

The estimators of [VibratoMonteCarlo.jl](https://github.com/rcalxrc08/VibratoMonteCarlo.jl) go in the same place.
