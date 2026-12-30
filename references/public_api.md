# Public API and the data flow

_The functions a user calls, and the rules on where data lives._ (Layer 3 reference: stable facts, loaded only when a stage CONTEXT.md lists it.)

## Architecture

The public API (#129):

```julia
(; und, rate, surface, vols, dates) = adapter(retriever(CalibrationID("Dax", "22Aug2016", "EUR"), IOFileInputStrategy()), Float64; min_vega = 1e-3)
res = calibrate(model, und, rate, method, surface, vols, settings = CalibrationSettings())   # res.model, res.diagnostics.(loss, volatilities, converged, iterations)
CalibrationSettings(; optimizer, options, parametrization, autodiff, polish_backend, conditions_backend, implicit_backends)
surface, vols = reliable_quotes(und, rate, surface, vols; min_vega = 1e-3)                    # without the quotes that cannot be priced accurately; adapter does it
vols = implied_vols(und, rate, surface, prices)                                               # quotes given as prices
Parametrization(to_params, from_params), default_parametrization(model)                       # the variables of the search: x -> model parameters, and its inverse
```

- **One function**, `calibrate`, whose arguments are those of `pricer` and the quotes. It is differentiable in `vols`, `und` and `rate`; an exotic price through it is one function
  for every AD package. The next market is another call, from `res.model`. There is no type for the market, no state between calls, and no function for the derivatives (D-038).
- Spot and dividends live in `und`, the rate in `rate`, flat or a curve on any nodes; the strikes, the maturities and the call flags in `surface`, FinancialMonteCarlo's
  `EuropeanOptionSurface`. The quotes are flat in the order of `flatview(surface.K)` or a vector per maturity, and `res.diagnostics.volatilities` has their shape.
- `calibrate` uses every quote it gets, with the flag of the surface. `reliable_quotes` leaves out the quotes of low vega; a quote that is not positive, or `NaN`, is a `DomainError` in
  `calibrate`, and `reliable_quotes` leaves out a `NaN`.
- `method` prices the surface, in one call on a plan (D-037): a FinancialFFT method (`CarrMadanMethod`, `CarrMadanLewisMethod`, `LewisMethod`, `CosMethod`), a Monte Carlo
  configuration, or `AnalyticMethod(; mode)` of FinancialClosedForms, loaded by the user (#112). There are no calibrator structs: add a model/method pair by adding a `pricer` method.
- On the GPU: `adapt(CuArray, surface)` and `CuArray(vols)`; the offsets of the maturities stay on the host. `calibration_method(method, strikes)` (`src/02_pricing/pricer.jl`) puts the
  method in `CudaMode` there (the CUDA extension).
- Floating point type is generic (`Float32` works): the result has the type of the parameters of `model`. Do not reintroduce `::Float64` annotations or Float64 literals in the
  pricing path.
- The result is numbers and is written to a file and read back by `Serialization` (tested).
- The calls of 0.8.0, without the rate, throw an `ArgumentError` that names the new arguments.
