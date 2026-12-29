# Public API and the data flow

_The functions a user calls, and the rules on where data lives._ (Layer 3 reference: stable facts, loaded only when a stage CONTEXT.md lists it.)

## Architecture

The public API:

```julia
und, mkt = adapter(retriever(CalibrationID("Dax", "22Aug2016", "EUR"), IOFileInputStrategy()), Float64)  # last argument: float type
calibrate(model, und, pricing_method, mkt, opt_method = LBFGS(linesearch = MoreThuente()), opt_options = Optim.Options(g_tol = 1e-6); parametrization = Parametrization(), autodiff = AutoForwardDiff(), polish = true, polish_backend = AutoForwardDiff(), min_vega = 1e-3, verbose = false)  # NelderMead() by default if autodiff is AutoFiniteDiff()
calibration = init(CalibrationProblem(model, und, pricing_method, mkt; parametrization, min_vega), opt_method, opt_options; autodiff, polish, polish_backend, verbose)   # calibrate in two steps:
res = solve!(calibration)                                                                                              # calibrate(...) is solve!(init(...)). Numbers (D-035): res.model, res.OptimalParam, res.OptimalValue, res.ModelVolatility, ...
solve!(with_market(calibration, [und2,] mkt2))                                                                         # the next market, from the last solution
sensitivities(calibration)                                                                                                     # .κ.vols[i], .κ.spot, .κ.dividends, .κ.rates: every parameter by name, shaped as the market
sensitivities((model, und, rate) -> number, calibration; autodiff)                                                     # (value, vols, spot, dividends, rates) of anything priced with the calibrated model
x = market_inputs(und, mkt)                                                                                            # [flat quotes; spot; dividend and zero rate of each maturity]
calibrated_parameters(calibration, x; conditions_backend, implicit_backends = (x = ..., y = ...))                      # differentiable in x
split_market_inputs(mkt, x)                                                                                            # the blocks of x, or of the columns of a Jacobian, by name
Parametrization(to_params, from_params)   # the variables of the search: x -> model parameters, and its inverse
vol_errors(params, model, pricing_method, mkt, cache = loss_cache(...); vols = flatview(mkt.Volatility))             # residuals of the loss
```

- `model` is a FinancialMonteCarlo process built on the `Underlying` that `adapter` returns. **Spot and dividends live
  in the model's underlying, never in `MarketData` and never as function arguments.**
- `pricing_method` decides how each smile is priced, through `pricer(model, ZeroRate(r), method, smile)` (four arguments: since FinancialMonteCarlo 0.6 the execution mode is part of the method, `FinancialMonteCarlo.with_mode(method, mode)`): a
  FinancialFFT method (`CarrMadanMethod`, `CarrMadanLewisMethod`, `LewisMethod`, `CosMethod`) is numerical,
  `AnalyticMethod(; mode)` of FinancialClosedForms, loaded by the user since 0.8 (#112), is closed form (`BlackScholesProcess`, `LogNormalMixture` with tuple parameters, and `ShiftedProcess` of either: the displaced diffusion and the shifted lognormal mixture; it has a `mode` field like every method). There are no calibrator structs: add a model/method
  pair by adding a `pricer` method.
- `MarketData{T}` holds maturities, zero rates, strikes and volatilities only, a smile per maturity with its own strikes
  (#25, D-015): `Strikes` and `Volatility` are ArraysOfArrays `VectorOfVectors`, the layout of FinancialMonteCarlo's
  `OptionSurface` (`mkt.Strikes[i]` the view of maturity `i`, `flatview` every quote, maturity by maturity). The
  quotes are differentiated flat: `vols` of `vol_errors` is
  `flatview(mkt.Volatility)` (a surface is flattened), the first entries of `market_inputs`, a Jacobian has a column per
  quote, and
  `CalibratedData.ModelVolatility` has the layout of `mkt.Volatility`. `MarketData(T, dates, rates, strikes::Vector,
  vols::Matrix)` builds a grid (the same strikes for every maturity). `flatview` is re-exported. The flat vectors can be GPU
  arrays (`Adapt.adapt(CuArray, mkt)`, the offsets stay on the host); `src/02_pricing/pricer.jl` has the `calibration_method(method, strikes)` hook (the method as
  given), which the CUDA extension (`ext/FinancialCalibratorCUDAExt.jl`) overrides for a `CuArray` with
  `with_mode(method, CudaMode())`; `loss` and `calibrate` apply it. A `LewisMethod(ε)` is sized once per maturity in the
  plan of the loss (#47, D-011, D-020). A method already in `CudaMode` moves host strikes to the
  device itself (`FinancialMonteCarlo.to_mode` in the pricers).
- Option surfaces (#56, D-018): `MarketData` converts both ways with FinancialMonteCarlo's `EuropeanOptionSurface`
  (0.10.2): `FinancialMonteCarlo.EuropeanOptionSurface(mkt, und)` (the out of the money options of the loss),
  `ZeroRate(mkt)` (the zero rates of the maturities as one curve) and `MarketData(surface, und, zero_rate; vols | prices,
  refDate | maturityDates)`. `pricer(model, und, ZeroRate(mkt), method, surface)` prices every quote as the loss does, in the order of
  `flatview(mkt.Volatility)`. The loss itself prices maturity by maturity.
- Floating point type is generic (`Float32` works): `MarketData`, `CalibratedData` are parametric and the signatures take
  `Real` / `AbstractVector{<:Real}`. Do not reintroduce `::Float64` annotations or Float64 literals in the pricing path.
- The result holds nothing of the calibration, and the functions that differentiate take the calibration, not the result (D-035). It is written to a file
  and read back by `Serialization` (tested).
