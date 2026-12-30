# Stage 03: loss

The volatility errors of the quotes that enter the loss, for the parameters of a model.

## Inputs

| Load | Why |
|:--|:--|
| `loss.jl` | `loss_cache` (with the pricing `plan`), `with_market_numbers` (the cache on another spot, dividends and rates, #75), `widen_plan!`, `with_new_plan` (the cache with a plan of its own, D-028), `vol_errors` (and `quote_errors`, positional, D-016), `maturity_errors`, the readers of the cache (`loss_spot`, `loss_plan`, `loss_surface`, `loss_quotes`: constants for Zygote and Mooncake, D-032), `loss`, `half_squared_errors` (the broadcast form for every method, D-017), `numerical_failure`, `priceable` |
| `parametrization.jl` | `Parametrization`, `default_parametrization` per model |
| `constants.jl` | `CONSTANTS`: what no reverse mode differentiates, for the marks of ChainRules and the extensions of Enzyme and Mooncake, with what each leaves out (D-032). Included last, it names functions of every stage |
| `backends.jl` | `default_backend()`: ForwardDiff when loaded, FiniteDiff otherwise |
| `ext/FinancialCalibratorMooncakeExt.jl` | the Mooncake rule of `loss`, when changing `loss` or `loss_value` |
| `references/loss.md` | the out of the money quotes with enough vega, why the loss is ½‖e‖², the GPU syncs |
| `references/autodiff.md` | which backends differentiate `vol_errors` and `loss`, Enzyme and Zygote traps |
| `references/dependencies.md` | before changing `backends.jl` |

## Process

- `loss_cache` builds once what does not depend on the parameters, and must not mutate arrays (Zygote traces it). It is inferred when it gets the curve of the rates (`zero_rate`): the one it builds from the rates of the `QuotedMarket` has its number
  of nodes in its type, known only at run time. With a cache the loss is always inferred.
  The call flags are those of the market's surface, never chosen here (#129).
  `cache.surface` is priced on `cache.plan`, on the curves of the market, moved to the parameters once per loss (`with_model`): the exponent of a Lévy model is evaluated once (D-020). A method that sizes itself
  from a tolerance is sized there once, and `widen_plan!` (called by the solver, never differentiated) widens it where it no
  longer meets its tolerance (D-011, D-028).
- The quotes are flat (`flatview(mkt.Volatility)`, maturity by maturity, #25): `cache.flat.positions` index them, from
  the offsets of the maturities (`quote_range`). `vols` may also be shaped as the surface (`VectorOfVectors`), flattened
  once by `quote_errors` after `check_surface_size`.
- `vol_errors` is generic in the number type of the parameters and of `vols` (a keyword); it throws on invalid
  parameters. The package's own calls go through `quote_errors` (the same, `vols` positional): no keyword on the
  differentiated path (Zygote, D-016). Every backend takes the broadcast form of the loss (D-017, #61: the scalar loop
  of the closed form, #44, and its Zygote rule, #54, are gone); `loss` returns `Inf` only for a `DomainError`, every
  other exception propagates.
- The `try` of `loss` stays out of what Zygote and Mooncake differentiate: `loss_value` is the loss without it, and the
  rules of `loss` (the `rrule` in `loss.jl`, the Mooncake one in `ext/`) run the `try` around its reverse pass (#40).
  Change the three together. A numerical failure is thrown only if it is one of the derivatives alone (`priceable`, #42), decided in the
  arithmetic that failed: dual numbers again with zero partials, not plain floats, which round differently (#98); a failure on
  plain floats, and of the forward pass of a reverse rule, is one of the values (`Inf`); on a `NaN` the plain values decide. In
  `loss` that check stays after the `try`, never in the `catch` (Enzyme runtime activity).
- One check of the prices per call (one GPU sync), `@inbounds` after the size check on the host. `check_prices(prices, S0, flat)` checks the sign on the host, where
  `blsimpv` throws the `DomainError` of a price at its upper bound; on the device its CUDA method checks that bound too (D-031).
- One pricing call for every method, `solve(plan, surface)`: how the quotes are priced together belongs to the method, never a choice here (D-037).

- What the derivative does not need is a constant, in one list (`constants.jl`, D-032): the errors read the cache through functions of the list, never as `cache.field`, which Zygote would
  give a cotangent. A new constant goes into the list and next to its function as `@non_differentiable`; `test/constants.jl` compares the two.

## Outputs

`vol_errors(params, model, und, method, mkt[, cache]; vols)` (or `vol_errors(params, model, method, mkt, cache; vols)` with a cache) and `loss(params, ...)`, inferred (`@inferred` in the tests, JET
clean). Checked by `test/runtests.jl` (`vol_errors`, the quotes left out, Float32, inference) and the AD tests.

## Verify (Kaimon)

Run in a session of this project after a change here (`ex(q = false, ...)`; setup: `using FinancialCalibrator, FinancialMonteCarlo, FinancialToolbox, Test, Dates; const FC = FinancialCalibrator`). Observed 2026-11-21, Julia 1.13.4, FinancialMonteCarlo 0.9.0.

| Check | Expect |
|:--|:--|
| `cache = FC.loss_cache(BlackScholesProcess(0.2), und, AnalyticMethod(), mkt)` on DAX; `sum(length, cache.quoted)` | 99 of 108 quotes (9 left out for low vega) |
| `@inferred FC.loss([0.2], model, AnalyticMethod(), mkt, cache)`, `@inferred vol_errors([0.2], model, AnalyticMethod(), mkt, cache)` | `Float64`, `Vector{Float64}` |
| `JET.@report_opt target_modules = (FC,)` on `vol_errors`, `FC.loss(..., cache)`, `FC.loss_cache` | 0 reports each (without `target_modules`, `loss` reports ~40 runtime dispatches in Base's exception and `show` paths of its `catch`: not ours) |
