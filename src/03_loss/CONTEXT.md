# Stage 03: loss

The volatility errors of a model at the quotes, for its parameters, and the loss.

## Inputs

| Load | Why |
|:--|:--|
| `loss.jl` | `loss_cache` (the numbers of the market, the options, their quotes and the pricing `plan`), `with_market_numbers` (the cache on another spot, dividends and rates, #75), `widen_plan!`, `with_new_plan` (the cache with a plan of its own, D-028), `quote_errors` and `surface_errors` (positional, D-016), the readers of the cache (`loss_spot`, `loss_plan`, `loss_surface`, `loss_quotes`, `loss_vols`: constants for Zygote and Mooncake, D-032), `loss`, `half_squared_errors` (the broadcast form for every method, D-017), `numerical_failure`, `priceable` |
| `parametrization.jl` | `Parametrization`, `default_parametrization` per model |
| `constants.jl` | `CONSTANTS`: what no reverse mode differentiates, for the marks of ChainRules and the extensions of Enzyme and Mooncake, with what each leaves out (D-032). Included last, it names functions of every stage |
| `backends.jl` | `default_backend()`: ForwardDiff when loaded, FiniteDiff otherwise |
| `ext/FinancialCalibratorMooncakeExt.jl` | the Mooncake rule of `loss`, when changing `loss` or `loss_value` |
| `references/loss.md` | why the loss is ½‖e‖², the parametrizations, the GPU syncs |
| `references/autodiff.md` | which backends differentiate the errors and the loss, Enzyme and Zygote traps |
| `references/dependencies.md` | before changing `backends.jl` |

## Process

- `loss_cache` builds once what does not depend on the parameters, from the arguments of `calibrate` without dual numbers. It is inferred: the curves are arguments.
  Every option of the surface is in the loss, with the call flag of the surface: the quotes to leave out are left out before `calibrate` (stage 01, #129).
  `cache.surface` is priced on `cache.plan`, on the curves of the market, moved to the parameters once per loss (`with_model`): the exponent of a Lévy model is evaluated once (D-020). A method that sizes itself
  from a tolerance is sized there once, and `widen_plan!` (called by the solver, never differentiated) widens it where it no
  longer meets its tolerance (D-011, D-028).
- The quotes are flat, in the order of `flatview(surface.K)`; `cache.flat` holds the strike, the rate, the maturity, the dividend and the flag of each.
- `quote_errors(params, model, cache, vols)` is generic in the number type of the parameters and of `vols`; it throws on invalid parameters. Positional arguments: no keyword on
  the differentiated path (Zygote, D-016). Every backend takes the broadcast form of the loss (D-017, #61: the scalar loop
  of the closed form, #44, and its Zygote rule, #54, are gone); `loss` returns `Inf` only for a `DomainError`, every
  other exception propagates.
- The `try` of `loss` stays out of what Zygote and Mooncake differentiate: `loss_value` is the loss without it, and the
  rules of `loss` (the `rrule` in `loss.jl`, the Mooncake one in `ext/`) run the `try` around its reverse pass (#40).
  The `rrule` states its types (`LossPullback`, `value::R`): without them the gradient of Zygote is not inferred. Change the three together. A numerical failure is thrown only if it is one of the derivatives alone (`priceable`, #42), decided in the
  arithmetic that failed: dual numbers again with zero partials, not plain floats, which round differently (#98); a failure on
  plain floats, and of the forward pass of a reverse rule, is one of the values (`Inf`); on a `NaN` the plain values decide. In
  `loss` that check stays after the `try`, never in the `catch` (Enzyme runtime activity).
- One check of the prices per call (one GPU sync), `@inbounds` after the size check on the host. `check_prices(prices, S0, flat)` checks the sign on the host, where
  `blsimpv` throws the `DomainError` of a price at its upper bound or below its value for a volatility of zero; on the device its CUDA method checks these bounds too (D-031, D-043).
- One pricing call for every method, `solve(plan, surface)`: how the quotes are priced together belongs to the method, never a choice here (D-037).

- What the derivative does not need is a constant, in one list (`constants.jl`, D-032): the errors read the cache through functions of the list, never as `cache.field`, which Zygote would
  give a cotangent. A new constant goes into the list and next to its function as `@non_differentiable`; `test/constants.jl` compares the two.

## Outputs

Internal: `quote_errors(params, model, cache, vols)` and `loss(params, model, cache)`, inferred (JET clean), which stage 04 minimizes. Checked through `calibrate` by `test/core.jl`
("The loss of the search": the value and the gradient that the optimizer sees, from its state) and the AD tests.

## Verify (Kaimon)

Run in a session of this project after a change here (`ex(q = false, ...)`; setup: `using FinancialCalibrator, FinancialClosedForms, FinancialMonteCarlo, FinancialToolbox; const FC = FinancialCalibrator; (; und, rate, surface, vols, dates) = adapter(retriever(CalibrationID("Dax", "22Aug2016", "EUR"), IOFileInputStrategy()))`; `cache = FC.loss_cache(BlackScholesProcess(0.2), und, rate, AnalyticMethod(), FC.QuotedMarket(und, rate, surface, vols))`).

| Check | Expect |
|:--|:--|
| `@inferred FC.loss([0.2], BlackScholesProcess(0.2), cache)`, `@inferred FC.quote_errors([0.2], BlackScholesProcess(0.2), cache, vols)` | `Float64`, half the sum of the squares of the errors; `Vector{Float64}`, `0.2 .- vols` |
| `JET.@report_opt target_modules = (FC,)` on `FC.quote_errors`, `FC.loss`, `FC.loss_cache` | 0 reports each (without `target_modules`, `loss` reports ~40 runtime dispatches in Base's exception and `show` paths of its `catch`: not ours) |
