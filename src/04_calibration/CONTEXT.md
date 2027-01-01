# Stage 04: calibration

The optimizer, then the Levenberg–Marquardt polish that makes the end point stationary.

## Inputs

| Load | Why |
|:--|:--|
| `settings.jl` | the public `calibrate(model, und, rate, method, surface, vols, settings)`, `CalibrationSettings`, `CalibrationResult`; `Calibration`, internal: the solution with its loss cache; `calibrate_values`, the calibration on plain numbers, a constant for every AD package (#129, D-038) |
| `calibrate.jl` | `optimal_variables_and_errors` (the first stage and the polish), `first_stage`, `first_stage_options`, `warn_if_stopped_by_limit`, `search_objective`, `errors_and_change` (D-028), `levenberg_marquardt_and_errors`, `polish_step`, `residual_curvature` (D-024), `step_accepted`, `normal_equations_or_nothing` (#33) |
| `references/optimization.md` | the defaults, the acceptance rules of the polish, the time split |
| `references/loss.md` | what the polish minimizes |

## Process

- Defaults are constants (`DEFAULT_OPTIMIZER`, `DEFAULT_OPTIONS`): nothing built with keywords in default arguments
  (Mooncake traces them); the default settings are a constant (`default_settings`). `DEFAULT_OPTIMIZER` is a `DefaultOptimizer()`, which `first_stage(opt_method, autodiff, T)`
  resolves in `optimal_variables_and_errors`: `LBFGS(linesearch = MoreThuente())` (`gradient_first_stage(T)`), or
  `NelderMead()` when `autodiff` is `AutoFiniteDiff()` (D-012). `first_stage_options` turns `DEFAULT_OPTIONS` into those of the type
  `T` of the variables: the optimizer stops at the rounding of the loss too, which matters in `Float32` (D-030).
- The polish prepares its Jacobian once (`polish_backend` through DifferentiationInterface), so the solver is inferred:
  the Enzyme rules of stage 05 need it. A ForwardDiff backend without a chunk size gets the chunk from
  `FinancialMonteCarlo.parameter_count` (`fixed_chunk_backend`, #36), so the loop is inferred too.
- Methods sized from a tolerance (#47, D-011): the objective of the optimizer (`search_objective`) widens the sizes of the plan where the
  loss is `Inf` (`widen_plan!`; a trial point that needs more nodes than the method allows stays `Inf`) and evaluates it again. Without derivatives
  (`Optim.ZerothOrderOptimizer`) the point is priced with a plan of its own, and the plan of the search grows only where it beats the best point so far (D-028).
  The sizes are checked at the optimum before the polish (which would be
  lost) and after it. If they were widened and the loss there changed by more than `g_abstol`, the first stage and the polish run again from there, else only the
  polish (`errors_and_change`, D-028; at most `MAX_RESIZES` runs of the first stage more, #55, and `MAX_POLISHES` polishes, until a polish stays where the sizes were checked; the
  iterations of the result count every run).
- A calibration may start next to its solution (from `res.model`, on the quotes of the next day): the polish must
  converge from there too, on its own (the steps at the rounding floor, D-023). From the solution itself it runs once, also where the sizes grow after it (`NO_SECOND_POLISH`, D-040).

## Outputs

`calibrate` returns a `CalibrationResult`: `model`, which carries the derivatives, and `diagnostics` (`loss`, `volatilities` in the shape of the quotes and on the host, `converged`,
`iterations`), plain numbers. It warns when the optimizer stopped at its iteration or time limit (`warn_if_stopped_by_limit`, #46). Checked by `test/core.jl` (stationarity on DAX, the
limits, the sizes) and `test/models_methods.jl` (synthetic surfaces recovered).

## Verify (Kaimon)

Run in a session of this project after a change here (`ex(q = false, ...)`; setup: `using FinancialCalibrator, FinancialClosedForms, FinancialMonteCarlo, FinancialToolbox; const FC = FinancialCalibrator; (; und, rate, surface, vols, dates) = adapter(retriever(CalibrationID("Dax", "22Aug2016", "EUR"), IOFileInputStrategy()))`).
Observed 2026-12-30, Julia 1.13.4, FinancialMonteCarlo 0.13.2.

| Check | Expect |
|:--|:--|
| `calibrate(BlackScholesProcess(0.2), und, rate, AnalyticMethod(), surface, vols)` | `σ ≈ 0.2010`, the mean of `vols`; loss 0.0492, converged |
| the same with `fill(0.25, length(vols))` for the quotes | `σ ≈ 0.25` (rel. 1e-15), loss ~1e-31 |
| `@inferred calibrate(...)`; `calibrate(BlackScholesProcess(0.2), und, AnalyticMethod(), vols)` | a `CalibrationResult`; the `ArgumentError` that names the new arguments |
