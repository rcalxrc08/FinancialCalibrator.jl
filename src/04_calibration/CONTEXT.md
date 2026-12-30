# Stage 04: calibration

The optimizer, then the Levenberg–Marquardt polish that makes the end point stationary.

## Inputs

| Load | Why |
|:--|:--|
| `calibrate.jl` | `CalibrationProblem`, `init`, `with_market`, `solve!` on a `CalibrationCache` (whose `market` is a `QuotedMarket`; it keeps the last solution for the next `solve!` and for stage 05, `keep_solution!`, D-035), `calibrate` (`solve!(init(...))`, D-021), `warn_if_stopped_by_limit`, `optimal_variables_and_errors`, `search_objective`, `errors_and_change` (D-028), `levenberg_marquardt`, `polish_step`, `residual_curvature` (D-024), `step_accepted`, `normal_equations_or_nothing` (#33) |
| `settings.jl` | the public `calibrate(model, und, rate, method, surface, vols, settings)`, `CalibrationSettings`, `CalibrationResult`; `calibrate_values`, the calibration on plain numbers, a constant for every AD package (#129, D-038) |
| `calibrated_data.jl` | `CalibratedData`, the result: numbers and the calibrated model, nothing of the calibration (D-035) |
| `references/optimization.md` | the defaults, the acceptance rules of the polish, the time split |
| `references/loss.md` | what the polish minimizes |

## Process

- Defaults are constants (`DEFAULT_OPTIMIZER`, `DEFAULT_OPTIONS`): nothing built with keywords in default arguments
  (Mooncake traces them). `DEFAULT_OPTIMIZER` is a `DefaultOptimizer()`, which `first_stage(opt_method, autodiff, T)`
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
  iterations and losses of `CalibratedData` count every run). `optimal_variables_and_errors` returns them.
- A calibration may start next to its solution (`with_market`, `calibrated_parameters` at other inputs): the polish must
  converge from there too, on its own (the steps at the rounding floor, D-023).

## Outputs

`calibrate(model, und, method, mkt, opt_method, opt_options; parametrization, autodiff, polish, polish_backend, min_vega)`
returns `CalibratedData` (`model`, `OptimalParam`, `OptimalValue`, `ModelVolatility` shaped as `mkt.Volatility`, a smile per
maturity on the host, `NaN` at the quotes left out (#25); `Converged`,
`Iterations`, `LossCalls` of the optimizer) and warns when the optimizer stopped at its iteration or time limit
(`warn_if_stopped_by_limit`, #46; tested in `test/runtests.jl`, "Optimizer at its limit"). Checked by
`test/runtests.jl` (stationarity on DAX) and `test/models_methods.jl` (synthetic surfaces recovered).

## Verify (Kaimon)

Run in a session of this project after a change here (`ex(q = false, ...)`; setup: `using FinancialCalibrator, FinancialMonteCarlo, FinancialToolbox, Test, Dates; const FC = FinancialCalibrator`). Observed 2026-11-21, Julia 1.13.4, FinancialMonteCarlo 0.9.0.

| Check | Expect |
|:--|:--|
| `calibrate(bs, AnalyticMethod(), MarketData([0.5, 1.0, 2.0], Date(2020) .+ Day.([182, 365, 730]), fill(0.01, 3), 70.0:10.0:130.0, fill(0.25, 3, 7)))` | `OptimalParam ≈ [0.25]` (rel. 1e-15), `OptimalValue` ~1e-31 |
| `calibrate(BlackScholesProcess(0.2), und, AnalyticMethod(), mkt)` on DAX | `OptimalParam ≈ [0.2010]`, `OptimalValue ≈ 0.0492`, 9 `NaN` in `ModelVolatility` (the quotes left out) |
