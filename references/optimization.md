# Optimizer and Levenberg-Marquardt polish

_Stage 04 reference._ (Layer 3 reference: stable facts, loaded only when a stage CONTEXT.md lists it.)

`calibrate` builds the cache and calls `calibrate_cached`, which calls `optimal_variables_and_errors` (`OptimalValue` and
`ModelVolatility` come from the polish's last residuals, no re-pricing; #22): Optim's `optimize`, with
`first_stage(opt_method, autodiff, T)` (the default `DefaultOptimizer()` becomes `LBFGS(linesearch = MoreThuente())`, or
`NelderMead()` with `AutoFiniteDiff()`; D-012, measured below), and the default
options `DEFAULT_OPTIONS = Optim.Options(g_tol = 1e-6)`, which hand over to the polish (Optim's `1e-8` crawled: Kou
2.7 s -> 1.4 s on DAX, same optimum for 7 models; `FULL_OPTIONS` with `polish = false`) and stop at the rounding of the loss
in the type `T` of the variables too (`first_stage_options`, D-030, measured below), and
`autodiff` (an ADTypes backend, used by gradient optimizers), then with `polish = true` `levenberg_marquardt` on
`vol_errors` (Jacobian by `polish_backend` through DifferentiationInterface; steps that throw or do not decrease the sum of
squares rejected, `step_accepted`: a step is taken if it lowers the sum of squares (`Σ (e_new - e)(e_new + e)`, no
cancellation) or, within sqrt(eps) of it, halves the gradient Jᵀe + S δ; near the optimum the noise of the implied vols
(~1e-14, ±1e-15 on the sum) hides the decrease a step promises (6e-18 on DAX/BS), and the GPU polish stopped 9e-10
short of σ* = mean of the quotes; a step accepted on the gradient starts a phase in which every step must halve the
gradient and stay within sqrt(eps) of the sum where it began, and which ends when the decrease the next step promises,
`-(gᵀδ + δᵀHδ/2)`, has not halved (with a FiniteDiff Jacobian the two criteria alternated for all 100 iterations). At the
rounding floor, a promise below `sqrt(eps)` times the loss, a rejected step is followed by one almost without damping
(`μ = sqrt(eps)`) and the polish ends if that one is rejected too, or was before from the same point (D-023, D-029; three rejections in a row before, #37). The Hessian of
a step is `JᵀJ + S`, with `S` the curvature of the residuals learnt from the change of J over the last step (`residual_curvature`,
D-024): 3 to 5 Jacobians on DAX, 17 along the flat valley of Kou, where the polish ends when the undamped step promises nothing;
a rejected step below `xtol` or a non-finite Jacobian (Kou on DAX) ends it as well;
the Jacobian is recomputed only after an accepted step; with J on the GPU, JᵀJ and Jᵀe are formed there and the p × p solve is on the host, timings in the
comment above the function). The polish is what makes the
end point stationary (|∇L| ~ 1e-8 on DAX instead of NelderMead's ~1e-3).

- Time split of a default calibration (Heston/Lewis 4001, DAX, host): Nelder–Mead 60% (142 losses, hands over at
  L = 4.1e-3 vs 2.35e-3), polish 40% (17 linearly converging steps, then ~28 trials at the rounding floor, #37),
  everything else < 1%. Polish only: 0.95 s vs 1.88 s, same optimum (#33). `LewisMethod(100, 2001)` halves the cost
  at 7e-7 in the vols (#10). Scripts were in the session scratchpad, not in the repository.
- Default arguments of `calibrate`/`calibrated_parameters` are the constants `DEFAULT_OPTIMIZER`/`DEFAULT_OPTIONS`, not
  `NelderMead()`: a default argument is evaluated in the method Mooncake traces, and `NelderMead()` builds `Dict(kwargs)`,
  whose constructor has a try/catch on Julia 1.10 (Mooncake fails). Do not construct anything with keywords there.

## A Jacobian outside the domain (#33)

The polish computes its Jacobian through `normal_equations_or_nothing`: where the residuals can be priced but their dual
numbers leave the domain of the model, it returns `nothing` and the polish stops (at the start or after an accepted
step), as for a non-finite Jacobian. ForwardDiff 1 compares duals with their partials at a boundary
(`Dual(1.0, 1e-17) <= 1` and `0 <= Dual(0.0, NaN)` are false), so mixture weights that sum to 1 in value fail the check
of `LogNormalMixture` (a mixture of three lognormals on DAX after Nelder–Mead) and a saturated `p = 1/(1 + e^{-x})` fails
the one of `KouProcess`; `calibrate` threw a `DomainError` there.

## Measured: first stage (#33) and order of the polish (#32), 2026-11-27

DAX, recommended method per model (#10), ForwardDiff, 5 starts (default and parameters scaled by U(0.5, 1.5)):
`LBFGS()` + polish reaches the best optimum from all 30 starts of the six smooth models, 1.6–2.4 times faster than
Nelder–Mead (Kou: the same, and Nelder–Mead missed one start); LM from the start is fastest but ends elsewhere for 4 of
5 Kou starts; `NewtonTrustRegion` is robust but slower than LBFGS (3.3 times on Kou); the mixture (#27) ends in a
different point with every stage, and LBFGS once took 47975 losses. A Newton (exact Hessian) or Halley polish halves the
steps of Gauss–Newton but is 1.9–3.6 times slower (a Hessian per step), and on Kou stops at a worse point. Numbers in
the #32 and #33 comments; scripts were in the session scratchpad.

## Measured: the default first stage (#33, #52), 2026-12-08

Same harness as above, run again (FinancialCalibrator 0.4.7, FinancialFFT 0.10.4, FinancialMonteCarlo 0.10.4, Julia
1.13.4; one process per model and float type; 5 starts, seed 33; timings of single runs after a warm-up). Median
time, and starts ending above the best loss found for the model (relative gap > 1e-6 in Float64, > 2e-3 in Float32):

| model | NM, Float64 | LBFGS HZ | LBFGS MT | NM, Float32 | LBFGS MT, Float32 |
|:--|:--|:--|:--|:--|:--|
| Black–Scholes | 0.017 s | 0.011 s | 0.009 s | 0.011 s | 0.107 s |
| Merton | 0.144 s | 0.068 s | 0.071 s | 0.099 s | 0.083 s |
| Kou | 1.06 s, 3/5 off (+10%) | 1.37 s | 1.38 s | 0.84 s, 5/5 off | 0.83 s, 1/5 off |
| Variance Gamma | 2.04 s | 1.18 s | 1.01 s | 1.23 s, 1/5 off | 0.99 s, 3/5 off |
| NIG | 0.88 s | 0.49 s | 0.49 s | 0.52 s | 0.38 s, 1/5 off |
| Heston | 0.62 s | 0.21 s | 0.23 s | 0.26 s | 0.28 s |
| mixture of 3 lognormals | 0.043 s, +2.7% | 0.017 s, up to 1216 losses | 0.018 s, at most 131 losses | 0.34 s, 5174 losses | 0.008 s |

The mixture has a degenerate optimum (#27): every LBFGS start ends within 1.2e-5 of the best, Nelder–Mead 2.7% above.
In Float32, `g_tol` scaled by `sqrt(eps(T)/eps(Float64))` (2.3e-2) misses Kou 4/5 and the mixture by 60%, and
`g_tol = sqrt(eps(Float32))` behaves as 1e-6: neither is used. Script and log were in the session scratchpad. Since D-030 the change of the loss
stops it too, `f_reltol = 2048 eps(T)`: no more starts end above the best loss than with `g_tol` alone (counts in D-030).

## When the optimizer stops at its limit (#46)

`optimal_variables_and_errors` also returns the Optim result. `calibrate_cached` keeps `Optim.converged` (or a stop of
the default options at the rounding of the loss, `stage_converged`, D-030),
`Optim.iterations` and `Optim.f_calls` in `CalibratedData` (`Converged`, `Iterations`, `LossCalls`) and warns when
`Optim.termination_code` is `Iterations` or `Time`, with a hint about an inaccurate pricing method when the optimizer
took more than 20 losses per iteration (a line search with wrong derivatives: LBFGS on Kou with `CosMethod(256)` on DAX
spent 1000 iterations and 49486 losses, 73 s, FinancialFFT#101). The warning is in `calibrate` only, not in the solver of
`calibrated_parameters`, which stays inferred (checked 2026-11-26: `optimal_variables_and_errors` inferred with the
result type).

## Where the optimizer stops at an unpriceable point (#38)

`optimal_variables_and_errors` prices the optimizer's end point once (`numerical_or_nothing`): if it cannot be priced
(a numerical failure such as a negative model price), the polish is skipped and `calibrate` returns the `Inf` result,
with or without the polish; otherwise the polish starts from those residuals, so the surface is not priced twice. Before,
the polish priced the point itself, outside its failure guard, and the `DomainError` of the loss came out.

## The polish is inferred: the ForwardDiff chunk from the model (#36)

`DI.prepare_jacobian(errors, AutoForwardDiff(), x)` let ForwardDiff pick its chunk from `length(x)` at run time: the
prepared Jacobian was a `UnionAll` over the chunk, and everything the Levenberg–Marquardt loop computes from it (`J`,
`A`, `g`, `D`, the step, the phase of `step_accepted`) dispatched at run time, 21 reports of JET in FinancialCalibrator
(`errors` itself and `DI.jacobian` with a concrete preparation were inferred). The number of parameters of a model is a
constant of its type, `FinancialMonteCarlo.parameter_count` (FinancialMonteCarlo 0.9.1), so `calibrate` passes
`fixed_chunk_backend(polish_backend, model, x)`: `AutoForwardDiff{min(N, 12)}` when the backend has no chunk size and the
parametrization keeps the number of variables, the backend as given otherwise (a chunk larger than the input is an
error). `normal_equations` takes `errors::F where F`, since it only passes it on (Julia would compile it for
`::Function`). No function barrier.

Measured 2026-11-23 (i7-8550U, Julia 1.13.4; DAX, shifted lognormal mixture, `AnalyticMethod`, polish from the start
point; JET `report_opt` on the polish; before and after in interleaved processes, two rounds, BenchmarkTools):

| | JET reports (in FinancialCalibrator) | min | allocations |
|:--|--:|--:|--:|
| before (run-time chunk) | 123 (21) | 14.5-15.4 ms | 11600 |
| after (`AutoForwardDiff{6}`) | 40 (0) | 14.3-15.0 ms | 10462 |

Same end point and loss. The 40 reports left are in Base (`show` and string handling of the error and `@debug` paths).

## Methods sized from a tolerance (#47, D-011)

`LewisMethod(ε)` and `CosMethod(ε)` (#55) are sized once per maturity in the plan of the cache, at the start. Where the optimizer reaches parameters that those
grids cannot price (a negative price, `Inf` loss), the objective widens them to cover those parameters too
(`widen_plan!`, FinancialMonteCarlo's `widen!`: the wider range at the finer spacing, so the grids only grow) and evaluates the
loss again: without it an `Inf` vertex of the first simplex stopped Nelder–Mead after 7 losses (Heston on DAX,
`LewisMethod(1e-6)`). An optimizer without derivatives (Nelder–Mead) discards most of such points, so there they are priced with a plan of their
own (`with_new_plan`), and the plan of the search is widened only where they beat its best point (`search_objective`, D-028).
The grids are checked at the optimum, before the polish and after it. Where they were widened and the loss changed by more than the `g_abstol` of the
optimizer, the first stage and the polish run again from there; where it did not, only the polish does (`errors_and_change`, D-028). At most `MAX_RESIZES = 3` runs of the first stage (#55) and `MAX_POLISHES = 10` polishes
follow, until one stays where the sizes were checked last; `CalibratedData` counts the iterations and losses of every run. A COS method with too few terms is inaccurate without an `Inf` loss to widen it on the way: Kou on DAX
with `CosMethod(1e-6)`, whose range widens towards its optimum (FinancialFFT#101), ended with the polish alone at a loss
0.06% above that of choosing the terms at every pricing (3.6644e-3 against 3.6623e-3); with the first stage again, at
it (3.6623e-3), in 0.38 s against 1.27 s.
