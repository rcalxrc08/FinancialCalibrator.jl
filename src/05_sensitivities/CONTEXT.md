# Stage 05: sensitivities

The calibrated parameters as a differentiable function of the market: the quotes, the spot, the dividends, the zero rates.

## Inputs

| Load | Why |
|:--|:--|
| `sensitivities.jl` | `market_inputs` and `split_market_inputs` (the layout of `x`, #75), `CalibrationSolver` (memo of the last inputs, solution and byproduct, kept in the calibration, #48), `LinearInputs` (the byproduct, B = ∂ₓ∇ᵧL and H = ∇²ᵧL, #49, D-036) and `market_columns` (its columns for the spot, the dividends and the rates), `linear_conditions` (in the inputs and in the variables, D-010, D-022, D-036; on the device `inputs_term` reduces B (x - x₀) to host numbers, #50), `implicit_calibration`, `calibrated_parameters` |
| `by_name.jl` | `sensitivities(calibration)` and `sensitivities(f, calibration)` (#94, D-034, D-035): the same derivatives by name, for the parameters and for any `f(model, und, rate)`, from H and B (`variables_jacobian`) without ImplicitDifferentiation |
| `references/sensitivities.md` | backends verified, the methods whose derivatives are wrong (Cos on VG/NIG) |
| `references/autodiff.md` | the outer and inner backends, the Enzyme rules of the extension |
| `ext/CONTEXT.md` | when touching the Enzyme or Mooncake rules |

## Process

- `calibrate` is differentiated through one function, `solution_variables(vols, numbers, calibration, ...)` (D-038): dual numbers in its body, a ChainRules rule next to it, the rules of Enzyme and Mooncake in `ext/`. More than one level of
  dual numbers: `newton_variables`.
- The optimizer is never differentiated: ImplicitDifferentiation applies ∂x*/∂v = −(∂ₓ∇ₓL)⁻¹ ∂ᵥ∇ₓL at the solution.
- The inputs `x` are one flat vector, `market_inputs(und, mkt)`: the quotes `flatview(mkt.Volatility)` (every quote,
  maturity by maturity; #25, D-015), the spot, then a dividend and a zero rate per maturity. The solver, the conditions and
  `implicit_variables` take an `AbstractVector`. The quotes in the loss, their call flags and the sizes of the plan are
  those of the calibration, for every `x`.
- The calibration (`CalibrationCache`) is a constant for every backend: `NoTangent` for Mooncake, `inactive_type` for Enzyme. `check_differentiable`: it must have run,
  with the polish, and ended at parameters that can be priced.
- `market_columns` differentiates the market inside and the variables outside: the other nesting was wrong with
  FinancialToolbox ≤ 0.8.10 (its D-017).
- The derivatives are only as good as the Hessian: at an ill-conditioned optimum (the shifted mixture on DAX goes to the
  Bachelier limit, condition number 5e9) they depend on rounding, whatever the backend.

## Outputs

`sensitivities(calibration)`, `sensitivities(f, calibration; autodiff)`, checked by `test/financialfft_example.jl` (the gradient of the composition over the whole market, a moved spot) and, for a
tuple of parameters, `test/models_methods.jl`.
`calibrated_parameters(calibration, x; conditions_backend, implicit_backends)`, `calibration` from `init` with `polish = true`, after `solve!`.
Checked by `test/runtests.jl` (BS against 1/n, recalibration, a strike grid per maturity) and
`test/models_methods.jl` (−H⁻¹∂ₓ∇L over every input, recalibration, Zygote, Mooncake, Enzyme, on surfaces with strikes of
their own per maturity).

## Verify (Kaimon)

Run in a session of this project after a change here (`ex(q = false, ...)`; setup: `using FinancialCalibrator, FinancialMonteCarlo, FinancialToolbox, Test, Dates; const FC = FinancialCalibrator`). Observed 2026-11-21, Julia 1.13.4, FinancialMonteCarlo 0.9.0.

| Check | Expect |
|:--|:--|
| `calibration = init(CalibrationProblem(bs, und, AnalyticMethod(), msyn))`; `res = solve!(calibration)`; `calibrated_parameters(calibration, market_inputs(und, msyn))` on the synthetic surface of stage 04 | equal to `res.OptimalParam` |
| derivatives (−H⁻¹∂ₓ∇L, every backend): need ForwardDiff/Zygote/Mooncake/Enzyme, which are test dependencies only | `run_tests()` green (the session's project env cannot load them) |
