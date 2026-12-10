# Stage 05: sensitivities

The calibrated parameters as a differentiable function of the quoted volatilities.

## Inputs

| Load | Why |
|:--|:--|
| `sensitivities.jl` | `CalibrationSolver` (memo of the last quotes, solution and byproduct, #48), `LinearQuotes` (the byproduct: B = -J₀ᵀ S, #49), `CalibrationConditions` (linear in the quotes, D-010; on the device `quotes_term` reduces J₀ᵀ (S v - S v₀) to host numbers, #50), `implicit_calibration`, `calibrated_parameters`, `calibrated_parameters_function` |
| `references/sensitivities.md` | backends verified, the methods whose derivatives are wrong (Cos on VG/NIG) |
| `references/autodiff.md` | the outer and inner backends, the Enzyme rules of the extension |
| `ext/CONTEXT.md` | when touching the Enzyme or Mooncake rules |

## Process

- The optimizer is never differentiated: ImplicitDifferentiation applies ∂x*/∂v = −(∂ₓ∇ₓL)⁻¹ ∂ᵥ∇ₓL at the solution.
- The quotes `v` are flat, `flatview(mkt.Volatility)` (every quote, maturity by maturity; #25, D-015): the solver, the
  conditions and `implicit_variables` take an `AbstractVector`. `calibrated_parameters` and the function of
  `calibrated_parameters_function` also take the surface (`VectorOfVectors`), which they flatten before the implicit
  function (`flat_quotes`).
- The derivatives are only as good as the Hessian: at an ill-conditioned optimum (the shifted mixture on DAX goes to the
  Bachelier limit, condition number 5e9) they depend on rounding, whatever the backend.

## Outputs

`calibrated_parameters(model, und, method, mkt, vols; conditions_backend, implicit_backends, ...)`, `vols` the flat
quotes. Checked by `test/runtests.jl` (BS against 1/n, recalibration, a strike grid per maturity) and
`test/models_methods.jl` (−H⁻¹∂ᵥ∇L, Zygote, Mooncake, Enzyme, on surfaces with strikes of their own per maturity).

## Verify (Kaimon)

Run in a session of this project after a change here (`ex(q = false, ...)`; setup: `using FinancialCalibrator, FinancialMonteCarlo, FinancialToolbox, Test, Dates; const FC = FinancialCalibrator`). Observed 2026-11-21, Julia 1.13.4, FinancialMonteCarlo 0.9.0.

| Check | Expect |
|:--|:--|
| `calibrated_parameters(bs, AnalyticMethod(), msyn)` on the synthetic surface of stage 04 | equal to `calibrate(...).OptimalParam` |
| derivatives (−H⁻¹∂ᵥ∇L, every backend): need ForwardDiff/Zygote/Mooncake/Enzyme, which are test dependencies only | `run_tests()` green (the session's project env cannot load them) |
