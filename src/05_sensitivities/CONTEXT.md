# Stage 05: sensitivities

The derivatives of `calibrate` in the market: the quotes, the spot, the dividends, the zero rates.

## Inputs

| Load | Why |
|:--|:--|
| `sensitivities.jl` | `solution_variables(vols, numbers, calibration)`, the solution as a function of the market, the one function with derivatives (D-038); `curve_numbers` (the spot, a dividend and a rate per maturity), `implicit_solution` and `implicit_function` (ImplicitDifferentiation on the solution), `LinearInputs` (the byproduct, B = ∂ₓ∇ᵧL and H = ∇²ᵧL, #49, D-036), `market_columns` (its columns for the spot, the dividends and the rates), `linear_conditions` (in the inputs and in the variables, D-010, D-036; on the device `inputs_term` reduces B (x - x₀) to host numbers, #50), `solution_and_pullback` (the ChainRules and Mooncake rules), `newton_variables` (more than one level of dual numbers), `CheckedHessianSolver` (D-025) |
| `references/sensitivities.md` | backends verified, the methods whose derivatives are wrong (Cos on VG/NIG) |
| `references/autodiff.md` | the outer and inner backends, the Enzyme rules of the extension |
| `ext/CONTEXT.md` | when touching the Enzyme or Mooncake rules |

## Process

- `calibrate` is differentiated through one function, `solution_variables(vols, numbers, calibration, ...)` (D-038): dual numbers in its body, a ChainRules rule next to it, the rules of Enzyme and Mooncake in `ext/`. More than one level of
  dual numbers: `newton_variables`.
- The optimizer is never differentiated: ImplicitDifferentiation applies ∂x*/∂v = −(∂ₓ∇ₓL)⁻¹ ∂ᵥ∇ₓL at the solution.
- The inputs are one flat vector: the quotes, maturity by maturity (#25), the spot, then a dividend and a zero rate per maturity. The solution is at those of the calibration, so the
  solver only returns it, with H and B.
- The `Calibration` and the settings are constants for every backend: `NoTangent` for Mooncake, `inactive_type` for Enzyme. `check_differentiable`: the calibration ended at parameters
  that can be priced.
- `market_columns` differentiates the market inside and the variables outside: the other nesting was wrong with
  FinancialToolbox ≤ 0.8.10 (its D-017).
- The derivatives are only as good as the Hessian: at an ill-conditioned optimum (the shifted mixture on DAX goes to the
  Bachelier limit, condition number 5e9) they depend on rounding, whatever the backend.

## Outputs

`solution_variables`, called by `calibrate`. Checked by `test/core.jl` (ForwardDiff on DAX against recalibrations, second order), `test/models_methods.jl` (−H⁻¹∂ₓ∇L over every input,
recalibration, Zygote, Mooncake, Enzyme, on surfaces with strikes of their own per maturity; quotes that are constant only at run time; an exotic through the calibration),
`test/financialfft_example.jl` (the derivatives written by hand) and `test/gpu.jl`.

## Verify (Kaimon)

Run in a session of this project after a change here (`ex(q = false, ...)`; setup: `using FinancialCalibrator, FinancialClosedForms, FinancialMonteCarlo, FinancialToolbox; const FC = FinancialCalibrator; (; und, rate, surface, vols, dates) = adapter(retriever(CalibrationID("Dax", "22Aug2016", "EUR"), IOFileInputStrategy()))`).

| Check | Expect |
|:--|:--|
| `ForwardDiff.gradient(v -> calibrate(BlackScholesProcess(0.2), und, rate, AnalyticMethod(), surface, v).model.σ, vols)` (ForwardDiff in the environment) | `1 / length(vols)` for every quote |
| the other backends: Zygote, Mooncake and Enzyme are test dependencies only | `run_tests()` green |
