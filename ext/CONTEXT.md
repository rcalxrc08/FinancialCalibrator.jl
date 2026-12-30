# Extensions

## Inputs

| Load | Why |
|:--|:--|
| `FinancialCalibratorCUDAExt.jl` | `calibration_method` for `CuArray` strikes: the method in `CudaMode`; `check_prices` for `CuArray` prices: both bounds in one reduction (D-031) |
| `FinancialCalibratorEnzymeExt.jl` | forward, augmented primal and reverse rules of `calibrated_variables` and of `solution_variables` (what `calibrate` differentiates, D-038), calling ImplicitDifferentiation's with the activity of its output `(y, z)` (`implicit_activity`, ImplicitDifferentiation 0.9.5); `priceable`, `widen_plan!` and `market_at` inactive, the constants of the list that Enzyme does not find by itself (`src/03_loss/constants.jl`, D-032; the `invokelatest` rules of #41 group 7 and D-016 removed: EnzymeAD/Enzyme.jl#4108 fixed in Enzyme 0.13.222, the compat floor) and the result of a calibration an `inactive_type` (#75) |
| `FinancialCalibratorReactantExt.jl` | skips `check_prices` on traced values (a traced `Bool` has no value to branch on, D-008; `check_shift` moved to FinancialClosedForms with the closed forms) |
| `FinancialCalibratorMooncakeExt.jl` | the Mooncake rules of `implicit_variables`, of `solution_variables` (D-038), of `loss` (its `try`, #40; the derived rule of `loss_value` reused from a pool per signature, D-016), the list of constants as zero derivative (`src/03_loss/constants.jl`, D-032), `NoTangent` for the result of a calibration (#75) |
| `references/autodiff.md` | why each rule exists (#20, #21) |
| `references/dependencies.md` | why these packages are weak dependencies |

## Process

An extension only adds methods; the types and functions it needs live in `src/`. Enzyme must never trace the
construction of the implicit function. A function without a derivative goes into the list of `src/03_loss/constants.jl`, not into a rule here.

## Outputs

Checked by `test/models_methods.jl` (Enzyme, Mooncake), `test/constants.jl` (the list against the rules), `test/gpu.jl` (only with `CUDA.functional()`) and `test/reactant` (local, Linux).
