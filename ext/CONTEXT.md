# Extensions

## Inputs

| Load | Why |
|:--|:--|
| `FinancialCalibratorCUDAExt.jl` | `calibration_method` for `CuArray` strikes: the method in `CudaMode`; `check_prices` for `CuArray` prices: both bounds in one reduction (D-031) |
| `FinancialCalibratorEnzymeExt.jl` | forward, augmented primal and reverse rules of `calibrated_variables`, calling ImplicitDifferentiation's with the activity of its output `(y, z)` (`implicit_activity`, ImplicitDifferentiation 0.9.5); `priceable` inactive (the `invokelatest` rules of #41 group 7 and D-016 removed: EnzymeAD/Enzyme.jl#4108 fixed in Enzyme 0.13.222, the compat floor), `widen_plan!` inactive (#47), `market_at` inactive and the result of a calibration an `inactive_type` (#75) |
| `FinancialCalibratorReactantExt.jl` | skips `check_prices` on traced values (a traced `Bool` has no value to branch on, D-008; `check_shift` moved to FinancialClosedForms with the closed forms) |
| `FinancialCalibratorMooncakeExt.jl` | the Mooncake rules of `implicit_variables`, of `loss` (its `try`, #40; the derived rule of `loss_value` reused from a pool per signature, D-016), `implicit_calibration`, `loss_cache` and `check_prices` as zero derivative, `NoTangent` for the result of a calibration (#75) |
| `references/autodiff.md` | why each rule exists (#20, #21) |
| `references/dependencies.md` | why these packages are weak dependencies |

## Process

An extension only adds methods; the types and functions it needs live in `src/`. Enzyme must never trace the
construction of the implicit function.

## Outputs

Checked by `test/models_methods.jl` (Enzyme, Mooncake) `test/gpu.jl` (only with `CUDA.functional()`) and `test/reactant` (local, Linux).
