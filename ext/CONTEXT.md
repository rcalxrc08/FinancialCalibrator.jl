# Extensions

## Inputs

| Load | Why |
|:--|:--|
| `FinancialCalibratorCUDAExt.jl` | `calibration_method` for `CuArray` strikes: the method in `CudaMode` |
| `FinancialCalibratorEnzymeExt.jl` | forward, augmented primal and reverse rules of `calibrated_variables`, calling ImplicitDifferentiation's with the activity of its output `(y, z)` (`implicit_activity`, ImplicitDifferentiation 0.9.5); `priceable` and `resize_methods!` inactive (#42, #47) |
| `FinancialCalibratorFinancialFFTExt.jl` | `maturity_method` and `method_covers` for `LewisMethod(ε)`: the grid of each maturity chosen once in `loss_cache` and checked at the optimum (#47, D-011) |
| `FinancialCalibratorForwardDiffExt.jl` | `primal_value` of a ForwardDiff dual number, for the check of `loss` that the values can be priced (#42) |
| `FinancialCalibratorCUDAMooncakeExt.jl` | the Mooncake rule of `analytic_prices` on the device: differentiates `stateless_prices`, since Mooncake's CUDA broadcast refuses a callable with state (#41 group 3c) |
| `FinancialCalibratorReactantExt.jl` | skips `check_prices` and `check_shift` on traced values (a traced `Bool` has no value to branch on, D-008) |
| `FinancialCalibratorMooncakeExt.jl` | the Mooncake rules of `implicit_variables`, of `loss` (its `try`, #40) and of `reduce(vcat, ...)` (the concatenation of `maturity_errors`: Mooncake has its own since 0.5.74, chalk-lab/Mooncake.jl#1484, ours is faster on the host), `implicit_calibration` and `loss_cache` as zero derivative |
| `references/autodiff.md` | why each rule exists (#20, #21) |
| `references/dependencies.md` | why these packages are weak dependencies |

## Process

An extension only adds methods; the types and functions it needs live in `src/`. Enzyme must never trace the
construction of the implicit function.

## Outputs

Checked by `test/models_methods.jl` (Enzyme, Mooncake) `test/gpu.jl` (only with `CUDA.functional()`) and `test/reactant` (local, Linux).
