# Extensions

## Inputs

| Load | Why |
|:--|:--|
| `FinancialCalibratorCUDAExt.jl` | `calibration_method` for `CuArray` strikes: the method in `CudaMode` |
| `FinancialCalibratorEnzymeExt.jl` | forward, augmented primal and reverse rules of `calibrated_variables`, calling ImplicitDifferentiation's with the activity of its output `(y, z)` (`implicit_activity`, ImplicitDifferentiation 0.9.5); `priceable` through `Base.invokelatest` in forward and reverse rules (#41 group 7, D-016: Enzyme's own code computes `ComplexF32` values wrong, EnzymeAD/Enzyme.jl#4108), `resize_methods!` inactive (#47) |
| `FinancialCalibratorFinancialFFTExt.jl` | `maturity_method`, `method_covers` and `method_union` for `LewisMethod(ε)` (#47) and `CosMethod(ε)` (#55, with a FinancialFFT that has `cos_fixed_method`): the grid of each maturity chosen once in `loss_cache` and checked at the optimum (D-011) |
| `FinancialCalibratorForwardDiffExt.jl` | `primal_value` of a ForwardDiff dual number, for the check of `loss` that the values can be priced (#42) |
| `FinancialCalibratorReactantExt.jl` | skips `check_prices` on traced values (a traced `Bool` has no value to branch on, D-008; `check_shift` moved to FinancialClosedForms with the closed forms) |
| `FinancialCalibratorMooncakeExt.jl` | the Mooncake rules of `implicit_variables`, of `loss` (its `try`, #40; the derived rule of `loss_value` reused from a pool per signature, D-016) and of `reduce(vcat, ...)` (the concatenation of `maturity_errors`: Mooncake has its own since 0.5.74, chalk-lab/Mooncake.jl#1484, ours is faster on the host), `implicit_calibration` and `loss_cache` as zero derivative |
| `references/autodiff.md` | why each rule exists (#20, #21) |
| `references/dependencies.md` | why these packages are weak dependencies |

## Process

An extension only adds methods; the types and functions it needs live in `src/`. Enzyme must never trace the
construction of the implicit function.

## Outputs

Checked by `test/models_methods.jl` (Enzyme, Mooncake) `test/gpu.jl` (only with `CUDA.functional()`) and `test/reactant` (local, Linux).
