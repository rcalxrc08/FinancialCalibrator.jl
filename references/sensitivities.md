# calibrated_parameters: implicit derivatives

_Stage 05 reference._ (Layer 3 reference: stable facts, loaded only when a stage CONTEXT.md lists it.)

`src/05_sensitivities/sensitivities.jl`: `calibrated_parameters` (the solver and the conditions are structs there; `implicit_variables` is
the call of the implicit function, a separate function for the Mooncake rule) wraps the calibration in `ImplicitDifferentiation.ImplicitFunction`:
`CalibrationSolver` (the solution of the calibration at its own inputs; elsewhere `optimal_variables` on plain numbers, on the cache
of the calibration at the new spot, dividends and rates, from the last solution) and `linear_conditions`: g₀ + H (y - y₀) + B (x - x₀) with the byproduct `LinearInputs` of the solver, so that no pricing is differentiated
from outside (D-010, #49, D-022, D-036; on the device B is a device matrix and its product one reduction per variable, #50). The solver computes g₀ = ∇ᵧL by `DI.gradient` with `conditions_backend` and H as its Jacobian with
`implicit_backends.y`, once for each solution and pair of backends. ImplicitDifferentiation differentiates the linear conditions with `implicit_backends` (x: the market inputs, y: the parameters), `MatrixRepresentation`
and `DirectLinearSolver`, with DifferentiationInterface's strict check of the prepared pullbacks (the default). It
was off (`strict = Val(false)`) from 2026-11-12 to 2026-12-12: Zygote's cotangent of `sum(p)` was then a lazy vector,
not the `Vector` the pullback was prepared with. Now it is a `Vector`, or with PatternVectors loaded (by FinancialFFT) a
`PatternVector{T, FillPattern{T}}` from its `rrule` for `sum`, and both pass (DAX mixture, Zygote outside: 6.5-6.7 ms
either way; the whole suite, GPU included). All backends default to ForwardDiff (few parameters). The outer backend is free: ForwardDiff
duals, and the ChainRules rrule (Zygote tested, equal to ForwardDiff to 5e-16; Mooncake via `@from_chainrules`). With
Zygote outside, `x = AutoMooncake` is also exact (3.9e-16) but 160 s against 22 s on 15 quotes, mostly compilation;
`x = AutoZygote` fails (Zygote cannot differentiate the inner `ForwardDiff.gradient`: tag ordering error). Checked on DAX against central differences of recalibrations: BS with Cos (∂σ*/∂vᵢ = 1/n exactly, n the quotes in the loss), VG and NIG
with Lewis to ~1e-3. `CosMethod` needs FinancialFFT 0.11.5: the second derivatives of its truncation range were wrong before, and with few terms the
sensitivities with them (#88: NIG with `CosMethod(256)` on DAX off by about 100% against recalibrations, 2e-5 since). With too few
terms the derivatives are now those of the method, which is not those of the model: 5% to 37% on NIG with 256 terms, 0.03% and 0.2% with `CosMethod(1e-4)`. `CheckedHessianSolver` warns,
once per calibration, when the Hessian of the loss has a negative eigenvalue beyond rounding (D-025).
On the GPU (quotes as `CuArray`) `calibrate`, the ForwardDiff derivative and the Zygote gradient (a `CuVector`, the flat quotes) of
`calibrated_parameters` work and match the host (BS 1e-13, VG/Lewis 1e-7); timings in `docs/src/backends.md`.
In `market_columns` two levels of ForwardDiff meet, the variables' and the market's. ForwardDiff nests them by the order of a counter
(`tagcount`, a generated function), which the GPU compiler runs again in the order of the kernel: (market, variables) was (8, 4)
on the host and (9, 10) on the device, so the kernel's numbers did not fit the array (an `InvalidIRError` with `CosMethod`; ForwardDiff
1.5.1, CUDA 6.6.0, Julia 1.13.4). With the quotes on the device every number has both levels before the broadcasts
(`market_level`, `both_levels`), so that no kernel orders them. Reported as JuliaDiff/ForwardDiff.jl#886; recheck with new ForwardDiff and CUDA releases.

The market inputs beyond the quotes (#75, 2026-12-22): on DAX, Variance Gamma with `LewisMethod(200, 2001)`, the columns of
the spot, of a dividend and of a rate against bump and recalibrate (bumps of 1e-6 to 1e-5) to 6e-8, 3e-7 and 1.3e-6
(relative, the worst parameter), a quote to 1.2e-6. The columns of the whole market cost one second derivative of the errors in three
directions. `test/models_methods.jl` checks every column against −H⁻¹∂ₓ∇L written without the package.
