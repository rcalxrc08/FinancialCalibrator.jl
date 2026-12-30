# The derivatives of calibrate: the implicit function

_Stage 05 reference._ (Layer 3 reference: stable facts, loaded only when a stage CONTEXT.md lists it.)

`src/05_sensitivities/sensitivities.jl`: `solution_variables(vols, numbers, calibration)` is the only function with derivatives (D-038). It wraps the solution in
`ImplicitDifferentiation.ImplicitFunction`: the solver returns the solution of the calibration, with the byproduct `LinearInputs`, and `linear_conditions` are g₀ + H (y - y₀) + B (x - x₀),
so that no pricing is differentiated
from outside (D-010, #49, D-036; on the device B is a device matrix and its product one reduction per variable, #50). H = ∇²ᵧL and B = ∂ₓ∇ᵧL are computed once for each differentiated
call: g₀ by `DI.gradient` with `conditions_backend`, H as its Jacobian with
`implicit_backends.y`. ImplicitDifferentiation differentiates the linear conditions with `implicit_backends` (x: the market inputs, y: the variables), `MatrixRepresentation`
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
On the GPU (the surface and the quotes on the device) `calibrate` and its gradients with ForwardDiff, Zygote, Mooncake and Enzyme (in the quotes a `CuVector`, like them)
match the host; timings in `docs/src/backends.md`.
In `market_columns` two levels of ForwardDiff meet, the variables' and the market's. ForwardDiff nests them by the order of a counter
(`tagcount`, a generated function), which the GPU compiler runs again in the order of the kernel: (market, variables) was (8, 4)
on the host and (9, 10) on the device, so the kernel's numbers did not fit the array (an `InvalidIRError` with `CosMethod`; ForwardDiff
1.5.1, CUDA 6.6.0, Julia 1.13.4). With the quotes on the device every number has both levels before the broadcasts
(`market_level`, `both_levels`), so that no kernel orders them. Reported as JuliaDiff/ForwardDiff.jl#886; recheck with new ForwardDiff and CUDA releases.

The market inputs beyond the quotes (#75, 2026-12-22): on DAX, Variance Gamma with `LewisMethod(200, 2001)`, the columns of
the spot, of a dividend and of a rate against bump and recalibrate (bumps of 1e-6 to 1e-5) to 6e-8, 3e-7 and 1.3e-6
(relative, the worst parameter), a quote to 1.2e-6. The columns of the whole market cost one second derivative of the errors in three
directions. `test/models_methods.jl` checks every column against −H⁻¹∂ₓ∇L written without the package.

More than one level of dual numbers (2026-12-30): ImplicitDifferentiation takes one, so `newton_variables` gives the solution by Newton's iteration on the gradient of the loss, on
numbers of all the levels, with the plain Hessian kept: each step gains one order, so as many steps as levels. Second derivatives of `calibrate` along a shift and a slope of the
quotes and in the spot agree with differences of the first to 1e-3 (`test/core.jl`).
- **Without ForwardDiff** (2026-12-30): the Hessian of the loss is a difference of differences, with steps of its own (`hessian_backends`, `nested_backends`: central inside, `eps^(1/4)` outside), as the market columns had. With the default step, up to 0.8.0, its noise was as large
  as its entries: the derivatives of Black–Scholes were off by 2e-3 and those of Variance Gamma were wrong altogether, without an error. Now 1e-7 and 5e-3 (the conditioning of the calibration multiplies the 1e-7 of the Hessian).
