# The derivatives of calibrate: the implicit function

_Stage 05 reference._ (Layer 3 reference: stable facts, loaded only when a stage CONTEXT.md lists it.)

`src/05_sensitivities/sensitivities.jl`: `solution_variables(vols, numbers, calibration)` is the only function with derivatives (D-038). It applies the implicit
function theorem with `SolutionDerivatives` (D-039), computed once for each differentiated call: the factors of H = ∇²ᵧL, the Jacobian J of the errors (the mixed derivatives in the quotes are -Jᵀ, exactly) and the mixed derivatives M in the
spot, the dividends and the rates. H is the Jacobian, with `hessian_backend`, of the gradient of the loss, with `conditions_backend`; J is taken with `polish_backend`. No pricing is differentiated by the package of the caller. All backends
default to ForwardDiff (few parameters). ImplicitDifferentiation did it until 0.8.0. Checked on DAX against central differences of recalibrations: BS with Cos (∂σ*/∂vᵢ = 1/n exactly, n the quotes in the loss), VG and NIG
with Lewis to ~1e-3. `CosMethod` needs FinancialFFT 0.11.5: the second derivatives of its truncation range were wrong before, and with few terms the
sensitivities with them (#88: NIG with `CosMethod(256)` on DAX off by about 100% against recalibrations, 2e-5 since). With too few
terms the derivatives are now those of the method, which is not those of the model: 5% to 37% on NIG with 256 terms, 0.03% and 0.2% with `CosMethod(1e-4)`. `warn_if_not_minimum` warns,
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

More than one level of dual numbers (2026-12-30): `SolutionDerivatives` are constants, first derivatives only, so `newton_variables` gives the solution by Newton's iteration on the gradient of the loss, on
numbers of all the levels, with the plain Hessian kept: each step gains one order, so as many steps as levels. Second derivatives of `calibrate` along a shift and a slope of the
quotes and in the spot agree with differences of the first to 1e-3 (`test/core.jl`).
- **Without ForwardDiff** (2026-12-30): the Hessian of the loss is a difference of differences, with steps of its own (`hessian_backends`, `nested_backends`: central inside, `eps^(1/4)` outside), as the market columns had. With the default step, up to 0.8.0, its noise was as large
  as its entries: the derivatives of Black–Scholes were off by 2e-3 and those of Variance Gamma were wrong altogether, without an error. Now 1e-7 and 5e-3 (the conditioning of the calibration multiplies the 1e-7 of the Hessian).
