# Tests

_What each test file covers and how long it takes._ (Layer 3 reference: stable facts, loaded only when a stage CONTEXT.md lists it.)

The tests call the exported functions only (#79). Two exceptions, with a comment where they are: the Levenberg–Marquardt algorithm on residuals that no surface gives, and the sizes
that the plan chooses from a tolerance, which no result shows. `test/runtests.jl` has the helpers: `dax()` (the arguments of `calibrate` for the DAX), `calibrate_to`, `half_squares` (the loss
written with `pricer` and `implied_vols`), `start_of_search` (the loss and its gradient at the start as the optimizer sees them, from Optim's state: how a test reads the loss, its `Inf`
and the gradient of each backend) and `counted_parametrization` (how many evaluations a calibration takes).

`test/core.jl` (data, closed form, calibration, the loss of the search, stationarity on DAX, the derivatives with ForwardDiff on DAX against recalibration, second order, Float32),
`test/models_methods.jl` (models × methods grid, calibration of synthetic surfaces, and the full Jacobian of `calibrate` over every market input against -H⁻¹∂ₓ∇ₚL and recalibration
for BS/Cos and VG/Lewis, with every backend; a calibration on the next market from the last solution; Enzyme on Heston/Cos: the gradient of the loss and the refinement with its
Jacobians in both modes, `calibrate` with Enzyme forward as `autodiff`, and `Float32` gradients (#41, D-016); Zygote is a test-only
dependency), `test/financialfft_example.jl` (the calibration page of FinancialFFT run verbatim, Heston by hand-written
Levenberg–Marquardt and H⁻¹Jᵀ, against `calibrate` and its ForwardDiff Jacobian with the same
`Parametrization`: parameters 1e-8, sensitivities 1e-6; and the gradient of a Monte Carlo Asian option through the
calibration against the chain rule and recalibration with bumps of 1e-6, larger ones cross the kinks of the variance
floor since the calibrated Heston violates Feller), `test/constants.jl` (the list of the constants for differentiation, `src/03_loss/constants.jl`, against the marks of ChainRules and the rules of the extensions; the derivatives in the market with the market a constant inside, D-032), `test/cboe.jl` (a synthetic CBOE chain: parsing, filters, parity, the surface, and the adapter with a maturity
below the threshold, #2), `test/local/cboe_spx.jl` (local only, see above), `test/context.jl` (every file a CONTEXT.md lists exists, every source file and reference is reached from a contract, every contract is routed from the root CONTEXT.md), `test/aqua.jl` (Aqua.test_all), `test/gpu.jl` (run only if
`CUDA.functional()`: the prices, the loss and its gradients, `calibrate` and its derivatives with the surface on the device). The testsets report only at the end, so `runtests.jl` logs progress: `progress(name)` prints `[N s] name` (seconds since the run began) at the start of the package loading, of every testset of `core.jl`, `models_methods.jl` and `gpu.jl`, and of each included file (`logged_include`, which also logs `Finished … in N s`): a hung or slow testset shows up by name. The standalone files (`cboe.jl`, `financialfft_example.jl`, `local/cboe_spx.jl`, `context.jl`, `aqua.jl`) do not call `progress`, so they still run on their own. A full local run with a GPU takes about 27 minutes (measured 2026-11-20: core testset 2, `models_methods.jl` 12, `financialfft_example.jl` 1, `aqua.jl` 1, `gpu.jl` 9). Every FinancialFFT method runs on the GPU (FinancialFFT ≥ 0.5). The compat is FinancialFFT 0.6.1 and FinancialMonteCarlo 0.8, 0.9 (#30, #31): `ShiftedLogNormalMixture` became `ShiftedProcess(LogNormalMixture(η, λ, und), α)` with tuples, whose Monte Carlo is the Brigo–Mercurio local volatility (European prices converge to `AnalyticMethod`, tested with Sobol), and constructors throw `DomainError`.
