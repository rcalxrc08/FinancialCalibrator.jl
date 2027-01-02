# Status

_What is in flight. Layer 4: volatile, rewritten freely; GitHub issues are the source of truth, this file is the index
an agent reads first._ Updated: 2027-01-02

**CI (2027-01-02), D-044.** The tests run in three parallel jobs, the lines of `files` in `.github/workflows/CI.yml`, with one report of the coverage. The derivatives of `test/models_methods.jl` are in `test/derivatives.jl`. The benchmark suite has every model, `Float32` and the reverse modes.

**0.9.1 (2027-01-02, LocalRegistry), D-043, rcalxrc08/FinancialToolbox.jl#152.** A model price below its value for a volatility of zero is an `Inf` loss, as one at the upper bound: FinancialToolbox 0.8.18 throws there, and no longer returns a volatility of 0. On the device
the CUDA extension checks it before the kernel. No change for quotes out of the money. Needs FinancialToolbox 0.8.18.

**0.9.0 (2027-01-01, LocalRegistry), breaking, #129, pull request #135 (D-037 to D-042).** `calibrate(model, und, rate, method, surface, vols, settings = CalibrationSettings())` with the arguments of FinancialMonteCarlo, differentiable in the
quotes, the spot, the dividends and the rates, second derivatives included. Gone: `MarketData`, `CalibratedData`, `CalibrationProblem` with `init`, `solve!` and `with_market`, `sensitivities`, `calibrated_parameters`, `vol_errors`, the date of
`RawMarketData`; `adapter` returns `(; und, rate, surface, vols, dates)`.

- One pricing path for every method (D-037), the derivatives of a solution without ImplicitDifferentiation (D-039), no second polish next to the sizes checked last (#137, D-040), a smaller damping in `Float32` (D-041), an `SVector` from the default parametrizations,
  where Enzyme crashed the process now and then (#142, D-042).
- Needs FinancialMonteCarlo 0.13.4 and FinancialClosedForms 0.1.12 (its #14, #23, #27).
- Against 0.8.0: calibrations 0.92 to 1.00 (`NelderMead` in `Float32` and `Float64`, 99 and 1929 quotes: 0.98 to 1.00; `LBFGS` on Heston, 8 runs in alternation: 1.01), with the derivatives in every market input 0.63 to 0.88 (ForwardDiff, one chunk). With ForwardDiff's default chunk 6.4 to 14: the documentation shows one chunk (#136).
- Tests: the CPU suite on x86 and aarch64, GPU 70 of 70 (MX150), Reactant 9 of 9 on the CPU and on CUDA.
- The documentation is new (#138): `methods.md`, `backends.md` and `gpu.md` answer one question each. Its four charts of times are measured with 0.9.0 (2027-01-01). `benchmark/home_page.jl` takes the minimum of 15 runs, no more the median of 5, which moved by 30% and more; measure after a pause, not right after another heavy job.

Next: the full run of the benchmarks on a free night (#41).

**0.8.0 (2026-12-29, LocalRegistry), breaking.** Its notes:

- Breaking: `AnalyticMethod` is no longer exported (#112, D-013). Code that takes it from here loads its package: `using FinancialCalibrator, FinancialClosedForms`.
- Breaking: the result of `calibrate` and `solve!` is numbers, with the calibrated model as `res.model` (#97, D-035). `sensitivities` and `calibrated_parameters` take the calibration instead of its result: `calibration = init(CalibrationProblem(model, und, method, mkt));
  res = solve!(calibration); sensitivities(calibration)`.
- Breaking: the functions of the quotes alone, `calibrated_parameters(model, und, method, mkt, vols)` and `calibrated_parameters_function`, deprecated since 0.7, are gone.
- GPU tests of #97 and #125: 64 of 64 (MX150, 2026-12-29).
- `benchmark/backends/stages.jl`: the chain from the market to an exotic by stage and backend, measured on Heston ("From the market to an exotic" in `docs/src/backends.md`). ForwardDiff inside the calibration, a reverse backend outside.
- One Hessian of the loss for each solution (#125, D-036): the derivatives of a calibration in the market no longer compute it again for each chunk of inputs, gradient or exotic.
- Fixed: with Enzyme and `set_runtime_activity`, a market that is constant only at run time had a derivative in forward mode, and was written into in reverse mode.

- Needs FinancialToolbox 0.8.15 (its #140): before it, Enzyme in forward mode as `conditions_backend` could give a wrong gradient without an error (0.2% on the synthetic market of the tests, on aarch64; right on x86). The tests and the docs take FinancialFFT 0.11.13.

**2026-12-30:** every benchmark of the documentation measured again with 0.8.0 (`benchmark/backends/results/2026-12-30.txt`, `docs/src/assets/benchmarks.toml`). Median 0.78 of the times of 2026-12-24. Slower: `LBFGS()` in `Float32` (Heston on the device 505 against 264 ms, Variance Gamma 150 against 118 ms; the loss is near its rounding, #52) and one loss with Carr–Madan (1.3 to 1.9 times, with errors of 1e-12 in place of 1e-8 where the characteristic function decays fast). New failure: the mixture with Enzyme forward as `implicit_backends.y` (#41).

**2026-12-28:** the documentation in the design shared by the packages (`references/docs_design.md`): `backends.md` starts from the recommendation and folds the long tables, "Similar packages" is a page, and the closed forms with
their Dupire check moved to FinancialClosedForms.jl.

**2026-12-28:** 0.7.4 released (LocalRegistry), on FinancialFFT 0.11.11: D-028 to D-032, Julia 1.11 or later. 0.7.5 released (LocalRegistry): D-033, D-034, on FinancialMonteCarlo 0.13.1 and FinancialClosedForms 0.1.9; GPU tests 64 of 64 (MX150).

**2026-12-28:** `sensitivities(res)` and `sensitivities(f, res)` (#94, D-034): the derivatives in the market by name, of the parameters and of any price of the calibrated model. Open from the issue: fewer backend options.

**2026-12-28:** one list of the constants for differentiation (#114, D-032), read by the marks of ChainRules and by the extensions of Enzyme and Mooncake; the market is a constant of the errors for Zygote and Mooncake. The Zygote gradient of the loss is 2.7 to 10 times
faster on DAX, its Jacobian of the errors 5 to 14 times; Mooncake and Enzyme as before.

**2026-12-28:** a closed form prices the quotes of all the maturities in one broadcast (`quote_prices` of FinancialClosedForms 0.1.8, D-033; PR #120).

**2026-12-28:** Julia 1.10 dropped (the author's choice): the compat floor is 1.11, CI runs Julia 1.

**2026-12-27:** on the device a price at its upper bound is an `Inf` loss too, no longer a `KernelException` that ended the calibration (#113, D-031). Kou on DAX: 5 of 24 calibrations stopped, now none.

**2026-12-27:** Nelder–Mead with a method sized from a tolerance (D-028, rcalxrc08/FinancialFFT.jl#185): the plan no longer keeps the sizes of discarded points, and
the first stage runs again only where the loss at the optimum changed. NIG on DAX: 260 losses to 111. Open: with derivatives a trial point still widens the plan for good (Kou with `LBFGS()`
from one of 8 starts: most of the terms of all eight).

**2026-12-27:** the default first stage stops at the rounding of the loss (D-030): about a third fewer evaluations in `Float32` on DAX, `Float64` as before. Left in `Float32`: `Inf` results from starts where a deep out-of-the-money price rounds to zero, and Kou.

**2026-12-27:** the polish could try the same rejected steps in turn until its 100 iterations were over, on the lognormal mixture in both number types and on Kou in `Float32` (D-029). Fixed, same results with fewer losses.

**2026-12-27:** a partial `benchmark/backends` run (74 cases, `benchmark/backends/results/2026-12-27.txt`) and `benchmark/home_page.jl` on 0.7.3 with FinancialFFT 0.11.10 and FinancialMonteCarlo 0.13: the tables of `backends.md` and of the home page updated. Zygote on the device is 3 to 5 times faster on Heston and on the mixture; no new failure, and Enzyme's forward mode now works on the device (EnzymeAD/Enzyme.jl#4048). Open: Nelder–Mead on Normal Inverse Gaussian with `CosMethod(1e-6)` takes 335 losses instead of 118 and 10 times as long (LBFGS does not change): rcalxrc08/FinancialFFT.jl#185, a fix in its PR #186. ForwardDiff's loss gradient of Variance Gamma on the device is about 25% slower (`benchmark/CONTEXT.md`).

**2026-12-26:** #103, no run-time dispatch left in the sensitivities outside of ForwardDiff: same results, about 4% faster on Black–Scholes, and the time moves less with the types loaded in the session.

**2026-12-26:** 0.7.3 (LocalRegistry), on FinancialMonteCarlo 0.13 (its #147, #139): `with_parameters` instead of `set_parameters!`, nothing else changes here; #100 below is in it.
Tested with FinancialFFT 0.11.8 on Julia 1.10 and 1.13 (634 tests each), Reactant 9 of 9.

**2026-12-25:** #100, the GPU on Julia 1.10. The sensitivities work with FinancialToolbox 0.8.12 (compat floor): nested dual numbers through `blsimpv` were
not inferred. The Mooncake gradient of a Fourier method on the device needs Julia 1.11: Base's flattened broadcast of the NIG exponent is
`Any` on Mooncake's dual numbers in 1.10; the test is skipped there and the docs say so. CI has no GPU: run `test/gpu.jl`.

**2026-12-19:** 0.6.2 released (FinancialFFT 0.11, `innermost_value`, #80, #81); #83 (`CalibratedData` in the parameters'
type), #84 (Mooncake's own `reduce(vcat)`) merged. Full `benchmark/backends/run_all.sh` again (`benchmark/backends/results/2026-12-19.txt`, 301
cases, 15 slow ones rerun): the `backends.md` tables updated; no new failure; ForwardDiff's Heston loss gradient slower
than on 2026-12-12 (#85, partly FinancialFFT 0.10.6).

**2026-12-22:** ready for the FinancialFFT after 0.11.1 (rcalxrc08/FinancialFFT.jl#157, a COS range per strike of a smile): the
terms of `CosMethod(ε)` no longer depend on the volatility in Black–Scholes, so the resize test of `CosMethod` moves to
Heston.

**2026-12-23:** FinancialFFT 0.11.2 is out (suite 615/615 with it, GPU 50 included). Use 0.11.3: on Julia 1.10,
0.11.2 throws under Enzyme over ForwardDiff, which this package's CI found (rcalxrc08/FinancialFFT.jl#161). Docs settings (proposal 5 of #66): the
recommended method is `CosMethod(1e-6)`, `CosMethod(1e-4)` for Variance Gamma, with LBFGS 1.3-11x faster calibrations than the former fixed
sizes on the DAX surface; the tables of `benchmark/home_page.jl` measured again; QuantLib's 75 terms are enough here too. The docs
said that the GPU overtakes the CPU near 500 strikes: on this laptop the CPU stays ahead up to 5000. `benchmark/backends/` stays at
`CosMethod(1024)`, so that its results compare with the older ones.

**2026-12-24:** `benchmark/backends/run_all.sh` and `benchmark/home_page.jl` ran on 0.7.1 (313 cases, `benchmark/backends/results/2026-12-24.txt`): the
tables of `backends.md` and of the home page updated. No new kind of failure but #98, fixed. Found on the way:

- #98 (PR #99, D-027, released in 0.7.2): a calibration in `Float32` could stop with a `DomainError`, because a loss that cannot be priced only at the
  rounding of dual numbers was thrown as a failure of the derivatives. With FinancialFFT 0.11.6 (its #169, now the compat), 0 failures in the 15 `Float32`
  combinations scanned. GPU suites with both: 51 of 51 here, 480 of 480 in FinancialFFT.
- C and J on the device take 1.2 to 1.5 times as long as on 2026-12-19. This package's share is 1.2 to 1.26: 127 inputs instead of 108 for ForwardDiff as `x`, 11 chunks
  instead of 9. A reverse backend for `x` does not pay it, and is 2.7 times faster there (mixture, `Float64`: 0.43 → 0.16 s).

## Current focus

Benchmarks on AirspeedVelocity.jl (2026-12-24, D-026): the first suite of the pull requests, compared with master in a comment, the same workflow in every
package of the author; `bench/` and `docs/benchmarks.jl` moved to `benchmark/`.

0.7.2 (2026-12-24, LocalRegistry): #98 (above). Needs FinancialFFT 0.11.6.

0.7.1 (2026-12-24, LocalRegistry): #88 (PR #91), the sensitivities with a coarse `CosMethod`: exact second derivatives in FinancialFFT 0.11.5, and a
warning for a Hessian that is not that of a minimum (D-025). GPU suite 51 of 51 (the 52 noted for 0.7.0 counted one test twice).

0.7.0 (2026-12-23, LocalRegistry, breaking; PR #90): rcalxrc08/FinancialMonteCarlo.jl#94 and #75. Needs FinancialMonteCarlo 0.12.2 and
FinancialFFT 0.11.4. Whole calibrations on DAX over 0.6.2, three GitHub runners: 0.46-0.89 with `LewisMethod(400, 8001)`, 0.62-1.04 with the
COS methods (the worst: Variance Gamma with `CosMethod(1e-4)`; tables on the PR).

- The loss prices on one plan (D-020): the exponent of a Lévy model once for all the maturities. The FinancialFFT extension is
  gone.
- `CalibrationProblem`, `init`, `solve!`, `with_market` (D-021); `calibrate` is `solve!(init(...))`.
- `calibrated_parameters(res, x)`, `x = market_inputs(und, mkt)` (D-022): the sensitivities to the spot, the dividends and
  the rates too. The forms of the quotes alone are deprecated.
- The polish takes undamped steps at the rounding floor (D-023) and learns the curvature of the residuals (D-024).
- The sizes of `CosMethod(ε)` and `LewisMethod(ε)` are checked at the optimum before the polish too (D-011): one polish less where
  they grow, Heston on DAX with `CosMethod(1e-6)` 91 → 68 ms.
- `test/reactant` runs again. Found on the way: with a method too coarse the sensitivities are silently wrong (#88).
- `test/gpu.jl` passes (MX150): the sensitivities needed both levels of ForwardDiff on every number of the device
  (`references/sensitivities.md`).
- `benchmark/backends/run_all.sh` ran on 0.7.1 on 2026-12-24 (above).

0.6.0 released 2026-12-17 (PR #72, D-019): `Parametrization.from_params` takes `get_parameters(model)`, a NamedTuple
(FinancialMonteCarlo 0.12), and the defaults read the parameters by name; `to_params` still gives the flat vector.
Suite 619/619 with FinancialMonteCarlo 0.12.0 and FinancialFFT 0.10.9 (GPU 50 and SPX 8 included). PR #68 (option
surfaces) merged before it.

0.5.0 released 2026-12-17 (PR #70, LocalRegistry): everything below that says "unreleased" (#67, #63, #61, #59/#50,
#58/#25/#41/#54, #53/#19, #33/#52), compat FinancialMonteCarlo 0.10.1, 0.11. Suite on a clean checkout of the release
commit with FinancialFFT 0.10.8 and FinancialMonteCarlo 0.11.2: 593 passed (GPU 50 and SPX 8 included, MX150).
Open since: #69 (implicit sensitivities from the polish Jacobian), #71 (Chebyshev proxies: closed
2026-12-23, FinancialChebyshev.jl 0.2.0 with `calibrate` here).

PR #68 (2026-12-14, released in 0.5.0): #56 option 1 (D-018). `MarketData` converts both ways
with FinancialMonteCarlo's `EuropeanOptionSurface`: `ZeroRate(mkt)`, `EuropeanOptionSurface(mkt, und)`,
`MarketData(surface, und, zero_rate; vols | prices, refDate | maturityDates)`. The surface priced on `ZeroRate(mkt)` has the prices of
the loss (DAX: closed form 1.4e-13, Heston/COS and VG/Lewis bit for bit). Compat FinancialMonteCarlo 0.10.2, 0.11. Option 2,
the surface priced in one call, waits for rcalxrc08/FinancialFFT.jl#92.

PR #67 (merged 2026-12-13, unreleased): #55, `CosMethod(ε)` sized once per maturity in the
cache, through `FinancialFFT.cos_fixed_method` (`CosMethod(N; tail)`), which rcalxrc08/FinancialFFT.jl#116 adds on top
of rcalxrc08/FinancialFFT.jl#115 (its #64: the COS range differentiated; both merged 2026-12-13, unreleased: the
extension code runs in CI, and Codecov turns green, once that FinancialFFT is released). Without it the extension leaves `CosMethod(ε)`
as before. Also on the branch: the first stage runs again where the methods are widened at the optimum (Kou on DAX with
`CosMethod(1e-6)` reached its optimum only so). Suite 2026-12-13: 535 passed with the two FinancialFFT branches, 524 with
0.10.5 (no GPU here); on the GPU machine (MX150) 593 with FinancialFFT#116 and 582 with 0.10.5, `gpu.jl` (50) and
the SPX tests (8) included; Heston on DAX with `CosMethod(1e-6)` calibrates the same on the device and the host (242
iterations, 442 loss calls, the same terms per maturity). Found while comparing with QuantLibAAD (#65): Heston on its DAX
surface with `CosMethod(128)` stops unconverged, the gradient 9% off with the range constant (#66).

PR #63 (merged 2026-12-13, unreleased): the implicit function with the strict check of DifferentiationInterface again
(ImplicitDifferentiation's default). The cotangent of `sum(calibrated_parameters(...))` is a `Vector` (Zygote) or a
FillPattern `PatternVector` (PatternVectors' rule, loaded with FinancialFFT); both pass, at the same cost (6.5-6.7 ms,
DAX mixture, Zygote outside): with `DirectLinearSolver` the pullback starts with `Aᵀ \ -dy`, a dense `Vector` whatever
the cotangent, so its type never reaches a strict check. Suite with it: 582 passed, GPU included. The PR also carried the
`backends.md` tables of the 2026-12-12 run. Next on the implicit derivatives: #64 (opt-in truncated-SVD solver).

#61 (merged 2026-12-12, PR #62, unreleased; D-017, supersedes D-014): the loss is the broadcast form everywhere; the scalar
loop of the closed form (#44), its Zygote rule (#54) and `scalar_loop` are gone. SLNM/DAX, loop → broadcast (FinancialToolbox
0.8.5, FinancialClosedForms 0.1.4, now the compat): ForwardDiff gradient 89.1 → 68.9 μs (Float32 74.5 → 50.0), Mooncake
124 → 99 μs, Enzyme reverse 111 → 99.5 μs, Zygote unchanged. `maturity_errors` collects the host prices with a loop of
`vcat`s (`all_active_prices`): no closure, so Enzyme reverse works in Float32 (#41 item 9, tested). Inner-backend
matrix on the new loss (2026-12-11, mixture/DAX): loss gradient ForwardDiff 83 μs, Enzyme reverse 106, Mooncake 115,
Enzyme forward 131 → 81 with rcalxrc08/FinancialToolbox.jl#106 (0.8.6), Zygote 1.7 ms;
calibration FD/FD 4.2 ms; ∂p*/∂v gradient (Zygote outside) `x` FD 6.0, Mooncake 6.5, Zygote 7.1 ms. Enzyme next to
ForwardDiff in the implicit backends needs no runtime activity with FinancialToolbox 0.8.7 (its #108, now the compat)
and the conditions returning an array per branch: the mixture (`x`, `y`, conditions) and Black–Scholes/Cos (conditions,
tested); Enzyme forward as `conditions_backend` also needed the DI#754 `TupleArray` converted. VG/Lewis and Heston/Cos
fail to compile in all three roles: EnzymeAD/Enzyme.jl#4193 (`exp2` of a run-time integer, from ForwardDiff's `ldexp`
in Base's complex `sqrt` and division of duals; reduction posted there). The
`backends.md` tables come from the full `benchmark/backends/run_all.sh` of 2026-12-12 on this branch (`benchmark/backends/results/2026-12-12.txt`,
301 cases, 10 hours): no case fails that passed on 2026-12-10; the mixture with Enzyme as `x` or `y` works; ForwardDiff
inside 8-44% faster on the Fourier methods (VG loss gradient 8.7 → 4.9 ms), so Enzyme forward now ties with it in
`calibrate`; Zygote outside is the fastest on the Jacobian (Heston 1.1 → 0.26 s); the device Jacobian on 1929 quotes
4.1 min → 18 s (`Float32` 1.9 min → 15 s). Heston `Float32` `LBFGS()` 0.50 → 0.82 s, reproduced twice: not #61 but
FinancialToolbox's last bits, which HagerZhang follows in `Float32` (77 loss calls with 0.8.3, 154 with 0.8.7, the same
cost per call; MoreThuente 31 → 40; #52).

FinancialToolbox 0.8.4 and FinancialClosedForms 0.1.3 (2026-12-11), measured on `benchmark/backends/bench.jl` (fresh processes,
alternating): ForwardDiff unchanged, the reverse-mode Jacobians of `vol_errors` slower (Enzyme 1.43 → 3.60 ms, Zygote
+50%, Mooncake +10%); fixed by rcalxrc08/FinancialToolbox.jl#102 (Enzyme's batched reverse) and
rcalxrc08/FinancialClosedForms.jl#6 (the kernel below 32 strikes): 1.75, 116 and 9.5 ms. FinancialToolbox.jl#103
(ForwardDiff's duals vectorized): `vol_errors` Jacobian 13-36% faster, ∂p*/∂v 12.3 → 7.7 ms; with it "Stationary on the
market" compared two values equal to roundoff, now within 1e-12 (branch `stationary-roundoff`). The compat bounds
already admit the releases; bump them with the next releases of the two.

#50 (2026-12-10, D-010, unreleased): the conditions are linear in the quotes on the device too. `LinearQuotes` keeps J₀ᵀ
as an array of the device, and `quotes_term` reduces J₀ᵀ (S v - S v₀) to one host number per variable; the dead
`Nothing` byproduct and its conditions are gone. Against master on the GPU (alternating fresh processes, Zygote
outside): Heston/Cos gradient on 99 quotes 0.99 → 0.36 s, 1929 quotes 40 → 4.8 s (`Float32` 19 → 2.9 s), Jacobian on 99
quotes 4.6 → 0.98 s, 1929 quotes in `Float32` 1.9 min → 16 s, in `Float64` 4.1 min → 17 s; `test/gpu.jl` checks the
device byproduct. Mooncake for x now works on the device, and a reverse backend for x is the fast one there: 1929
quotes in `Float32` 2.6 s with ForwardDiff for x (the default), 0.43 s with Zygote or Mooncake (the host's time).

#41 and #54 (2026-12-08, merged into `master` 2026-12-09 by PR #58, unreleased, D-016): the reverse backends
see less of the package. Mooncake reuses the derived rule of the loss (pool per signature; loss gradient Heston/Cos
32 → 10 ms, VG 37 → 18 ms, SLNM 101 → 57 μs); Zygote differentiates `quote_errors` (positional) and the broadcast form of
the closed form (SLNM 1.66 → 0.93 ms; a `UnionAll`-typed keyword made Zygote regenerate its pullback at every call);
Enzyme runs `priceable` through `invokelatest` (group 7: a `DomainError` instead of a silent zero gradient). Also fixes
a regression of #25: the Enzyme Jacobian of `vol_errors` on the Fourier methods needed runtime activity (the identity
`flat_quotes` returned the constant quotes), now tested with Enzyme `calibrate` on Heston/Cos. Upstream, filed:
FinancialFFT#111 (Mooncake with the Clenshaw rrules, Lewis 1.8x; allocations, GC 8% of a Fourier loss),
PatternVectors#28 (`materialize_mixture` not specialized; fixed on PatternVectors main 2fed9e6, 2026-12-09). To report: Zygote's pullback regenerated for a
`UnionAll`-typed keyword (toy in `references/autodiff.md`).

#25 (2026-12-08, merged into `master` 2026-12-09 with PR #58, which contained PR #57; unreleased, for 0.5.0, D-015): a strike grid per maturity. `MarketData` holds a smile
per maturity in the layout of FinancialMonteCarlo's `OptionSurface` (ArraysOfArrays `VectorOfVectors`, flat strikes and
quotes, offsets on the host); the quotes are differentiated flat (`flatview(mkt.Volatility)`), `ModelVolatility` has
the layout of the surface, the grid/matrix constructor stays. The adapter keeps the moneyness points of each maturity,
the CBOE strategies the listed strikes of each expiry within `moneyness = (0.8, 1.2)` (no interpolation, #11). On DAX
the loss and the calibration are unchanged bit for bit. Breaking, for 0.5.0. Run locally 2026-12-09 (PR #58): `test/gpu.jl`
after making the flat quotes and strikes non-differentiable (Zygote projected onto the device `VectorOfVectors`),
`test/local/cboe_spx.jl` (8/8), the docs build (the `grid` helper of the heatmaps moved before its first use in
`docs/figures.jl`, which otherwise called `Plots.grid`).

#44 (2026-12-08, D-014, superseded by D-017 on 2026-12-11): the closed-form loss on the host was one scalar loop over
the quotes; #61 measured it slower than the broadcast once FinancialToolbox 0.8.5 vectorized the broadcasts.

Upstream to recheck: ImplicitDifferentiation#239 (open) adds native Mooncake rules (forward and reverse) for an
`ImplicitFunction` on an `Array`; when released, drop the host rule of `implicit_variables` in the Mooncake extension
(keep it for the device) and test Mooncake forward mode for `calibrated_parameters`.

`master` (2026-12-08, #19, D-013, PR #53): the closed forms moved to FinancialClosedForms.jl
(LocalRegistry, 0.1.0 registered 2026-12-08); `AnalyticMethod` re-exported (until #112), the CUDA+Mooncake extension and `check_shift`
gone with them. For 0.5.0, with the default first stage (D-012).

Docs (2026-12-08, merged): `closed_form.md` checks Dupire's formula at build time: the mixture closed form traced with
Symbolics and differentiated exactly gives FinancialMonteCarlo's local variance (`docs/formulas.jl`, relative
differences ~1e-15).

0.3.0 released 2026-11-25 (LocalRegistry): FinancialMonteCarlo 0.10 and FinancialFFT 0.8, the `Underlying` is an
argument next to the model (FinancialMonteCarlo#72, D-007). #42 closed. `test/financialfft_example.jl` follows the
FinancialFFT calibration page again at `rtol = 1e-8` (FinancialFFT#102, 2026-11-26). 0.4.3 (2026-11-27): #33, the polish stops where its Jacobian leaves the domain
(`normal_equations_or_nothing`, 523e95b). 0.4.2 (2026-11-26): #37 point 1, the polish stops at the rounding floor
(three rejections with a predicted decrease below sqrt(eps) of the loss); compat FinancialFFT 0.10 (`CosMethod(ε)`). 0.4.1 (2026-11-26): compat FinancialFFT 0.8, 0.9
(`LewisMethod(ε)`, FinancialFFT#48). 0.4.0 (2026-11-26, LocalRegistry): #46,
`calibrate` warns when Optim stops at its iteration or time limit, `CalibratedData` keeps `Converged`,
`Iterations`, `LossCalls`.

AD backend combinations that fail in the benchmark (#41). Fixed: groups 1, 3a, 3b, 4 (FinancialFFT 0.6.3, c1e256c), 3c (2aaa5ef), 3d (Mooncake 0.5.74, the compat floor since 2026-11-29: the device Jacobian works; the `reduce(vcat)` rule is kept, faster than Mooncake's own on the host).
The status table is #41 comment 7059648077 (edited in place); open points and next steps are comment 7061673022.

Float32 against Float64 (2026-12-02, FinancialFFT 0.10.4, `benchmark/backends/results/2026-12-02.txt`, arrays table of
`docs/src/backends.md`): on the 1929-quote Heston surface host `Float32` is 2-4x faster than `Float64` (it was 2-4x slower
before FinancialFFT#96) and beats the MX150 in either type; on 99 quotes the two cost about the same. Accuracy: parameters
1e-5 to 2e-4, derivatives of the calibrated parameters 4e-5 to 4e-3 against `Float64`. `LBFGS()` in `Float32` makes 2.5x
the loss calls on Heston (#52): the default first stage uses MoreThuente (D-012). On the market quotes no first stage is
robust in `Float32` (Nelder–Mead misses Kou 5/5, LBFGS Variance Gamma 3/5).

Reactant (D-008, 2026-11-29): the closed-form loss and its Enzyme gradient compile with Reactant (`test/reactant`, local, Linux CPU and CUDA); correct, slower than the host (`docs/src/backends.md`).

#47 (2026-12-07, released in 0.4.7 with the ImplicitDifferentiation 0.9.5 fix, D-011): `LewisMethod(ε)` sized once per maturity in `loss_cache` (`cache.methods`, the
FinancialFFT extension, FinancialFFT now a weak dependency 0.9/0.10), widened by the objective of the optimizer where
the loss is `Inf` and at the optimum (`resize_methods!`, `method_union`). On DAX the loss is 4-7x faster (Black–Scholes
1.77 → 0.27 ms, Kou 4.2 → 0.76, Heston 6.7 → 1.7 at `ε = 1e-6`; Variance Gamma 1.2x at 1e-4, its 170000-node short
maturity) and `calibrate` 2-3x (Kou 1.6 → 0.5 s, Heston 4.5 → 2.1 s; same loss calls, optimum within the tolerance;
Kaimon session, not isolated). `docs/src/assets/benchmarks.toml` measured again 2026-12-07 (Julia 1.13.4): the
settings table has the Lewis tolerance losses with fixed grids (1e-6: Black–Scholes 1.6 → 0.30 ms, Heston 5.8 → 1.7).
#55 (continues #47, closed 2026-12-08): `CosMethod(ε)` sized once per maturity (PR #67, merged 2026-12-13), active with the next FinancialFFT. CI of 0b590dd failed on the Enzyme
tests of `calibrated_parameters`: ImplicitDifferentiation 0.9.5 (2026-12-07, #235) types its Enzyme returns by the
activity passed in; the extension now passes the activity of `(y, z)` (`implicit_activity`).

Profile (2026-12-07, host Float64, the bench scenarios, FinancialFFT 0.10.4, FinancialMonteCarlo 0.10.3): the package adds
no hot spot of its own. The Heston (`CosMethod(1024)`, 2.9 ms) and variance gamma (`LewisMethod(100, 4001)`, 3.9 ms) losses
spend 98% in the FinancialFFT pricer (the characteristic exponent broadcast); the SLNM loss (118 μs) spends about 60% in
`blsimpv` (Let's Be Rational) and the rest in the closed-form prices. A variance gamma `calibrate` (Nelder–Mead, ForwardDiff
polish) is 70% Nelder–Mead and 30% polish, 98% of both in the loss. The levers are the number of loss calls (#33, #47) and
the pricer, not this package; nothing new opened.

## Active work

| Item | Branch | Issue | Next step |
|:--|:--|:--|:--|
| `calibrated_parameters_function`: the implicit function built once, its solver remembers the last quotes (ForwardDiff chunks run one calibration: 45 quotes 1.044 → 0.439 s) | `master`, 0.4.5 | #48 | released |
| Conditions linear in the quotes, B = -J₀ᵀ S (D-010): gradients 2-3x, Jacobians 2.5-8.5x, 1929-quote gradient 30x faster on the host; on the device too since #50 (gradients 2-8.5x, Jacobians 4.7-14x) | `master`, 0.4.6; device unreleased | #49, #50 | released; #50 for 0.5.0 |
| Default first stage: `LBFGS(linesearch = MoreThuente())` when `autodiff` is not finite differences, `NelderMead()` otherwise (D-012, measured 2026-12-08 in `references/optimization.md`); `g_tol` scaled in Float32 rejected | `master`, unreleased | #33, #52 | release (0.5.0: the default changes end points) |
| Loss on a surface (one call for all maturities) | — | #56, FinancialMonteCarlo#83 | the conversions are on the branch above (option 1, D-018); price the surface in one call where a method specializes it (option 2, rcalxrc08/FinancialFFT.jl#92; the loss keeps a method and an underlying per maturity) |
| Enzyme on the device (forward and reverse) | `master` | #41 group 5 | same assertion and warnings as Enzyme#4094 in both modes: comment there with the reverse case |
| Enzyme `parmsRemoved` | `master` | #41 group 2 | toy reproducer for Enzyme |
| Groups 6 and 7 | `master` | #41 | 7: done (2026-12-18): Enzyme 0.13.222 fixed #4108, `priceable` is `inactive` again, Float32 Heston gradients tested in both modes, compat floor 0.13.222. 6: recheck with that release, meanwhile reduce it (batched reverse over a `ComplexF32` Cos sum) |
| Docs and Mooncake as inner `x` timing | `master` | #41 group 8 | Heston Enzyme `calibrate` cells measured and tested (D-016); full bench rerun done 2026-12-12 (`benchmark/backends/results/2026-12-12.txt`, tables of `docs/src/backends.md` updated; the previous one 2026-12-10); ForwardDiff outside now through `calibrated_parameters_function` with the default chunk (one chunk for all the quotes: 5-11x slower with ImplicitDifferentiation 0.9.5, `references/autodiff.md`); left: Mooncake as inner `x` timing |

## Known issues

| Issue | Symptom | Workaround |
|:--|:--|:--|
| #27 | shifted lognormal mixture on DAX converges to a degenerate corner (α ≈ −234) | — (optimum is degenerate, cond ≈ 5e9) |

## Technical debt and enhancements

- #64 opt-in truncated-SVD linear solver for the implicit derivatives at ill-conditioned optima (#27), through
  ImplicitDifferentiation 0.9.5's custom solver interface (2026-12-13); #56 calibrate from a FinancialMonteCarlo `OptionSurface` (option 1 on the branch above; option 2 waits for FinancialFFT#92).
- #44 SLNM loss allocations: parametrization done (4fd3176), scalar-loop loss done (D-014); #54 Zygote on the loop: done (D-016, the broadcast form under Zygote).
- #37 linear convergence of the polish: solved in 0.7.0 by the curvature of the residuals (D-024); #32 Halley steps: measured, not worth it (Newton/Halley 1.9–3.6× slower), proposed won't-fix.
- #33 derivative-based first stage instead of Nelder–Mead (in Float32 wait for #52); #34 avoid the p×n matrix for one direction.
- #52 LBFGS in Float32: 2.5x the loss calls on Heston (line search). Measured 2026-12-07 (comment 7495660440): `MoreThuente` 77 → 31 calls (535 → 253 ms, and 317 → 243 ms in Float64), a `g_tol` scaled by `sqrt(eps(T))` 156 ms; both change defaults, decide with #33. #51 closed as not planned (2026-12-03): the secant polish saves 30% of the Jacobians only on Heston, and stops early on Kou.
- #25 a strike grid per maturity: done, on `master` since 2026-12-09 (D-015); #19 moved to FinancialClosedForms.jl as its #1 (2026-12-08);
  #9 maturities in parallel. #10 closed (2026-11-27): the settings table of `docs/src/backends.md` has the tolerance forms too; ε = 1e-6 meets
  4e-8 in volatility for every model, at 2-7 ms per loss spent choosing the sizes (#47 chooses the Lewis ones once); Variance
  Gamma is best with `CosMethod(1e-4)`. #47 done for `LewisMethod(ε)` (see Current focus).

## Working notes

Notes of an active initiative go next to this file as `state/YYYY-MM-DD-<topic>.md`; when it ends, what stays true
moves to `references/` or `references/decisions.md` and the note is deleted. The AD study of 2026-11-19/20 is already
in `references/autodiff.md`, `docs/src/backends.md` and `benchmark/backends/results/2026-11-20.txt`.
