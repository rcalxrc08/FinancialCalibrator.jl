# Status

_What is in flight. Layer 4: volatile, rewritten freely; GitHub issues are the source of truth, this file is the index
an agent reads first._ Updated: 2026-11-27

## Current focus

0.3.0 released 2026-11-25 (LocalRegistry): FinancialMonteCarlo 0.10 and FinancialFFT 0.8, the `Underlying` is an
argument next to the model (FinancialMonteCarlo#72, D-007). #42 closed. `test/financialfft_example.jl` follows the
FinancialFFT calibration page again at `rtol = 1e-8` (FinancialFFT#102, 2026-11-26). 0.4.3 (2026-11-27): #33, the polish stops where its Jacobian leaves the domain
(`normal_equations_or_nothing`, 523e95b). 0.4.2 (2026-11-26): #37 point 1, the polish stops at the rounding floor
(three rejections with a predicted decrease below sqrt(eps) of the loss); compat FinancialFFT 0.10 (`CosMethod(ε)`). 0.4.1 (2026-11-26): compat FinancialFFT 0.8, 0.9
(`LewisMethod(ε)`, FinancialFFT#48). 0.4.0 (2026-11-26, LocalRegistry): #46,
`calibrate` warns when Optim stops at its iteration or time limit, `CalibratedData` keeps `Converged`,
`Iterations`, `LossCalls`.

AD backend combinations that fail in the benchmark (#41). Fixed: groups 1, 3a, 3b, 4 (FinancialFFT 0.6.3, c1e256c); 3c on branch `issue-41-3c`.
The status table is #41 comment 7059648077 (edited in place); open points and next steps are comment 7061673022.

## Active work

| Item | Branch | Issue | Next step |
|:--|:--|:--|:--|
| Default first stage: `LBFGS()` when the backend is not finite differences (measured in the #33 comment; the polish fix for a Jacobian outside the domain is released in 0.4.3) | — | #33 | decide (changes the defaults); the mixture (#27) needs an `f_calls_limit` or Nelder–Mead |
| Mooncake on the device, closed form: rule through `stateless_prices` (CUDA+Mooncake extension) | `issue-41-3c` | #41 group 3c | review; full suite, then merge; update the #41 comments |
| Mooncake 0.5.74: rule for `reduce(vcat)` removed (#1484), device Jacobian works (#1485, 3d) | `mooncake-0574` (local) | #41 groups 3b, 3d | time the Mooncake cases (bench A, host and device) against the rule: with the rule in `state/2026-11-29-mooncake-0574.md`; GPU tests; merge |
| Enzyme on the device (forward and reverse) | `master` | #41 group 5 | same assertion and warnings as Enzyme#4094 in both modes: comment there with the reverse case |
| Enzyme `parmsRemoved` | `master` | #41 group 2 | toy reproducer for Enzyme |
| Groups 6 and 7 | `master` | #41 | 7 waits for Enzyme#4108 (primal wrong too, comment 7167307470); 6: recheck once #4108 is fixed, meanwhile reduce it (batched reverse over a `ComplexF32` Cos sum) |
| Docs and Mooncake as inner `x` timing | `master` | #41 group 8 | re-time the Heston Enzyme `calibrate` cells (still ✗ in `docs/src/backends.md`), add a test, full bench rerun |

## Known issues

| Issue | Symptom | Workaround |
|:--|:--|:--|
| #41 group 7 | Enzyme in Float32 on Heston/Fourier: wrong primal inside the differentiated loss (EnzymeAD/Enzyme.jl#4108), `Inf` and a zero gradient | ForwardDiff, or Float64 |
| #27 | shifted lognormal mixture on DAX converges to a degenerate corner (α ≈ −234) | — (optimum is degenerate, cond ≈ 5e9) |

## Technical debt and enhancements

- #44 SLNM loss allocations: parametrization done; next a scalar-loop loss for `AnalyticMethod` on the host (EnzymeR 147 → 110 μs, Mooncake 481 → 120 μs measured).
- #37 linear convergence of the polish; #32 Halley steps: measured, not worth it (Newton/Halley 1.9–3.6× slower), proposed won't-fix.
- #33 derivative-based first stage instead of Nelder–Mead; #34 avoid the p×n matrix for one direction.
- #25 a strike grid per maturity; #19 move `AnalyticMethod` out;
  #9 maturities in parallel. #10 closed (2026-11-27): the settings table of `docs/src/backends.md` has the tolerance forms too; ε = 1e-6 meets
  4e-8 in volatility for every model, at 2-7 ms per loss spent choosing the sizes (#47 would choose them once); Variance
  Gamma is best with `CosMethod(1e-4)`.

## Working notes

Notes of an active initiative go next to this file as `state/YYYY-MM-DD-<topic>.md`; when it ends, what stays true
moves to `references/` or `references/decisions.md` and the note is deleted. The AD study of 2026-11-19/20 is already
in `references/autodiff.md`, `docs/src/backends.md` and `bench/results_2026-11-20.txt`.
