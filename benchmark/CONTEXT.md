# Benchmarks

The suite that AirspeedVelocity.jl compares on every pull request (D-026), and the two benchmarks of the docs, run by hand.

## Inputs

| Load | Why |
|:--|:--|
| `benchmarks.jl` | `SUITE[model][task]`: whole calibrations on DAX, the loss and its gradients (ForwardDiff, Mooncake), the sensitivities (ForwardDiff, Zygote), for four models each on its method |
| `Project.toml` | the environment of the suite, without CUDA nor Enzyme: every pull request installs it |
| `home_page.jl` | writes `docs/src/assets/benchmarks.toml`: method settings, optimizers, pricing engines, scaling with the strikes on the host and the device (home page and `docs/src/backends.md`) |
| `backends/bench.jl` | every AD backend: one case per process, with its scenario, arrays, part (A loss/Jacobian, B `calibrate`, C gradient of `calibrated_parameters`, J its Jacobian) and backends, from its header |
| `backends/run_all.sh` | the list of cases of every table of `docs/src/backends.md`, each in a fresh process with a 3000 s timeout; skips cases whose log already has a result |
| `backends/Project.toml` | the environment of `backends/bench.jl` and of `home_page.jl`, with CUDA and every backend |
| `backends/results/2026-11-20.txt` | the last full run (laptop i7-8550U, NVIDIA MX150, CUDA 6.5.1, Enzyme 0.13.221, FinancialMonteCarlo 0.9) |
| `backends/results/2026-12-01.txt` | the A/B of #49 (0.4.5 against 0.4.6) on the C and J cases, and the arrays table (FinancialMonteCarlo 0.10, FinancialFFT 0.10.3); scenario `vg15` is the 15-quote table of the docs |
| `backends/results/2026-12-02.txt` | `Float32` against `Float64` (host and device) with FinancialFFT 0.10.4 (no subnormals, FinancialFFT#96): every scenario, parts A, B, C, J; the source of the arrays table of `docs/src/backends.md`. The `first` time of a C or J case in `host64` excludes the compilation (the `Float64` reference compiles the same code first) |
| `backends/results/2026-12-10.txt` | the full run of 2026-12-09/10 (Julia 1.13.4, CUDA 6.6.0, ImplicitDifferentiation 0.9.5, FinancialFFT 0.10.5, FinancialMonteCarlo 0.10.4), the source of the tables of `docs/src/backends.md` until 2026-12-12; the ForwardDiff outer cases (C and J) rerun on 2026-12-10 through `calibrated_parameters_function` with the default chunk, and `heston host64 A FD` rerun (the first was 11 ms, twice 7 ms after) |
| `backends/results/2026-12-12.txt` | the full run of 2026-12-12 (301 cases, about 10 hours; FinancialCalibrator with #61 and the strict check, FinancialToolbox 0.8.7, FinancialClosedForms 0.1.4, FinancialFFT 0.10.5, FinancialMonteCarlo 0.10.4, Enzyme 0.13.221, Zygote 0.7.22, Mooncake 0.5.74, CUDA 6.6.0, ImplicitDifferentiation 0.9.5), the source of the tables of `docs/src/backends.md` until 2026-12-19; no case fails that passed on 2026-12-10, and the Enzyme inner backends on the mixture no longer ask for runtime activity. Rerun twice the same evening: `heston dax64 C FD FD FD FD` (763 ms in the run, 604 and 610 ms after: the table has 0.60 s) and `heston host32 B FD FD LBFGS` (825, 826 and 815 ms: reproducible, against 495 ms on 2026-12-10; HagerZhang's path in Float32 follows FinancialToolbox's last bits, 77 loss calls with 0.8.3 and 154 with 0.8.7, #52); `heston host32 A Mooncake` (loss gradient 25.7 ms in the run, 11.8 and 11.2 ms after, 12.6 ms on 2026-12-10) and `heston dev64 A Zygote` (loss gradient 88.9 ms, Jacobian 6.2 s and a 228 s first call in the run; 40.0 and 40.4 ms, 3.1 and 3.0 s, 74-76 s after): a slow stretch of the machine, not a regression |
| `backends/results/2026-12-19.txt` | the full run of 2026-12-19 (301 cases, 10.5 hours; FinancialCalibrator 0.6.2, FinancialToolbox 0.8.9, FinancialFFT 0.11.0, FinancialMonteCarlo 0.12.0, FinancialClosedForms 0.1.5, Enzyme 0.13.225, Zygote 0.7.22, Mooncake 0.5.75, CUDA 6.6.0, ImplicitDifferentiation 0.9.5), the source of every table of `docs/src/backends.md` but the `vg15` one until 2026-12-24. The 15 cases 1.2 times or more slower than on 2026-12-12 were run again in fresh processes (their first logs kept as `logs/*.log.first`); the file keeps the last result of each case. Every slowdown was a slow stretch of the machine (e.g. the mixture's ForwardDiff loss gradient 118 μs in the run, 71-72 μs three times after) but ForwardDiff's loss gradient of Heston (8.4 and 9.5 ms against 5.7 and 6.0), FinancialCalibrator.jl#85. No case fails that passed on 2026-12-12; Enzyme reverse on Heston in `Float32` passes now (Enzyme 0.13.222) |
| `backends/results/2026-12-24.txt` | the full run of 2026-12-24 (313 cases, 13 hours; FinancialCalibrator 0.7.1, FinancialToolbox 0.8.11, FinancialFFT 0.11.5, FinancialMonteCarlo 0.12.3, FinancialClosedForms 0.1.6, Enzyme 0.13.229, Zygote 0.7.23, Mooncake 0.5.80, CUDA 6.6.0, ImplicitDifferentiation 0.9.5), the source of every table of `docs/src/backends.md`, the `vg15` one included. The 34 cases 1.2 times or more slower than on 2026-12-19 were run again in fresh processes, and the file keeps the faster run of each line. Median run time 0.93 of that of 2026-12-19. The 18 `FAIL` lines are those of 2026-12-19 (#41). `big host32 C Zygote` and `big host32 J Zygote` stopped with a `DomainError` in 0.7.1 (#98): their lines come from the fix (7585263). Still slower after the second run: C and J on the device (1.2 to 1.5 times). In the quotes alone, with the same FinancialFFT 0.11.5, 0.7.1 takes 1.2 to 1.26 times as long as 0.6.2 there (mixture, `Float64`: Jacobian with Zygote 543 and 574 → 677 and 723 ms, gradient with Mooncake 351 and 368 → 426 and 436 ms), because ForwardDiff for `x` takes 127 inputs in 11 chunks instead of 108 in 9, about 25 ms each; the columns of B for the spot, the dividends and the rates take 8 ms. With Zygote for `x` the gradient takes 149 and 163 ms (0.6.2: 129 and 204 ms); the `loss` gradients and the `vol_errors` Jacobians are the same in the two versions, so their changes are not of this package (rcalxrc08/FinancialFFT.jl#160) |
| the results before 2026-12-22 | C and J differentiate in the quotes only; since #75 in every market input (`market_inputs`), one calibration included in each timing as before |
| `references/autodiff.md` | which backend differentiates what, and the known failures |

## Process

- **On a pull request** (`.github/workflows/Benchmark.yml`, the same file in every package of the author) AirspeedVelocity runs the suite of the branch
  on master and on the branch, one process each, and keeps one comment. The ratio is master over the branch: above one, the branch is faster. Against any other version, by hand:
  `gh workflow run Benchmark.yml --ref <branch> -f base=v0.7.1`, tables in the summary of the job.
- **A ratio beyond 20%** is measured again before it is believed: a version is one process on a shared runner, and processes differ by up to a third on
  the same code (rcalxrc08/FinancialFFT.jl#162). A wide ± is noise by itself (2.01 ± 2.7 on the same code, FinancialClosedForms.jl#13). Locally `ab_bench.py` of the kaimon-workflow tools runs the same suite, or a part of it, on
  two versions in alternating fresh processes.
- On a breaking release keep the previous version in the package's own `[compat]` of `Project.toml` here: AirspeedVelocity installs both versions in it.
- **The backends:** by hand on an idle machine, never in CI: `cd benchmark/backends && julia --project=. -e 'using Pkg; Pkg.instantiate()' && ./run_all.sh` (Git Bash on
  Windows). It takes 10 to 13 hours (301 cases on 2026-12-12, 313 on 2026-12-24). `results.txt` and `logs/` are ignored by git; copy a full
  run to `backends/results/<date>.txt`. Compare run times only: the first call is compilation. A case that fails is a line with `FAIL`, explained in
  FinancialCalibrator.jl#41.
- **The home page:** `julia --project=benchmark/backends benchmark/home_page.jl`, on an idle machine too.

## Outputs

The comment of the pull request. The tables of `docs/src/backends.md` ("Which backend") come from the results file of the backends, those of the home page from
`docs/src/assets/benchmarks.toml`: update the pages with the files.
