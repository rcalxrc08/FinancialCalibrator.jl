# CLAUDE.md

FinancialCalibrator.jl calibrates option pricing models (Lévy processes, Heston, shifted lognormal mixture, ...) to an
implied volatility surface by one function, `calibrate(model, und, rate, method, surface, vols, settings)`, differentiable in the quotes and the
market (implicit function theorem). Pricing is delegated to FinancialMonteCarlo's `pricer(model, zero_rate, method, payoff)` and to whatever
method package the user loads (FinancialFFT, VibratoMonteCarlo); the optimizer is Optim. Goals, success criteria and
non-goals: `references/mission.md`; why things are the way they are: `references/decisions.md`.

This workspace follows the Interpretable Context Methodology (layered context, arXiv:2603.16021): load only what the
task needs.

| Layer | Where | What |
|:--|:--|:--|
| 0 | this file | identity, map, rules that hold everywhere |
| 1 | `CONTEXT.md` | which stage or folder a task belongs to, shared references |
| 2 | `src/0N_*/CONTEXT.md`, `ext/`, `test/`, `docs/`, `benchmark/`, `etc/` | a contract per stage: inputs to read, process, outputs, runtime checks |
| 3 | `references/*.md` | stable facts, decisions and measurements, loaded when a contract lists them |
| 4 | `state/STATUS.md` | what is in flight: current focus, open issues by priority, known problems |

Startup: read `state/STATUS.md`, then route the task through `CONTEXT.md`. Runtime truth comes from a Kaimon session
for this project (`kaimon.toml` pins the Julia); each contract's Verify table lists the checks to run after a change.

Map: `src/FinancialCalibrator.jl` includes the stages in order, `01_market_data` → `02_pricing` → `03_loss` →
`04_calibration` → `05_sensitivities`; `ext/` holds the extensions (CUDA, Enzyme, ForwardDiff, Mooncake, Reactant); `test/` the suite;
`docs/` the Documenter site; `data/json/` the sample market data (DAX 22 Aug 2016); `etc/` the logo and its script; `benchmark/` the suite compared on every pull request, and the benchmarks of the docs, run by hand.

Rules for every change (details in `references/conventions.md` and `references/autodiff.md`):

- The arguments of `calibrate` are those of `pricer` and the quotes (#129): spot and dividends live in the `Underlying`, the zero rate is an argument, the options a
  `EuropeanOptionSurface` with their call flags, the quotes a plain array. No market type of our own in the public functions.
- Generic floating point type: no `::Float64` nor Float64 literals on the pricing path; `Float32` must work.
- Branches on the differentiated path are allowed (Zygote ≥ 0.7.19, D-006); as a select, `Bool *` or weights rather than
  `ifelse` on a scalar flag; validations are named functions marked `ChainRulesCore.@non_differentiable`, called
  directly (no `@ignore_derivatives` closure, #43).
- No package that differentiates is a hard dependency (`references/dependencies.md`).
- Reuse the author's packages (FinancialMonteCarlo, FinancialToolbox's `blsprice`/`blsimpv`, FinancialFFT,
  PatternVectors for quadrature weights) and established libraries; `@muladd` for every `a * b + c`.
- Format with the repo's `.JuliaFormatter.toml`; update the CONTEXT.md, references and `state/STATUS.md` touched by a
  change in the same commit (a new rule also gets an entry in `references/decisions.md`); commit messages end with the
  session's `Co-Authored-By` line.
- `CITATION.cff` carries the citation metadata (GitHub "Cite this repository", Zenodo): bump its `version` with
  `Project.toml` on every release.
