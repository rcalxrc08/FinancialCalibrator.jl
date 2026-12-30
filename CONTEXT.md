# CONTEXT.md: task routing (Layer 1)

Find the task, open the contract it points to, and load only the inputs listed there.

| Task | Contract |
|:--|:--|
| New data source, a change in parsing, dates, the CBOE chain, `adapter`, `reliable_quotes`, `implied_vols` | `src/01_market_data/CONTEXT.md` |
| A closed form for a model, the pricing plan of the loss, the GPU mode of a method | `src/02_pricing/CONTEXT.md` |
| The volatility errors and the `loss`, a parametrization, the default backend, the constants for differentiation | `src/03_loss/CONTEXT.md` |
| `calibrate`, `CalibrationSettings`, `CalibrationResult`, the optimizer, the polish | `src/04_calibration/CONTEXT.md` |
| The derivatives of `calibrate`: the implicit function, `solution_variables`, the AD backends inside | `src/05_sensitivities/CONTEXT.md` |
| Rules for Enzyme, Mooncake, CUDA | `ext/CONTEXT.md` |
| Adding or running tests, CI | `test/CONTEXT.md` |
| Documentation pages, figures, benchmarks | `docs/CONTEXT.md` |
| Benchmarks: the suite of the pull requests, every backend combination, the home page | `benchmark/CONTEXT.md` |
| The logo and the favicon | `etc/CONTEXT.md` |
| Releases, compat, formatting | `references/workflows.md` |
| What is being worked on, open issues by priority, known problems | `state/STATUS.md` |
| Whether a change fits the package's goals; why a rule or structure exists | `references/mission.md`, `references/decisions.md` |

Shared references (Layer 3), each loaded only when a contract lists it: `public_api.md` (the user-facing functions and
data flow), `conventions.md`, `autodiff.md`, `dependencies.md`, `workflows.md`, `testing.md`, and one per stage:
`market_data.md`, `pricing.md`, `loss.md`, `optimization.md`, `sensitivities.md`; `docs_design.md` for the site.

The stages communicate through Julia values, not files: 01 returns the arguments of `calibrate`, `(; und, rate, surface, vols, dates)`, and turns them into the internal
`QuotedMarket`; 02 gives the plan that prices a surface; 03 builds `loss_cache` and evaluates `quote_errors`/`loss`; 04 runs the calibration on plain numbers and returns the
solution, a `Calibration`, internal; 05 gives that solution its derivatives, and `calibrate` returns the model.
