# Documentation

## Inputs

| Load | Why |
|:--|:--|
| `make.jl`, `figures.jl`, `home.jl`, `pages.jl` | build, figures at build time, home page, page figures |
| `formulas.jl` | the Dupire check of `closed_form.md`: the mixture closed form traced with Symbolics, differentiated exactly and compared with FinancialMonteCarlo's `lnm_local_variance` (asserted at build time) |
| `src/*.md` | the pages; `backends.md` holds the AD table |
| `references/docs_design.md` | the design system shared with the other packages |

## Process

Benchmarks are not timed at build time: `benchmarks.jl` is run by hand and writes `src/assets/benchmarks.toml` (method
settings at the start and at the optimum of each model, the tolerance forms `CosMethod(ε)` and `LewisMethod(ε)` included, #10; it needs FinancialFFT 0.10.1; optimizers with the recommended method; engines; scaling).
Measured numbers say on which machine they were taken. The "Which backend" tables of `backends.md` come from
`bench/` (its own contract).
- `make.jl` sets `canonical = "https://rcalxrc08.github.io/FinancialCalibrator.jl/"` in `Documenter.HTML`, so search engines index one copy of each page; change it with the deployment.

## Outputs

`julia --project=docs docs/make.jl` builds `docs/build`; `DeployPage.yml` publishes it.
