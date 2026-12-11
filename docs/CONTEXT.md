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
- GR is capped at 0.73.27 in `Project.toml`: from 0.73.28 (0.73.29 included), once a process has drawn a few
  figures, GR draws new colours with its colormap's (purple, grey) instead of the theme's
  ([sciapp/gr#210](https://github.com/sciapp/gr/issues/210), closed as fixed in 0.73.29, which still does it;
  checked 2026-12-11). Remove the cap when a GR release draws `docs/figures.jl` in the theme colours.

## Outputs

`julia --project=docs docs/make.jl` builds `docs/build`; `DeployPage.yml` publishes it.
