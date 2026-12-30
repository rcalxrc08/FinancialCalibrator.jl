# Documentation

## Inputs

| Load | Why |
|:--|:--|
| `make.jl`, `figures.jl`, `home.jl`, `pages.jl` | build, figures at build time, home page, page figures |
| `src/*.md` | the pages; `backends.md` holds the AD table |
| `references/docs_design.md` | the design system shared with the other packages |

## Process

- `comparison.md` (Similar packages) summarizes #65 and #66 (which packages differentiate the calibration; Heston on DAX against
  QuantLibAAD): update the table and the numbers from those issues, with their caveats.
Benchmarks are not timed at build time: `benchmark/home_page.jl` is run by hand and writes `src/assets/benchmarks.toml` (method
settings at the start and at the optimum of each model, the tolerance forms `CosMethod(ε)` and `LewisMethod(ε)` included, #10; recommended: `CosMethod(1e-6)`, `CosMethod(1e-4)` for Variance Gamma; optimizers with the recommended method; engines; scaling).
Measured numbers say on which machine they were taken. The tables of `backends.md` come from
`benchmark/` (its own contract).
- `make.jl` sets `canonical = "https://rcalxrc08.github.io/FinancialCalibrator.jl/"` in `Documenter.HTML`, so search engines index one copy of each page; change it with the deployment.
- GR excludes 0.73.28 and 0.73.29 in `Project.toml` (`"0.73 - 0.73.27, 0.73.30"`): once a process has drawn a few
  figures, those two releases draw new colours with GR's colormap (purple, grey) instead of the theme's
  ([sciapp/gr#210](https://github.com/sciapp/gr/issues/210)). 0.73.30 draws like 0.73.27 (checked 2026-12-13 on the
  seven docs builds against the sites built with 0.73.27: the same colours on every page, but for the shades of
  FinancialMonteCarlo's hero gradient, within 10/255). Both stop drawing new colours after about 900 distinct colours
  in one process; the figures the docs draw with GR stay well below.

- The backends page is measured by hand and its code in `julia` blocks is not run by the build (Zygote, Mooncake, Enzyme and CUDA are not in `docs/Project.toml`): run it by hand after a change of the
  API. The derivatives that the build runs are ForwardDiff's.
- `migration.md` (From 0.8 to 0.9) has a line for every name of 0.8. The build runs the code in the last column of its tables (`run_tables` in `pages.jl`), in the module of the blocks of the page.
- `modules` is this package alone: the API page documents what it defines. The names of other packages (`AnalyticMethod` of
  FinancialClosedForms) are links to their sites, never `@docs` blocks or `@ref`.

## Outputs

`julia --project=docs docs/make.jl` builds `docs/build`; `DeployPage.yml` publishes it.
