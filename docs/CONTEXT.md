# Documentation

## Inputs

| Load | Why |
|:--|:--|
| `make.jl`, `figures.jl`, `home.jl`, `pages.jl` | build and order of the pages; themes and helpers of the figures; the picture of the home page; the other figures and the times |
| `src/*.md` | the pages: `docs_design.md` says what each is for |
| `references/docs_design.md` | the reader, the pages, the rules for the content and the look |

## Process

- Read the rules of `references/docs_design.md` before you write a page: one job for each page, the answer first, no result typed.
- The times are measured by hand. `benchmark/home_page.jl` writes `src/assets/benchmarks.toml` (times and accuracy of the methods on `methods.md`); the charts of `backends.md` and `gpu.md` read the last files of
  `benchmark/backends/results/`. After new measurements change `MEASURED_VERSION` in `pages.jl`, build, and check that the sentences next to the charts still hold.
- The build runs the `@example` blocks. The `julia` blocks need packages that are not in `docs/Project.toml` (Zygote, Mooncake, Enzyme, CUDA, FinancialClosedForms): run them by hand after a change of the API.
- `migration.md` has a line for every name of 0.8. The build runs the code in the last column of its tables (`run_tables` in `pages.jl`), in the module of the blocks of the page.
- `comparison.md` summarizes #65: update it from the issue, with its date.
- `modules` is this package alone: the API page documents what it defines. The names of other packages are links to their sites, never `@docs` blocks or `@ref`.
- `make.jl` sets `canonical`, so search engines index one copy of each page: change it with the deployment. A page that disappears gets a line in the list of moved addresses there.
- GR excludes 0.73.28 and 0.73.29 in `Project.toml`: they draw new colours with GR's colormap after a few figures ([sciapp/gr#210](https://github.com/sciapp/gr/issues/210)).

## Outputs

`julia --project=docs docs/make.jl` builds `docs/build`; `DeployPage.yml` publishes it.
