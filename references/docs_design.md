# Documentation design

_The Documenter site: who reads it, what each page is for, how it looks._ (Layer 3 reference: stable facts, loaded only when a stage CONTEXT.md lists it.)

## The reader

A quant or a Julia programmer with quotes of European options, a model to fit, and a contract to price and hedge. In the first minute they want to know what the package does, whether it is for them and how to start.

What the package does and similar ones do not, in the order the pages show it, each with code and its result:

1. The calibration is a differentiable function of the quotes: one gradient goes from an exotic to every quote, by the package of the reader's choice, without a rule of their own.
2. The derivatives are exact at the solution, by the implicit function theorem: they agree with a new calibration, and no optimizer is differentiated.
3. The model and the pricing method are arguments of one function, `calibrate`, with those of `pricer`.
4. The spot, the dividends and the rates go the same way, and so do second derivatives with ForwardDiff.

## The pages

One job for each page ([Diataxis](https://diataxis.fr)): a tutorial, how-to guides, an explanation, a reference. `make.jl` has their order.

| Page | The question it answers |
|:--|:--|
| `index.md` | What is it, and is it for me? |
| `tutorial.md` | How do I go from quotes to the risk of an exotic? |
| `quotes.md` | How do I give it my quotes? |
| `methods.md` | Which pricing method? |
| `calibration.md` | How do I check and adjust a calibration? |
| `exotics.md` | How do I compute sensitivities, and when are they wrong? |
| `backends.md` | Which differentiation package? |
| `gpu.md` | `Float32` or a GPU? |
| `migration.md` | What replaces a name of version 0.8? |
| `mathematics.md` | Why does it work? All the mathematics is here, linked from where it is used |
| `api.md`, `comparison.md`, `references.md` | Reference |

- The advice on the chunks of ForwardDiff is in `backends.md` alone (#136).
- `comparison.md` has the similar packages; `README.md` links to it.
- An address never disappears: `make.jl` writes a page that leads to the new place.

## Rules for the content

- The answer first, then the reason. A title says what the reader does.
- Plain English for readers who are not native speakers: short sentences, active voice, `you`. No superlatives, no marketing words.
- A detail that does not change what the reader does goes away: internal names, single timings, history of versions.
- A table only where the reader looks something up: one question, two or three columns, one unit in each column, plain headers. A comparison of numbers is a chart; a choice is a list with the case first.
- No result is typed. It comes from an `@example` block, or from the measurements: `docs/src/assets/benchmarks.toml` and the last files of `benchmark/backends/results/`. The text says what the numbers mean, so that new ones need no new text.
- Every `@example` block runs in the build. A `julia` block is code for a package that is not in `docs/Project.toml` (Zygote, Mooncake, Enzyme, CUDA, FinancialClosedForms): run it by hand after a change of the API.
- An example uses one model, but no rule is written for one model where any works. NIG leads: its simulation has the prices and the derivatives of its Fourier prices. Heston at the DAX parameters needs many more time steps than an example can take.

## Rules for the look

- The palette is Dark Quant (`assets/style.css`), light and dark; the theme of the system, unless the reader picks one (`theme.js`). The logo and the favicon come from `etc/`.
- The first paragraph after a title is the summary of the page, larger. No label above a title, no capitals, no arrows after links.
- Text at about 75 characters a line (`--fc-measure`); code, tables, figures and formulas across the column (`--fc-column`). Code on the pages at most 90 characters a line, on the home page 62.
- One colour for links, underlined in the text; inline code without colour.
- The home page has one picture, of the result of the code next to it: the calibrated surface with a dot at each quote, coloured and sized by the sensitivity of the exotic. It is the only decorated element of the site.
- A figure has one message, in its title. Blue, teal, amber in this order; grey for context; blue below zero and amber above. Values at the ends of the bars. Text in the colours of the text, never of the data.
- On a phone a figure and a table of numbers scroll inside their frame, never the page. A table of code (`migration.md`) stacks its columns.

## How it is built

- `figures.jl` (themes, `page_module`), `home.jl` (the picture of the home page, an SVG written by hand) and `pages.jl` (the other figures) draw from the variables of the `@example` blocks, run in a module of their own, in a light and a dark variant. `figures.css` shows the one of the theme.
- `run_tables` in `pages.jl` runs the new calls of `migration.md` at build time.
- Benchmarks are not timed at build time: `benchmark/home_page.jl` and `benchmark/backends/` are run by hand. `MEASURED_VERSION` in `pages.jl` is the version they were run with.
- `style.css`, `site.css`, `home.css`, `figures.css`, `theme.js` and `page.js` are identical in the docs of all the rcalxrc08 packages: edit them together.
- Local preview: `CI=true julia --project=docs docs/make.jl`, then serve `docs/build` over HTTP. `.github/workflows/DeployPage.yml` builds the site, on a pull request too (artifact `docs-preview`), and publishes `master`.
