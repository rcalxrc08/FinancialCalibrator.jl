# Documentation design

_The Documenter site: design system, figures, home page, benchmarks._ (Layer 3 reference: stable facts, loaded only when a stage CONTEXT.md lists it.)

The documentation is Documenter.jl: hero on `index.md`, figures computed at build time by `docs/figures.jl` in a light and a dark variant (the dark one in the Dark Quant colours), from the `@example`
blocks of the pages run in a module of their own.

- The design is shared by the docs of all the rcalxrc08 packages (identical copies, edit them together): `assets/style.css` (Dark Quant palette of rcalxrc08.github.io), `theme.js` (the theme of the system, unless the reader picks one), `figures.css`,
  `site.css`, `home.css` (the landing page) and `page.js`, which lists the sections of a page on the right of a wide screen. Its rules (2026-12-28):
    - text at about 75 characters a line (`--fc-measure`), code, tables, figures and formulas across the column (`--fc-column`): lines of code up to about 90 characters, or they scroll;
    - one colour for links, underlined in the text; inline code without colour; no numbers, chips or strips of links by hand;
    - table headers as they are written, never in capitals (ε, σ); a table first where the reader chooses;
    - statements as `!!! theorem "…"` or `!!! definition "…"`, a long proof or a long table as `!!! details "…"`;
    - the home page: what it is, how to start, the mathematics in short, then the rest.
- The sidebar groups the pages into Guides and Reference with short names (`make.jl`). `backends.md` starts from the recommendation: keep the defaults. One table compares `autodiff`, with the default polish; the reasons and the
  long tables are folded.
- The closed forms are the subject of FinancialClosedForms.jl: the page `closed_form.md` and its Dupire check moved there (2026-12-28), and its address leads there (`make.jl`).
- The guides get their key numbers from hidden `@example` blocks calling `Main.DocumentationFigures` (`calibration_tiles`, `exotic_tiles`, `engine_table`, `settings_table`) and their extra figures (singular values, ∂p*/∂v) from
  `docs/pages.jl`; `page_module` skips those callback blocks.
- `migration.md`, From 0.8 to 0.9, has every old name next to the new call; `run_tables` in `docs/pages.jl` runs the new calls at build time.
- `comparison.md` (ORE, DAL, finmath-lib, QuantLibAAD, stochastic-rs, Hedgehog.jl; surveyed 2026-11-15, features only, no quality or speed claims) has the text of "Similar packages" in `README.md`: edit both together.
- The home page (`index.md`, sidebar name "Home") is raw HTML sections styled by `home.css` (scoped with `.content:has(.fc-hero)`, `fc-` classes; the hero opens a `<div>` in one `@raw html` block and closes it in the next, around
  the Markdown `#` title), figures and numbers from `docs/home.jl` (included by `figures.jl`): a Heston calibration to DAX drawn as a perspective SVG (`surface_svg`, hand written, painter's algorithm), smiles, residuals, ∂p*/∂v
  heatmaps, a loss landscape (shown full width one at a time, behind tabs made of radio buttons and CSS, no script), and the benchmark charts. The stat tiles and the engines table are `HTML` returned by hidden `@example` blocks.
- Benchmarks are **not** timed at build time: `benchmark/home_page.jl` is run by hand on the laptop (i7-8550U, MX150) and writes `docs/src/assets/benchmarks.toml`, which the build reads; the AD chart is the table of `backends.md`
  (`AD_TABLE` in `home.jl`). The palette is blue, teal, amber, cyan, green (`VIZ` in `home.jl`, `THEMES` in `figures.jl`), darker steps in the light theme. `figures.css` hides the other theme's figure with `.content img[...]`
  selectors (the themes' `.content figure img` rule otherwise showed both).
- Local preview with pretty URLs: `CI=true julia --project=docs docs/make.jl`, then serve `docs/build` over HTTP. `.github/workflows/DeployPage.yml` builds the site, on a pull request too (artifact `docs-preview`), and publishes `master` with
  `actions/deploy-pages` (the Pages source of the repository must be "GitHub Actions").
- The logo and favicon are drawn by `etc/logo.jl` (Luxor, run in a temporary environment): a bird whose wings are a Heston vol surface, a smile fitted to quotes, loss level sets with the Levenberg–Marquardt path; `docs/make.jl`
  copies them into the assets.
