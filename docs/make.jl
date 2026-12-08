using Documenter, FinancialCalibrator, FinancialMonteCarlo, FinancialClosedForms
# Documenter takes the logo and the favicon from the assets: etc/ holds the only copies, and git keeps no empty folder.
assets = mkpath(joinpath(@__DIR__, "src", "assets"))
for asset in ("logo.png", "favicon.ico")
    cp(joinpath(@__DIR__, "..", "etc", asset), joinpath(assets, asset), force = true)
end
# The figures are computed with the package, in a light and a dark variant (see figures.jl and assets/figures.css), in
# a module of their own; the hidden @example blocks of index.md call it for the numbers of the home page (home.jl).
module DocumentationFigures
include(joinpath(@__DIR__, "figures.jl"))
end
# The checks with Symbolics (formulas.jl, called by the @eval blocks of the pages), in a module of their own too.
module DocumentationFormulas
include(joinpath(@__DIR__, "formulas.jl"))
end
makedocs(format = Documenter.HTML(prettyurls = get(ENV, "CI", nothing) == "true", canonical = "https://rcalxrc08.github.io/FinancialCalibrator.jl/", assets = ["assets/favicon.ico", "assets/figures.css", "assets/style.css", "assets/site.css", "assets/home.css", "assets/dark.js"], edit_link = "master", size_threshold = 400 * 1024), repo = Remotes.GitHub("rcalxrc08", "FinancialCalibrator.jl"), sitename = "FinancialCalibrator.jl", modules = [FinancialCalibrator, FinancialClosedForms], checkdocs = :exports, pages = ["Home" => "index.md", "Guides" => ["Calibration" => "calibration.md", "Methods, backends and arrays" => "backends.md", "Closed forms" => "closed_form.md", "Sensitivities of exotics" => "exotics.md"], "Reference" => ["API" => "api.md", "References" => "references.md"]])
