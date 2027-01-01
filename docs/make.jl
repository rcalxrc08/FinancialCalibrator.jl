using Documenter, FinancialCalibrator, FinancialMonteCarlo
# Documenter takes the logo and the favicon from the assets: etc/ holds the only copies, and git keeps no empty folder.
assets = mkpath(joinpath(@__DIR__, "src", "assets"))
for asset in ("logo.png", "favicon.ico")
    cp(joinpath(@__DIR__, "..", "etc", asset), joinpath(assets, asset), force = true)
end
# The figures are computed with the package, in a light and a dark variant (see figures.jl and assets/figures.css), in
# a module of their own; the hidden @example blocks of the pages call it for the dates of the measurements (pages.jl).
module DocumentationFigures
include(joinpath(@__DIR__, "figures.jl"))
end
makedocs(format = Documenter.HTML(prettyurls = get(ENV, "CI", nothing) == "true", canonical = "https://rcalxrc08.github.io/FinancialCalibrator.jl/", assets = ["assets/favicon.ico", "assets/figures.css", "assets/style.css", "assets/site.css", "assets/home.css", "assets/theme.js", "assets/page.js"], edit_link = "master", size_threshold = 400 * 1024), repo = Remotes.GitHub("rcalxrc08", "FinancialCalibrator.jl"), sitename = "FinancialCalibrator.jl", modules = [FinancialCalibrator], checkdocs = :exports, pages = [
    "Home" => "index.md",
    "Tutorial" => "tutorial.md",
    "Guides" => ["Prepare your quotes" => "quotes.md", "Choose a pricing method" => "methods.md", "Adjust the calibration" => "calibration.md", "Compute sensitivities" => "exotics.md", "Choose a differentiation package" => "backends.md", "Use Float32 or a GPU" => "gpu.md", "Move from 0.8 to 0.9" => "migration.md"],
    "Explanation" => ["The mathematics" => "mathematics.md"],
    "Reference" => ["API" => "api.md", "Similar packages" => "comparison.md", "References" => "references.md"],
])
# The pages that are gone: their addresses lead to the page that has the subject now.
for (old, new) in ("closed_form" => "https://rcalxrc08.github.io/FinancialClosedForms.jl/models/",)
    page = """<!DOCTYPE html><html lang="en"><meta charset="utf-8"><title>This page moved</title><link rel="canonical" href="$new"><meta http-equiv="refresh" content="0; url=$new"><p>This page moved to <a href="$new">$new</a>.</p></html>"""
    write(joinpath(mkpath(joinpath(@__DIR__, "build", old)), "index.html"), page)
end
