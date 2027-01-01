# Figures of the documentation, computed with the package at build time and saved as SVG in src/assets/figures, in a
# light and a dark variant: the stylesheet assets/figures.css shows the one of the theme of the reader.
using Plots
# GR draws without a display on the CI runner
ENV["GKSwstype"] = get(ENV, "GKSwstype", "100")
gr()

const FIGURES = mkpath(joinpath(@__DIR__, "src", "assets", "figures"))

# The palette of the figures, in the order of its use: blue, teal, amber; `quiet` for the marks that are context. The diverging
# pair is blue below zero and amber above. The light variants are darker steps of the same hues.
const THEMES = (light = (series = ["#2563d9", "#0a8a6f", "#b86e0b"], quiet = "#a7adb8", ring = "#ffffff", text = "#1f2328", muted = "#5b6470", axis = "#b9b4ab", grid = "#e6e3de", floor = "#f3f1ec", mesh = ["#dfe5f0", "#8fa9d6"], diverging = ["#2563d9", "#f1efeb", "#c47a12"], ramp = ["#9db8ec", "#2563d9", "#12306b"]), dark = (series = ["#4f8cff", "#00d4aa", "#ffb84d"], quiet = "#5a6684", ring = "#0b1020", text = "#f5f7fa", muted = "#a0aec0", axis = "#3a4466", grid = "#252d47", floor = "#151b2e", mesh = ["#1b2442", "#3d5596"], diverging = ["#4f8cff", "#1d2540", "#ffb84d"], ramp = ["#c3d6ff", "#4f8cff", "#2b4a8c"]))
# The second encoding of the series, for a reader who does not see the colours
const MARKERS = [:circle, :rect, :utriangle]

# 760 points wide, the column of the text: on a phone a figure scrolls inside its frame instead of getting too small to read (site.css)
function base_plot(theme; kwargs...)
    return plot(; size = (760, 430), background_color = :transparent, foreground_color_text = theme.muted, foreground_color_guide = theme.muted, foreground_color_axis = theme.axis, foreground_color_border = theme.axis, foreground_color_legend = nothing, legend_background_color = :transparent, legendfontcolor = theme.text, titlefontcolor = theme.text, gridcolor = theme.grid, gridalpha = 1, gridlinewidth = 1, framestyle = :axes, fontfamily = "sans-serif", titlefontsize = 11, guidefontsize = 10, tickfontsize = 9, legendfontsize = 10, titlelocation = :left, left_margin = 3Plots.mm, bottom_margin = 3Plots.mm, kwargs...)
end

function save_themes(draw, name)
    for (theme_name, theme) in pairs(THEMES)
        savefig(draw(theme), joinpath(FIGURES, "$name-$theme_name.svg"))
    end
end

# The @example blocks of a page, run in a module of their own up to the one that defines `last_name`, so that a figure
# shows the data of the page without a copy of its code. The bindings are newer than this function: they are read in
# the latest world.
function page_module(page_name, block_name, last_name)
    page = read(joinpath(@__DIR__, "src", page_name), String)
    # not the name of the block alone: a page may give it to a variable, and a module has its own name as a constant
    example = Module(Symbol(block_name, :_page))
    for block in eachmatch(Regex("```@example $block_name\\r?\\n(.*?)```", "s"), page)
        Base.include_string(example, block.captures[1])
        isdefined(example, last_name) && break
    end
    return example
end
"The variables `names` of a page, as a named tuple."
from_page(page, names...) = Base.invokelatest(() -> NamedTuple{names}(map(name -> getfield(page, name), names)))

# The picture of the home page
include(joinpath(@__DIR__, "home.jl"))
# The figures of the other pages
include(joinpath(@__DIR__, "pages.jl"))
