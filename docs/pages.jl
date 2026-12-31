# The figures of the guides, included by figures.jl after home.jl. The figures of results come from the variables of the @example
# blocks of their page; those of times from the measurements, run by hand on the author's PC (benchmark/CONTEXT.md).
using Dates, LinearAlgebra, TOML

# ---------- Tables of values as figures ----------

seconds_text(t) = t < 0.01 ? @sprintf("%.1f ms", 1e3t) : t < 1 ? @sprintf("%.0f ms", 1e3t) : t < 10 ? @sprintf("%.1f s", t) : @sprintf("%.0f s", t)

"Horizontal bars with their value at the end: no axis, one colour, or one for each bar."
function bars(theme, names, values; title, colors = theme.series[1], text_of = seconds_text, kwargs...)
    n = length(names)
    p = base_plot(theme; title, legend = false, grid = false, framestyle = :axes, xticks = false, xaxis = false, yticks = (1:n, names), yflip = true, ylims = (0.4, n + 0.6), xlims = (0, 1.3 * maximum(values)), tickfontsize = 10, kwargs...)
    bar!(p, 1:n, values; orientation = :horizontal, bar_width = 0.5, color = colors, linewidth = 0)
    for (i, x) in enumerate(values)
        annotate!(p, muladd(0.02, maximum(values), x), i, text(text_of(x), 10, theme.text, :left))
    end
    return p
end

"A value for each quote on the plane of the strikes and the maturities, blue below zero and amber above; blank where there is no quote."
function quote_map(theme, surface, values; title)
    strikes = sort(unique(reduce(vcat, surface.K)))
    cells = fill(NaN, length(surface.T), length(strikes))
    n = 0
    for (i, K) in enumerate(surface.K), k in K
        cells[i, searchsortedfirst(strikes, k)] = values[n += 1]
    end
    m = maximum(abs, values)
    p = base_plot(theme; title, xlabel = "strike", ylabel = "maturity", grid = false, framestyle = :box, colorbar = false, size = (760, 400))
    heatmap!(p, 1:length(strikes), 1:length(surface.T), cells; color = cgrad(collect(theme.diverging)), clims = (-m, m), xticks = (1:length(strikes), string.(round.(Int, strikes))), yticks = (1:length(surface.T), tenor.(surface.T)))
    for i in axes(cells, 1), j in axes(cells, 2)
        isnan(cells[i, j]) || annotate!(p, j, i, text(string(round(Int, cells[i, j])), 9, ink(theme, cells[i, j] / m)))
    end
    return p
end
# black or white, the one that reads on the colour of a cell, for a value between -1 and 1
function ink(theme, u)
    below, zero, above = theme.diverging
    red, green, blue = hex_rgb(mix(zero, u < 0 ? below : above, abs(u)))
    return muladd(0.3, red, muladd(0.59, green, 0.11 * blue)) > 125 ? "#10131c" : "#ffffff"
end
tenor(T) = T < 1 ? "$(round(Int, 12T)) months" : T == 1 ? "1 year" : isinteger(T) ? "$(Int(T)) years" : "$T years"

# ---------- Results ----------

const TUTORIAL = page_module("tutorial.md", "tutorial", :sensitivities)

let page = from_page(TUTORIAL, :und, :rate, :method, :surface, :vols, :nig, :heston, :sensitivities)
    (; und, surface, vols) = page
    offsets = cumsum([0; length.(surface.K)])
    shown = [findfirst(==(T), surface.T) for T in (0.25, 1.0, 4.0)]
    strikes = collect(range(extrema(reduce(vcat, surface.K))...; length = 100))
    lines = [Base.invokelatest(model_surface, page, result.model, strikes, surface.T[shown]) for result in (page.nig, page.heston)]
    save_themes("tutorial-smiles") do theme
        panels = map(enumerate(shown)) do (n, i)
            # the lines only where the maturity has quotes
            inside = first(surface.K[i]) .<= strikes .<= last(surface.K[i])
            p = base_plot(theme; title = tenor(surface.T[i]), legend = n == 1 ? :topright : false, ylims = (0.12, 0.30), yticks = (0.15:0.05:0.30, n == 1 ? ["15%", "20%", "25%", "30%"] : fill("", 4)), xlims = extrema(strikes) .+ (-400, 400), xticks = [10_000, 14_000, 18_000], xlabel = n == 2 ? "strike" : "", ylabel = n == 1 ? "implied volatility" : "")
            scatter!(p, surface.K[i], vols[(offsets[i]+1):offsets[i+1]]; color = theme.series[3], marker = MARKERS[1], markersize = 5, markerstrokecolor = theme.ring, markerstrokewidth = 1, label = "quotes")
            for (k, name) in enumerate(("NIG", "Heston"))
                plot!(p, strikes[inside], lines[k][n, inside]; color = theme.series[k], linewidth = 2, linestyle = (:solid, :dash)[k], label = name)
            end
            p
        end
        plot(panels...; layout = (1, 3), size = (860, 340), background_color = :transparent)
    end
    save_themes(theme -> quote_map(theme, surface, page.sensitivities; title = "Change of the price of the Asian option, for a change of one of each quote"), "tutorial-sensitivities")

    # the loss over two parameters of Heston, the others at the solution
    model = page.heston.model
    p = get_parameters(model)
    loss_at(κ, σ) = Base.invokelatest() do
        try
            moved = with_parameters(model, (; κ, σ))
            sum(abs2, implied_vols(und, page.rate, surface, pricer(moved, und, page.rate, page.method, surface)) .- vols) / 2
        catch e
            e isa DomainError || rethrow()
            NaN
        end
    end
    κs, σs = exp.(range(log(p.κ / 5), log(p.κ * 3); length = 36)), exp.(range(log(p.σ / 3), log(p.σ * 2); length = 36))
    L = [loss_at(κ, σ) for σ in σs, κ in κs]
    save_themes("landscape") do theme
        q = base_plot(theme; title = "Lines of equal loss for the Heston model, lower towards the solution", xlabel = "speed of mean reversion κ", ylabel = "volatility of the variance σ", xscale = :log10, yscale = :log10, xticks = ([2, 5, 10, 15], ["2", "5", "10", "15"]), yticks = ([0.5, 1, 2], ["0.5", "1", "2"]), framestyle = :box, legend = false, colorbar = false, grid = false)
        contour!(q, κs, σs, log10.(L); levels = 18, color = cgrad(collect(theme.ramp)), linewidth = 1.4)
        scatter!(q, [p.κ], [p.σ]; color = theme.series[3], markersize = 8, markerstrokecolor = theme.ring, markerstrokewidth = 1.5)
        annotate!(q, 1.07 * p.κ, p.σ, text("solution", 10, theme.text, :left))
        q
    end
end

let (; surface, sensitivities) = from_page(page_module("exotics.md", "exotics", :sensitivities), :surface, :sensitivities)
    save_themes(theme -> quote_map(theme, surface, sensitivities; title = "Change of the value of the position, for a change of one of each quote"), "exotics-position")
end

let (; F) = from_page(page_module("calibration.md", "calibration", :F), :F)
    names = ["σ", "σ₀", "κ", "ρ", "θ"]                      # the variables of default_parametrization, in its order
    weakest = F.V[:, end] .* sign(F.V[argmax(abs.(F.V[:, end])), end])
    save_themes("calibration-weakest") do theme
        colors = [k == length(F.S) ? theme.series[3] : theme.series[1] for k in eachindex(F.S)]
        a = bars(theme, ["first", "second", "third", "fourth", "last"], F.S; title = "Singular values", colors, text_of = x -> @sprintf("%.2g", x))
        b = base_plot(theme; title = "Weights in the last combination", legend = false, grid = false, framestyle = :axes, xaxis = false, xticks = false, yticks = (1:5, names), yflip = true, ylims = (0.4, 5.6), xlims = (-1.35, 1.35), tickfontsize = 10)
        bar!(b, 1:5, weakest; orientation = :horizontal, bar_width = 0.5, color = theme.series[3], linewidth = 0)
        vline!(b, [0]; color = theme.axis, linewidth = 1)
        for (i, w) in enumerate(weakest)
            annotate!(b, w + (w < 0 ? -0.05 : 0.05), i, text(@sprintf("%.2f", w), 10, theme.text, w < 0 ? :right : :left))
        end
        plot(a, b; layout = (1, 2), size = (760, 290), background_color = :transparent)
    end
end

# ---------- Times ----------

# The version that the measurements below were run with: change it with them
const MEASURED_VERSION = "0.8.0"
const BENCH = TOML.parsefile(joinpath(@__DIR__, "src", "assets", "benchmarks.toml"))
# the last result files of benchmark/backends, named by their date
const RESULTS = joinpath(@__DIR__, "..", "benchmark", "backends", "results")
const STAGES = last(sort(filter(endswith("-stages.txt"), readdir(RESULTS))))
const BACKENDS = last(sort(filter(name -> endswith(name, ".txt") && !endswith(name, "-stages.txt"), readdir(RESULTS))))
day(name) = Dates.format(Date(first(name, 10)), dateformat"d U yyyy")
laptop() = replace(BENCH["cpu"], r"\((R|TM)\)| CPU.*" => "")
measured_note(what, date) = HTML("<p class=\"fc-machine\">$what Measured with version $MEASURED_VERSION on $date, on a laptop ($(laptop())).</p>")
measured_on() = measured_note("DAX quotes of 22 August 2016.", day(BENCH["measured"]))
stages_measured_on() = measured_note("The left panel does not include the calibration. The right one is the first gradient of a calibrated model.", "$(day(STAGES)) and $(day(BACKENDS))")
backends_measured_on() = measured_note("Heston model, <code>NelderMead</code> optimizer. GPU: $(BENCH["scaling"]["device"]).", day(BACKENDS))

# the times in seconds of the lines of a result file that have all of `parts`: the first call and the next ones, the last measurement of each
const UNITS = Dict("ns" => 1e-9, "μs" => 1e-6, "ms" => 1e-3, "s" => 1.0)
function measured(file, parts, key)
    matching = filter(line -> startswith(line, "RES") && all(part -> occursin(part, line), parts) && occursin("| $key ", line), readlines(joinpath(RESULTS, file)))
    isempty(matching) && error("$file has no line with $parts and $key")
    value, unit = match(Regex("\\| $key ([\\d.]+) (\\S+)"), last(matching)).captures
    return parse(Float64, value) * UNITS[unit]
end

save_themes("methods-time") do theme
    rows = filter(row -> row["optimizer"] == "LBFGS", BENCH["optimizers"])
    bars(theme, [row["model"] for row in rows], [row["seconds"] for row in rows]; title = "Time of a calibration to 99 quotes", size = (760, 300), left_margin = 8Plots.mm)
end

save_themes("methods-accuracy") do theme
    # a tolerance is a float: CosMethod(1.0e-6), LewisMethod(0.0001)
    is_tolerance(method) = occursin(r"\([\d.]+(e-\d+)?\)$", method) && occursin(".", method)
    group(method) = is_tolerance(method) ? (startswith(method, "Cos") ? 1 : 2) : 3
    labels = ("CosMethod, a tolerance", "LewisMethod, a tolerance", "any method, a fixed size")
    colors = (theme.series[3], theme.series[1], theme.quiet)
    rows = BENCH["settings"]
    models = unique(row["model"] for row in rows)
    # below 1e-10 every setting is exact for a calibration
    error_of(row) = max(row["max_vol_error_start"], row["max_vol_error_optimum"])
    panels = map(enumerate(models)) do (n, model)
        p = base_plot(theme; title = model, xscale = :log10, yscale = :log10, xlims = (0.04, 40), ylims = (3e-11, 0.1), xticks = ([0.1, 1, 10], n > 3 ? ["0.1 ms", "1 ms", "10 ms"] : fill("", 3)), yticks = ([1e-10, 1e-7, 1e-4], n in (1, 4) ? ["≤ 1e-10", "1e-7", "1e-4"] : fill("", 3)), legend = false, left_margin = 2Plots.mm, bottom_margin = 1Plots.mm, framestyle = :box, xlabel = n == 5 ? "time of one evaluation of the loss" : "", ylabel = n in (1, 4) ? "error in volatility" : "")
        for k in (3, 2, 1)
            points = [(row["loss_ms"], max(error_of(row), 1e-10)) for row in rows if row["model"] == model && group(row["method"]) == k && isfinite(error_of(row)) && isfinite(row["loss_ms"])]
            scatter!(p, points; color = colors[k], marker = MARKERS[k], markersize = k == 3 ? 5 : 7, markerstrokecolor = theme.ring, markerstrokewidth = 1, label = labels[k])
        end
        p
    end
    legend = plot(; framestyle = :none, background_color = :transparent, legend = :top, legend_columns = 3, legendfontcolor = theme.text, legendfontsize = 10, foreground_color_legend = nothing, legend_background_color = :transparent, xlims = (0, 1), ylims = (0, 1))
    foreach(k -> scatter!(legend, [-1], [-1]; color = colors[k], marker = MARKERS[k], markersize = 6, markerstrokewidth = 0, label = labels[k]), 1:3)
    plot(legend, panels...; layout = @layout([a{0.08h}; grid(2, 3)]), size = (820, 520), background_color = :transparent)
end

save_themes("backends-time") do theme
    packages = [("ForwardDiff", "FD"), ("Enzyme", "EnzymeR"), ("Mooncake", "Mooncake")]
    stage = "chain, backend outside"
    value = measured(STAGES, ["| FD |", stage], "value")
    times = [measured(STAGES, ["| $id |", stage], "warm") for (_, id) in packages]
    first_calls = [measured(BACKENDS, ["heston | dax64 | C", "outer $id cond FD x FD y FD"], "first") for id in ("FD", "EnzymeR", "Mooncake", "Zygote")]
    a = bars(theme, ["one price"; first.(packages)], [value; times]; title = "One gradient, and one price", colors = [theme.quiet; fill(theme.series[1], 3)])
    b = bars(theme, ["ForwardDiff", "Enzyme", "Mooncake", "Zygote"], first_calls; title = "The first call")
    plot(a, b; layout = (1, 2), size = (820, 260), background_color = :transparent, left_margin = 6Plots.mm)
end

save_themes("gpu-time") do theme
    places = [("CPU, Float64", "host64"), ("CPU, Float32", "host32"), ("GPU, Float64", "dev64"), ("GPU, Float32", "dev32")]
    panels = map((("99 quotes", "heston", 99), ("1929 quotes", "big", 1929))) do (title, scenario, quotes)
        times = [measured(BACKENDS, ["$scenario | $place | B | nq $quotes ", "autodiff FD polish FD NM"], "run") for (_, place) in places]
        bars(theme, first.(places), times; title, colors = [t == minimum(times) ? theme.series[1] : theme.quiet for t in times])
    end
    plot(panels...; layout = (1, 2), size = (820, 260), background_color = :transparent, left_margin = 8Plots.mm)
end

# ---------- From 0.8 to 0.9 ----------

"Runs the code in the last column of the tables of a page, up to the block that calls this function, in the module of its blocks: a line that does not run stops the build."
function run_tables(page, example)
    above = first(split(read(joinpath(@__DIR__, "src", page), String), "DocumentationFigures.run_tables"))
    for row in eachmatch(r"^\| `.*\|\r?$"m, above), code in eachmatch(r"`([^`]+)`", split(row.match, '|')[end-1])
        Base.include_string(example, code.captures[1], page)
    end
    return nothing
end
