# The figures and the numbers of the home page, included by figures.jl (so THEMES, MARKERS, base_plot and save_themes
# are in scope). Everything drawn here comes from the package: a Heston model calibrated to the bundled DAX surface,
# the implicit derivatives of that calibration, and the benchmarks measured by benchmark/home_page.jl
# (src/assets/benchmarks.toml). The HTML fragments (stat tiles, benchmark cards) are returned by functions that the
# hidden @example blocks of index.md call.
using FinancialCalibrator, FinancialMonteCarlo, FinancialFFT, FinancialToolbox, ForwardDiff, Dates, Printf, TOML

# The visualisation palette of the site: categorical slots in fixed order (blue, teal, amber, cyan, green), a
# sequential ramp for magnitudes (volatility, loss) and a diverging pair (blue below zero, amber above) around the
# surface colour. The light variants are darker steps of the same hues.
const VIZ = (dark = (series = ["#4f8cff", "#00d4aa", "#ffb84d", "#38cfff", "#7ee787"], ramp = ["#22346b", "#4f8cff", "#38cfff", "#00d4aa", "#7ee787", "#ffb84d"], diverging = ["#4f8cff", "#151b2e", "#ffb84d"], marker = "#ffb84d", ring = "#0b1020", text = "#f5f7fa", muted = "#a0aec0", axis = "#3a4466", grid = "#252d47", floor = "#151b2e"), light = (series = ["#2563d9", "#0a8a6f", "#b86e0b", "#0b7fb3", "#2f8a3c"], ramp = ["#c7d6f5", "#4f8cff", "#1ea6d4", "#00a585", "#4db55c", "#e8962a"], diverging = ["#2563d9", "#f7f6f3", "#c47a12"], marker = "#b86e0b", ring = "#ffffff", text = "#1f2328", muted = "#5b6470", axis = "#b9b4ab", grid = "#e6e3de", floor = "#f3f1ec"))
viz(theme) = theme.text == THEMES.dark.text ? VIZ.dark : VIZ.light

# ---------- The calibration shown on the home page ----------

const DAX = let
    raw = retriever(CalibrationID("Dax", "22Aug2016", "EUR"), IOFileInputStrategy())
    (; und, rate, surface, vols) = adapter(raw)
    # every quote, a grid of 9 maturities × 12 strikes: the figures show those left out too. `used`: which of them are in the calibration
    quoted = adapter(raw; min_vega = 0)
    options(surface) = [(T, K) for (T, strikes) in zip(surface.T, surface.K) for K in strikes]
    used = in(options(surface)).(options(quoted.surface))
    method = CosMethod(512)   # exact to the rounding for Heston, start and optimum (benchmark/home_page.jl, settings)
    model = HestonProcess(0.3, 0.2, 0.0, 1.0, -0.5, 0.04)
    res = calibrate(model, und, rate, method, surface, vols)
    (; und, rate, surface, vols, method, res, used, maturities = quoted.surface.T, strikes = first(quoted.surface.K), quotes = grid(quoted.vols, length(quoted.surface.T), length(first(quoted.surface.K))))
end
"One value per quote of the calibration on the grid of all the quotes, maturities × strikes, `NaN` at those left out."
function on_grid(d, values)
    all_quotes = fill(NaN, length(d.used))
    all_quotes[d.used] = values
    return grid(all_quotes, length(d.maturities), length(d.strikes))
end

# The implied volatilities of the calibrated model on a grid of strikes and maturities, by the functions of a user: out of the money options, `pricer` and
# `implied_vols`. Option by option, so that a far wing priced at zero leaves a gap (NaN) instead of the whole surface.
function model_surface(d, strikes, maturities)
    # the zero rate and the dividend up to each maturity, for the forward
    carry = [exp(FinancialMonteCarlo.integral(d.rate.r, t) - FinancialMonteCarlo.integral(d.und.d, t)) for t in maturities]
    is_call = [strikes .>= d.und.S0 * c for c in carry]
    prices = pricer(d.res.model, d.und, d.rate, d.method, EuropeanOptionSurface(maturities, fill(strikes, length(maturities)), is_call))
    vols = fill(NaN, length(maturities), length(strikes))
    for (n, (i, j)) in enumerate((i, j) for i in eachindex(maturities) for j in eachindex(strikes))
        prices[n] > 3e-5 * d.und.S0 || continue                # below the accuracy of the quadrature
        option = EuropeanOptionSurface([maturities[i]], [[strikes[j]]], [[is_call[i][j]]])
        vols[i, j] = try
            only(implied_vols(d.und, d.rate, option, [prices[n]]))
        catch e
            e isa DomainError || rethrow()
            NaN
        end
    end
    return vols
end

rms_bp(res) = 1e4 * sqrt(2 * res.diagnostics.loss / length(res.diagnostics.volatilities))

# ---------- The hero: the calibrated surface and the quotes, in perspective, as an SVG of its own ----------

ramp_color(stops, u) = begin
    u = clamp(u, 0, 1) * (length(stops) - 1)
    i = min(floor(Int, u), length(stops) - 2)
    w = u - i
    a, b = hex_rgb(stops[i+1]), hex_rgb(stops[i+2])
    rgb_hex((1 - w) .* a .+ w .* b)
end
hex_rgb(h) = (parse(Int, h[2:3]; base = 16), parse(Int, h[4:5]; base = 16), parse(Int, h[6:7]; base = 16))
rgb_hex(c) = "#" * join(string(round(Int, clamp(x, 0, 255)); base = 16, pad = 2) for x in c)
mix(a, b, w) = rgb_hex((1 - w) .* hex_rgb(a) .+ w .* hex_rgb(b))

function surface_svg(theme, d, strikes, maturities, vols)
    v = viz(theme)
    S0 = d.und.S0
    lm = log.(strikes ./ S0)
    zlo = 0.12
    zhi = ceil(max(maximum(filter(isfinite, vols)), maximum(d.quotes)) / 0.02) * 0.02
    X(k) = (log(k / S0) - first(lm)) / (last(lm) - first(lm)) - 0.5
    Y(t) = (t - first(maturities)) / (last(maturities) - first(maturities)) - 0.5
    Z(s) = 0.8 * (s - zlo) / (zhi - zlo)
    az, el = deg2rad(-38), deg2rad(24)
    W, H, scale, cx, cy = 960, 640, 600, 470, 440
    function project(x, y, z)
        xr = x * cos(az) - y * sin(az)
        yr = x * sin(az) + y * cos(az)
        return (cx + scale * xr, cy - scale * (z * cos(el) + yr * sin(el)), yr * cos(el) - z * sin(el))
    end
    pt(p) = @sprintf("%.1f,%.1f", p[1], p[2])
    items = Tuple{Float64, String}[]                       # (depth, svg): drawn from the farthest
    light = [-0.35, -0.55, 0.75] ./ sqrt(0.35^2 + 0.55^2 + 0.75^2)
    for i = 1:(length(maturities)-1), j = 1:(length(strikes)-1)
        z4 = (vols[i, j], vols[i, j+1], vols[i+1, j+1], vols[i+1, j])
        all(isfinite, z4) || continue
        c = [(X(strikes[j]), Y(maturities[i]), Z(z4[1])), (X(strikes[j+1]), Y(maturities[i]), Z(z4[2])), (X(strikes[j+1]), Y(maturities[i+1]), Z(z4[3])), (X(strikes[j]), Y(maturities[i+1]), Z(z4[4]))]
        p = [project(q...) for q in c]
        a, b = c[3] .- c[1], c[4] .- c[2]
        n = (a[2] * b[3] - a[3] * b[2], a[3] * b[1] - a[1] * b[3], a[1] * b[2] - a[2] * b[1])
        n = n ./ sqrt(sum(abs2, n))
        shade = 0.72 + 0.28 * abs(sum(n .* light))
        fill = mix(v.floor, ramp_color(v.ramp, (sum(z4) / 4 - zlo) / (zhi - zlo)), shade)
        poly = "<polygon points=\"$(join(pt.(p), " "))\" fill=\"$fill\" stroke=\"$(mix(fill, v.text, 0.18))\" stroke-width=\"0.6\" stroke-opacity=\"0.55\"/>"
        push!(items, (sum(q[3] for q in p) / 4, poly))
    end
    # the quotes: filled where they enter the loss, hollow where they are left out
    calibrated = .!isnan.(on_grid(d, d.vols))
    for i in eachindex(d.maturities), j in eachindex(d.strikes)
        p = project(X(d.strikes[j]), Y(d.maturities[i]), Z(d.quotes[i, j]))
        used = calibrated[i, j]
        dot = used ? "<circle cx=\"$(@sprintf("%.1f", p[1]))\" cy=\"$(@sprintf("%.1f", p[2]))\" r=\"5\" fill=\"$(v.marker)\" stroke=\"$(v.ring)\" stroke-width=\"1.8\"/>" : "<circle cx=\"$(@sprintf("%.1f", p[1]))\" cy=\"$(@sprintf("%.1f", p[2]))\" r=\"4.4\" fill=\"none\" stroke=\"$(v.marker)\" stroke-width=\"1.6\"/>"
        push!(items, (p[3] - 1e-3, dot))
    end
    sort!(items; by = first, rev = true)
    io = IOBuffer()
    print(io, """<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 $W $H" font-family="system-ui, -apple-system, Segoe UI, Roboto, sans-serif" role="img" aria-label="Implied volatility surface of a Heston model calibrated to the DAX quotes of 22 August 2016, with the quotes as dots">""")
    # the floor: a grid in moneyness and maturity, and the axes
    zf = Z(zlo)
    line(a, b; color = v.grid, w = 1) = "<line x1=\"$(@sprintf("%.1f", a[1]))\" y1=\"$(@sprintf("%.1f", a[2]))\" x2=\"$(@sprintf("%.1f", b[1]))\" y2=\"$(@sprintf("%.1f", b[2]))\" stroke=\"$color\" stroke-width=\"$w\"/>"
    label(p, s; anchor = "middle", color = v.muted, size = 17) = "<text x=\"$(@sprintf("%.1f", p[1]))\" y=\"$(@sprintf("%.1f", p[2]))\" fill=\"$color\" font-size=\"$size\" text-anchor=\"$anchor\">$s</text>"
    corners = [project(x, y, zf) for (x, y) in ((-0.5, -0.5), (0.5, -0.5), (0.5, 0.5), (-0.5, 0.5))]
    print(io, "<polygon points=\"$(join(pt.(corners), " "))\" fill=\"$(v.floor)\" fill-opacity=\"0.55\" stroke=\"$(v.axis)\"/>")
    moneyness_ticks = [0.8, 1.0, 1.2, 1.4, 1.6]
    for m in moneyness_ticks
        x = X(m * S0)
        print(io, line(project(x, -0.5, zf), project(x, 0.5, zf)))
        print(io, label(project(x, -0.5, zf) .+ (-8, 28, 0), @sprintf("%.1f", m)))
    end
    for t in (0.5, 1.0, 2.0, 3.0, 4.0)
        y = Y(t)
        print(io, line(project(-0.5, y, zf), project(0.5, y, zf)))
        print(io, label(project(0.5, y, zf) .+ (14, 8, 0), t == 0.5 ? "6M" : "$(Int(t))Y"; anchor = "start"))
    end
    # the volatility axis on the far left corner
    base, top = project(0.5, 0.5, zf), project(0.5, 0.5, Z(zhi))
    print(io, line(base, top; color = v.axis))
    for s = 0.15:0.05:zhi
        q = project(0.5, 0.5, Z(s))
        print(io, line(q, q .+ (7, 0, 0); color = v.axis), label(q .+ (12, 6, 0), "$(round(Int, 100s))%"; anchor = "start"))
    end
    print(io, label(top .+ (0, -16, 0), "implied volatility"; anchor = "middle"))
    mid_front = project(0.0, -0.5, zf)
    print(io, label(mid_front .+ (-40, 66, 0), "moneyness K / S₀"), label(project(0.5, -0.25, zf) .+ (70, 40, 0), "maturity"; anchor = "start"))
    for (_, s) in items
        print(io, s)
    end
    # the legend is in the caption of the page (index.md), in HTML
    print(io, "</svg>")
    return String(take!(io))
end

# ---------- The figures of the "Results" section ----------

moneyness_label = "moneyness K / S₀"
tenor(t) = t < 1 ? "$(round(Int, 12t))M" : (isinteger(t) ? "$(Int(t))Y" : "$(t)Y")

function smiles_figure(theme, d, strikes, vols)
    v = viz(theme)
    S0, calibrated = d.und.S0, .!isnan.(on_grid(d, d.vols))
    panels = map(eachindex(d.maturities)) do i
        p = base_plot(theme; title = "T = $(tenor(d.maturities[i]))", titlefontsize = 10, legend = false, ylims = (0.12, 0.34), yticks = (0.15:0.05:0.30, ["15%", "20%", "25%", "30%"]), xticks = 0.8:0.2:1.6, left_margin = 2Plots.mm, bottom_margin = 2Plots.mm)
        plot!(p, strikes ./ S0, vols[i, :]; color = v.series[1], linewidth = 2)
        K, V, used = d.strikes, d.quotes[i, :], calibrated[i, :]
        scatter!(p, K[used] ./ S0, V[used]; color = v.series[3], markersize = 4.5, markerstrokewidth = 0)
        scatter!(p, K[.!used] ./ S0, V[.!used]; color = v.ring, markerstrokecolor = v.series[3], markerstrokewidth = 1.2, markersize = 4)
        p
    end
    return plot(panels...; layout = (3, 3), size = (960, 640), background_color = :transparent, plot_title = "Heston on the DAX: model smile (line) and quotes (dots), all nine maturities", plot_titlefontsize = 12, plot_titlefontcolor = theme.text, plot_titlelocation = :left)
end

function error_figure(theme, d)
    v = viz(theme)
    e = on_grid(d, 1e4 .* (d.res.diagnostics.volatilities .- d.vols))
    m = maximum(abs, filter(isfinite, e))
    strikes = d.strikes
    labels = [@sprintf("%.2f", k / d.und.S0) for k in strikes]
    p = base_plot(theme; title = "Model minus quoted volatility, in basis points (blank: quote left out of the loss)", xlabel = moneyness_label, ylabel = "maturity", size = (960, 420), colorbar_title = "bp", framestyle = :box, grid = false)
    heatmap!(p, 1:length(strikes), 1:length(d.maturities), e; color = cgrad(v.diverging), clims = (-m, m), xticks = (1:length(labels), labels), yticks = (1:length(d.maturities), tenor.(d.maturities)))
    for i in axes(e, 1), j in axes(e, 2)
        isfinite(e[i, j]) && annotate!(p, j, i, text(string(round(Int, e[i, j])), 8, theme.text))
    end
    return p
end

# ∂p*/∂v of the calibrated Heston parameters, one heatmap per parameter over the surface: the derivatives of
# calibrate, a column per quote in the Jacobian of one ForwardDiff call.
const PARAMETER_NAMES = ["σ (vol of variance)", "σ₀ (initial vol)", "λ", "κ (mean reversion)", "ρ (correlation)", "θ (long-run variance)"]
function sensitivity_figure(theme, d, J)
    v = viz(theme)
    strikes = d.strikes
    panels = map([5, 4, 6, 1, 2]) do k
        s = on_grid(d, J[k, :])
        m = maximum(abs, filter(isfinite, s))
        p = base_plot(theme; title = "∂$(first(split(PARAMETER_NAMES[k])))*/∂v: $(PARAMETER_NAMES[k])", titlefontsize = 10, framestyle = :box, grid = false, left_margin = 2Plots.mm, bottom_margin = 3Plots.mm)
        heatmap!(p, 1:length(strikes), 1:length(d.maturities), s; color = cgrad(v.diverging), clims = (-m, m), xticks = ([1, 5, 9, 12], [@sprintf("%.2f", strikes[j] / d.und.S0) for j in (1, 5, 9, 12)]), yticks = ([1, 3, 5, 7, 9], tenor.(d.maturities[[1, 3, 5, 7, 9]])), colorbar = true)
        p
    end
    note = plot(; framestyle = :none, background_color = :transparent, grid = false, ticks = false)
    annotate!(note, 0.05, 0.6, text(
        "rows: maturity
columns: moneyness K / S₀

amber: the parameter rises
with the quote; blue: it falls

each panel has its own scale",
        10,
        theme.muted,
        :left
    ))
    xlims!(note, 0, 1)
    ylims!(note, 0, 1)
    return plot(panels..., note; layout = (2, 3), size = (1000, 600), background_color = :transparent)
end

# The loss over two parameters, the others at the optimum: the level sets of log₁₀ L in (κ, σ), whose long valley is
# the direction the quotes hardly see.
function landscape_figure(theme, d, κs, σs, L)
    v = viz(theme)
    p = get_parameters(d.res.model)
    q = base_plot(theme; title = "Level sets of log₁₀ L over κ and σ, the other parameters at the optimum", xlabel = "κ, mean reversion speed", ylabel = "σ, vol of variance", xscale = :log10, yscale = :log10, size = (960, 460), colorbar_title = "log₁₀ L", framestyle = :box, legend = false, xticks = ([1, 2, 5, 10, 20], ["1", "2", "5", "10", "20"]), yticks = ([0.5, 1, 2], ["0.5", "1", "2"]))
    contour!(q, κs, σs, log10.(L)'; levels = 22, color = cgrad(v.ramp), linewidth = 1.4, fill = false)
    scatter!(q, [p.κ], [p.σ]; color = v.series[3], marker = :star5, markersize = 12, markerstrokewidth = 0)
    annotate!(q, p.κ * 1.12, p.σ, text("optimum", 10, theme.text, :left))
    return q
end

# ---------- Benchmarks ----------

const BENCH = TOML.parsefile(joinpath(@__DIR__, "src", "assets", "benchmarks.toml"))

function optimizer_figure(theme)
    v = viz(theme)
    rows = BENCH["optimizers"]
    models = unique(r["model"] for r in rows)
    optimizers = unique(r["optimizer"] for r in rows)
    p = base_plot(theme; title = "Time to calibrate on the DAX surface, recommended method per model (median of 5 runs, polish included)", xlabel = "seconds", size = (960, 440), legend = :bottomright, yticks = (1:length(models), models), yflip = true, xgrid = true, ygrid = false, framestyle = :axes)
    w = 0.26
    xlims!(p, 0, 1.12 * maximum(r["seconds"] for r in rows))
    for (k, o) in enumerate(optimizers)
        t = [only(r["seconds"] for r in rows if r["model"] == m && r["optimizer"] == o) for m in models]
        bar!(p, (1:length(models)) .+ (k - 2) * w, t; orientation = :horizontal, bar_width = w * 0.86, color = v.series[k], linewidth = 0, label = o)
    end
    return p
end

function scaling_figure(theme)
    v = viz(theme)
    s = BENCH["scaling"]
    n = s["strikes"]
    p = base_plot(theme; title = "One loss on a smile of n strikes: Black–Scholes, CosMethod(4096)", xlabel = "strikes in the smile", ylabel = "milliseconds", xscale = :log10, yscale = :log10, size = (960, 440), legend = :topleft, xticks = (n, string.(n)), yticks = ([0.5, 1, 2, 5, 10, 20, 50], ["0.5", "1", "2", "5", "10", "20", "50"]))
    series = [("host_float64_ms", "CPU, Float64"), ("device_float64_ms", "GPU, Float64"), ("device_float32_ms", "GPU, Float32")]
    for (k, (key, name)) in enumerate(series)
        haskey(s, key) || continue
        plot!(p, n, s[key]; color = v.series[k], linewidth = 2, marker = MARKERS[k], markersize = 5, markerstrokewidth = 0, label = name)
    end
    return p
end

# The table of docs/src/backends.md (VG/Lewis, 15 quotes, a fresh process per case, benchmark/backends/bench.jl vg15, 2026-12-30): a calibration and the gradient of wᵀp*(x)
const AD_TABLE = [("ForwardDiff", 0.907, 57), ("Zygote", 13.2, 59), ("Mooncake", 99.2, 60), ("Enzyme, reverse", 145, 62), ("Enzyme, forward", 135, 59)]
function ad_figure(theme)
    v = viz(theme)
    names = first.(AD_TABLE)
    common = (yticks = (1:length(names), names), ylims = (0.4, length(names) + 0.6), yflip = true, legend = false, ygrid = false, framestyle = :axes)
    a = base_plot(theme; title = "First call: compilation (s)", common..., xlims = (0, 260), left_margin = 6Plots.mm)
    bar!(a, 1:length(names), getindex.(AD_TABLE, 2); orientation = :horizontal, bar_width = 0.6, color = v.series[1], linewidth = 0)
    b = base_plot(theme; title = "Next calls: calibration and gradient (ms)", common..., xlims = (0, 100))
    bar!(b, 1:length(names), getindex.(AD_TABLE, 3); orientation = :horizontal, bar_width = 0.6, color = v.series[2], linewidth = 0)
    return plot(a, b; layout = (1, 2), size = (960, 360), background_color = :transparent)
end

# ---------- HTML fragments for index.md ----------

fmt_s(t) = t < 1 ? @sprintf("%.0f ms", 1e3t) : @sprintf("%.2f s", t)
tile(value, unit, label; tone = "") = """<div class="fc-stat $tone"><div class="fc-stat-value">$value<span>$unit</span></div><div class="fc-stat-label">$label</div></div>"""

"The four numbers under the hero: the calibration that the hero shows."
function hero_stats()
    d = DAX
    heston_lbfgs = only(r for r in BENCH["optimizers"] if r["model"] == "Heston" && r["optimizer"] == "LBFGS")
    n = length(d.vols)
    tiles = [tile(@sprintf("%.0f", rms_bp(d.res)), " bp", "RMS volatility error, Heston on $(n) DAX quotes"), tile(@sprintf("%.2f", heston_lbfgs["seconds"]), " s", "to calibrate it with LBFGS + Levenberg–Marquardt, on a laptop CPU"; tone = "is-teal"), tile("6 × $n", "", "Jacobian ∂p*/∂v from one ForwardDiff call"; tone = "is-amber"), tile("4", "", "AD backends through the calibration: ForwardDiff, Zygote, Mooncake, Enzyme")]
    return HTML("<div class=\"fc-stats\">" * join(tiles) * "</div>")
end

"The benchmark cards: the headline of each measurement, with the machine."
function benchmark_cards()
    rows = BENCH["optimizers"]
    best(m) = argmin(r -> r["seconds"], filter(r -> r["model"] == m, rows))
    nm(m) = only(r for r in rows if r["model"] == m && r["optimizer"] == "NelderMead")
    h = best("Heston")
    s = BENCH["scaling"]
    cards = String[]
    push!(cards, tile(fmt_s(h["seconds"]), "", "Heston on 99 DAX quotes with $(h["optimizer"]): $(@sprintf("%.1f", nm("Heston")["seconds"] / h["seconds"]))× faster than Nelder–Mead, same optimum ($(@sprintf("%.1f", h["rmse_bp"])) bp)"))
    push!(cards, tile("0.1–0.5", " calibrations", "the cost of the sensitivities of every parameter to every market input on DAX, with Zygote outside and once compiled, in version 0.8.0; 0.9 to 1.6 with ForwardDiff"; tone = "is-teal"))
    if haskey(s, "device_float32_ms")
        k = length(s["strikes"])
        host, device = s["host_float64_ms"][k], s["device_float32_ms"][k]
        winner, loser = device < host ? ("GPU in Float32", "CPU") : ("CPU", "GPU in Float32")
        push!(cards, tile(@sprintf("%.1f", max(host, device) / min(host, device)), "×", "$winner over the $loser, one loss on a smile of $(s["strikes"][k]) strikes ($(s["device"]))"; tone = "is-amber"))
    end
    push!(cards, tile("1 s", "", "first-call compilation of the sensitivities with ForwardDiff, in version 0.8.0; 15 s with Zygote, 45 s with Mooncake, 3 to 4 minutes with Enzyme"))
    machine = "Measured $(BENCH["measured"]) on $(BENCH["cpu"]), $(BENCH["threads"]) thread(s), Julia $(BENCH["julia"])" * (haskey(s, "device") ? ", GPU $(s["device"])" : "") * ". Script: <code>benchmark/home_page.jl</code>; raw data: <code>docs/src/assets/benchmarks.toml</code>."
    return HTML("<div class=\"fc-stats fc-stats-bench\">" * join(cards) * "</div><p class=\"fc-machine\">$machine</p>")
end

"The engines table, from the benchmarks."
function engine_table()
    rows = BENCH["engines"]
    body = join(["<tr><td><code>$(r["engine"])</code></td><td>$(@sprintf("%.2f", r["loss_ms"])) ms</td><td>$(fmt_s(r["calibration_seconds"]))</td><td>$(@sprintf("%.1f", r["rmse_bp"])) bp</td></tr>" for r in rows])
    return HTML("<div class=\"fc-table-wrap\"><table class=\"fc-table\"><thead><tr><th>Heston, DAX, pricing engine</th><th>one loss</th><th>calibration</th><th>RMS error</th></tr></thead><tbody>$body</tbody></table></div><p class=\"fc-machine\">Same model, same optimum: the engine sets the cost. <code>CarrMadanLewisMethod(400, 14)</code> runs an FFT of 2¹⁴ points per maturity, far more than nine smiles of twelve strikes need, and still stops near 3e-7 in volatility.</p>")
end

vol_error_text(x) = !isfinite(x) ? "fails" : x < 1e-12 ? "&lt; 1e-12" : @sprintf("%.0e", x)

"The method settings table (#10): the largest volatility error of each setting for each model, and the cost of one loss."
function settings_table()
    rows = BENCH["settings"]
    models = unique(r["model"] for r in rows)
    methods = unique(r["method"] for r in rows)
    row(m, method) = only(r for r in rows if r["model"] == m && r["method"] == method)
    cell(r) = !isfinite(r["loss_ms"]) ? "<td>—<br><small>N &gt; N_max</small></td>" : (r["recommended"] ? "<td class=\"is-pick\"><b>" : "<td>") * vol_error_text(r["max_vol_error_start"]) * " / " * vol_error_text(r["max_vol_error_optimum"]) * "<br><small>$(@sprintf("%.2f", r["loss_ms"])) ms</small>" * (r["recommended"] ? "</b></td>" : "</td>")
    head = "<tr><th>method</th>" * join("<th>$m</th>" for m in models) * "</tr>"
    body = join("<tr><td><code>$method</code></td>" * join(cell(row(m, method)) for m in models) * "</tr>" for method in methods)
    picks = join(("$m: <code>$(only(r["method"] for r in rows if r["model"] == m && r["recommended"]))</code>" for m in models), ", ")
    return HTML("<div class=\"fc-table-wrap\"><table class=\"fc-table\"><thead>$head</thead><tbody>$body</tbody></table></div><p class=\"fc-machine\">Largest implied volatility error over the 99 DAX quotes of the loss, against <code>LewisMethod(3200, 512001)</code>, at the starting point of each model / at the optimum of its calibration; under it, one loss at the starting point. In bold the recommended setting: $picks. Measured $(BENCH["measured"]) on $(BENCH["cpu"]).</p>")
end

# ---------- Draw ----------

let d = DAX, S0 = DAX.und.S0
    # the hero surface: fine in moneyness 0.8-1.75 and in maturity 2M-4Y
    strikes = collect(range(extrema(d.strikes)...; length = 46))
    maturities = collect(range(extrema(d.maturities)...; length = 34))
    surface = model_surface(d, strikes, maturities)
    for (name, theme) in pairs(THEMES)
        write(joinpath(FIGURES, "hero-surface-$name.svg"), surface_svg(theme, d, strikes, maturities, surface))
    end
    smile_strikes = collect(range(extrema(d.strikes)...; length = 120))
    smiles = model_surface(d, smile_strikes, d.maturities)
    save_themes(theme -> smiles_figure(theme, d, smile_strikes, smiles), "home-smiles")
    save_themes(theme -> error_figure(theme, d), "home-errors")
    # from the solution: ForwardDiff calibrates once for each chunk of quotes
    J = ForwardDiff.jacobian(v -> collect(get_parameters(calibrate(d.res.model, d.und, d.rate, d.method, d.surface, v).model)), d.vols)
    save_themes(theme -> sensitivity_figure(theme, d, J), "home-sensitivities")
    p = get_parameters(d.res.model)
    # NaN where the parameters cannot be priced
    function loss_at(κ, σ)
        try
            model = with_parameters(d.res.model, (; κ, σ))
            return sum(abs2, implied_vols(d.und, d.rate, d.surface, pricer(model, d.und, d.rate, d.method, d.surface)) .- d.vols) / 2
        catch e
            e isa DomainError || rethrow()
            return NaN
        end
    end
    κs = exp.(range(log(p.κ / 6), log(p.κ * 4); length = 44))
    σs = exp.(range(log(p.σ / 3), log(p.σ * 2.5); length = 44))
    L = [loss_at(κ, σ) for κ in κs, σ in σs]
    save_themes(theme -> landscape_figure(theme, d, κs, σs, L), "home-landscape")
    save_themes(optimizer_figure, "bench-optimizers")
    save_themes(scaling_figure, "bench-scaling")
    save_themes(ad_figure, "bench-ad")
end
