# The picture of the home page: the calibrated surface in perspective with a dot at each quote, coloured and sized by the
# sensitivity of the exotic to it. Included by figures.jl; every number comes from the @example block of index.md.
using FinancialCalibrator, FinancialMonteCarlo, FinancialFFT, Printf

hex_rgb(h) = (parse(Int, h[2:3]; base = 16), parse(Int, h[4:5]; base = 16), parse(Int, h[6:7]; base = 16))
rgb_hex(c) = "#" * join(string(round(Int, clamp(x, 0, 255)); base = 16, pad = 2) for x in c)
mix(a, b, w) = rgb_hex(muladd.(w, hex_rgb(b) .- hex_rgb(a), hex_rgb(a)))

# The implied volatilities of a model on a grid of strikes and maturities, by the functions of a user: out of the money options,
# `pricer` and `implied_vols`. Option by option, so that a far wing priced at zero leaves a gap (NaN) instead of the whole surface.
function model_surface((; und, rate, method), model, strikes, maturities)
    # the zero rate and the dividend up to each maturity, for the forward
    carry = [exp(FinancialMonteCarlo.integral(rate.r, t) - FinancialMonteCarlo.integral(und.d, t)) for t in maturities]
    is_call = [strikes .>= und.S0 * c for c in carry]
    prices = pricer(model, und, rate, method, EuropeanOptionSurface(maturities, fill(strikes, length(maturities)), is_call))
    vols = fill(NaN, length(maturities), length(strikes))
    for (n, (i, j)) in enumerate((i, j) for i in eachindex(maturities) for j in eachindex(strikes))
        prices[n] > 1e-6 * und.S0 || continue                # below the accuracy of the method
        option = EuropeanOptionSurface([maturities[i]], [[strikes[j]]], [[is_call[i][j]]])
        vols[i, j] = try
            only(implied_vols(und, rate, option, [prices[n]]))
        catch e
            e isa DomainError || rethrow()
            NaN
        end
    end
    return vols
end

function surface_svg(theme, page, model_vols, strikes, maturities, vols)
    (; und, surface, sensitivities) = page
    S0 = und.S0
    zlo, zhi = 0.10, 0.02 * ceil(max(maximum(filter(isfinite, vols)), maximum(page.vols)) / 0.02)
    X(k) = log(k / first(strikes)) / log(last(strikes) / first(strikes)) - 0.5
    Y(t) = (t - first(maturities)) / (last(maturities) - first(maturities)) - 0.5
    Z(s) = 0.8 * (s - zlo) / (zhi - zlo)
    az, el = deg2rad(-38), deg2rad(26)
    W, H, scale, cx, cy = 960, 720, 590, 430, 470
    function project(x, y, z)
        xr, yr = muladd(x, cos(az), -y * sin(az)), muladd(x, sin(az), y * cos(az))
        return (muladd(scale, xr, cx), muladd(-scale, muladd(z, cos(el), yr * sin(el)), cy), muladd(yr, cos(el), -z * sin(el)))
    end
    pt(p) = @sprintf("%.1f,%.1f", p[1], p[2])
    items = Tuple{Float64, String}[]                       # (depth, svg): drawn from the farthest
    for i = 1:(length(maturities)-1), j = 1:(length(strikes)-1)
        z4 = (vols[i, j], vols[i, j+1], vols[i+1, j+1], vols[i+1, j])
        all(isfinite, z4) || continue
        corners = ((strikes[j], maturities[i]), (strikes[j+1], maturities[i]), (strikes[j+1], maturities[i+1]), (strikes[j], maturities[i+1]))
        p = [project(X(k), Y(t), Z(z)) for ((k, t), z) in zip(corners, z4)]
        fill = mix(theme.mesh..., clamp((sum(z4) / 4 - zlo) / (zhi - zlo), 0, 1))
        push!(items, (sum(q[3] for q in p) / 4, "<polygon points=\"$(join(pt.(p), " "))\" fill=\"$fill\" stroke=\"$(mix(fill, theme.text, 0.2))\" stroke-width=\"0.6\" stroke-opacity=\"0.6\"/>"))
    end
    # a dot at each quote, over the surface: the area is the size of the sensitivity, the colour its sign. A stem goes to the model there, the error of the fit
    dots = Tuple{Float64, String}[]
    largest = maximum(abs, sensitivities)
    quotes = [(K, T) for (strikes, T) in zip(surface.K, surface.T) for K in strikes]
    for ((K, T), quoted, fitted, s) in zip(quotes, page.vols, model_vols, sensitivities)
        p, foot = project(X(K), Y(T), Z(quoted)), project(X(K), Y(T), Z(fitted))
        colour = s >= 0 ? last(theme.diverging) : first(theme.diverging)
        stem = "<line x1=\"$(@sprintf("%.1f", foot[1]))\" y1=\"$(@sprintf("%.1f", foot[2]))\" x2=\"$(@sprintf("%.1f", p[1]))\" y2=\"$(@sprintf("%.1f", p[2]))\" stroke=\"$colour\" stroke-width=\"1.5\"/>"
        push!(dots, (p[3], stem * "<circle cx=\"$(@sprintf("%.1f", p[1]))\" cy=\"$(@sprintf("%.1f", p[2]))\" r=\"$(@sprintf("%.1f", max(2.5, 13 * sqrt(abs(s) / largest))))\" fill=\"$colour\" stroke=\"$(theme.ring)\" stroke-width=\"1.6\"/>"))
    end
    sort!(dots; by = first, rev = true)
    sort!(items; by = first, rev = true)
    io = IOBuffer()
    print(io, """<svg xmlns="http://www.w3.org/2000/svg" width="$W" height="$H" viewBox="0 0 $W $H" font-family="system-ui, -apple-system, Segoe UI, Roboto, sans-serif">""")
    zf = Z(zlo)
    line(a, b; color = theme.grid) = "<line x1=\"$(@sprintf("%.1f", a[1]))\" y1=\"$(@sprintf("%.1f", a[2]))\" x2=\"$(@sprintf("%.1f", b[1]))\" y2=\"$(@sprintf("%.1f", b[2]))\" stroke=\"$color\"/>"
    label(p, s; anchor = "middle") = "<text x=\"$(@sprintf("%.1f", p[1]))\" y=\"$(@sprintf("%.1f", p[2]))\" fill=\"$(theme.muted)\" font-size=\"21\" text-anchor=\"$anchor\">$s</text>"
    # the floor: a grid in strike and maturity
    corners = [project(x, y, zf) for (x, y) in ((-0.5, -0.5), (0.5, -0.5), (0.5, 0.5), (-0.5, 0.5))]
    print(io, "<polygon points=\"$(join(pt.(corners), " "))\" fill=\"$(theme.floor)\" fill-opacity=\"0.6\" stroke=\"$(theme.axis)\"/>")
    for K = 10_000:2_000:16_000
        print(io, line(project(X(K), -0.5, zf), project(X(K), 0.5, zf)), label(project(X(K), -0.5, zf) .+ (-12, 30, 0), string(K)))
    end
    for t in (1, 2, 3, 4)
        print(io, line(project(-0.5, Y(t), zf), project(0.5, Y(t), zf)), label(project(0.5, Y(t), zf) .+ (14, 10, 0), "$t y"; anchor = "start"))
    end
    print(io, label(project(0.0, -0.5, zf) .+ (-60, 76, 0), "strike"), label(project(0.5, -0.1, zf) .+ (74, 40, 0), "maturity"; anchor = "start"))
    # the volatility axis on the far corner
    print(io, line(project(0.5, 0.5, zf), project(0.5, 0.5, Z(zhi)); color = theme.axis))
    for s = 0.15:0.05:zhi
        q = project(0.5, 0.5, Z(s))
        print(io, line(q, q .+ (7, 0, 0); color = theme.axis), label(q .+ (12, 7, 0), "$(round(Int, 100s))%"; anchor = "start"))
    end
    print(io, label(project(0.5, 0.5, Z(zhi)) .+ (60, -18, 0), "implied volatility"; anchor = "end"))
    foreach(item -> print(io, last(item)), [items; dots])
    print(io, "</svg>")
    return String(take!(io))
end

let page = from_page(page_module("index.md", "home", :sensitivities), :und, :rate, :method, :surface, :vols, :fitted, :sensitivities)
    strikes = collect(range(extrema(reduce(vcat, page.surface.K))...; length = 40))
    maturities = collect(range(extrema(page.surface.T)...; length = 30))
    vols = Base.invokelatest(model_surface, page, page.fitted, strikes, maturities)
    (; und, rate, method, surface, fitted) = page
    model_vols = Base.invokelatest(() -> implied_vols(und, rate, surface, pricer(fitted, und, rate, method, surface)))
    for (name, theme) in pairs(THEMES)
        write(joinpath(FIGURES, "hero-$name.svg"), surface_svg(theme, page, model_vols, strikes, maturities, vols))
    end
end
