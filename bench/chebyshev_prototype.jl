# Feasibility prototype for a Chebyshev proxy of a slow pricer (FinancialCalibrator.jl#71, future FinancialChebyshev.jl).
#
# Gaß, Glau, Mahlstedt, Mair, "Chebyshev interpolation for parametric option pricing", Finance Stoch 22 (2018).
# A 2-D tensor Chebyshev interpolant of the call price over (σ, log-moneyness k = log(K/F)) is fitted with
# FastChebInterp at degrees (n, n) and measured against the inner pricer: accuracy, cost, speed and AD.
#
# Run (CPU only, about 10 minutes):
#   cd bench/chebyshev_env && julia --project=. -e 'using Pkg; Pkg.add(["FinancialMonteCarlo", "FinancialToolbox",
#       "FastChebInterp", "ForwardDiff", "Zygote", "BenchmarkTools", "MuladdMacro", "StaticArrays"])'   # once; Manifest not committed
#   julia --project=bench/chebyshev_env bench/chebyshev_prototype.jl > bench/chebyshev_results.txt
# Not a package: no tests, a measurement only.

using FinancialMonteCarlo, FinancialToolbox, FastChebInterp, ForwardDiff, Zygote, BenchmarkTools, MuladdMacro
using StaticArrays: SVector
using Random, Printf, InteractiveUtils

const S0, r, d, T = 100.0, 0.02, 0.01, 1.0
const F = S0 * exp((r - d) * T)
const KLO, KHI = -0.5, 0.3                     # log-moneyness box
const NSIM = 100_000                           # Monte Carlo paths per node (1 step: exact for GBM and VG increments)
const DEGREES = [4, 8, 12, 16, 24, 32, 48, 64]
const und = Underlying(S0, d)
const rf = ZeroRate(r)

strike(k) = F * exp(k)

# ---------------------------------------------------------------------------------------------- inner pricers
# Every inner pricer prices a whole vector of log-moneyness at one parameter value (one call = one simulation).
struct ClosedForm end
struct MC{M}
    model::M     # parameter -> model
    cfg::MonteCarloConfiguration
end

price_smile(::ClosedForm, σ, ks) = [blsprice(S0, strike(k), r, T, σ, d, true) for k in ks]
function price_smile(p::MC, θ, ks)
    smile = FinancialMonteCarlo.EuropeanOptionSmile(T, strike.(collect(ks)), fill(true, length(ks)))
    return pricer(p.model(θ), und, rf, p.cfg, smile)
end

const mc_seed = MonteCarloConfiguration(NSIM, 1; seed = 0)                    # reseeded at every call: common random numbers
const mc_noseed = MonteCarloConfiguration(NSIM, 1; seed = 0, reseed = false)  # the stream continues: new numbers at every node
vg_model(σ) = VarianceGammaProcess(σ, -0.1, 0.2)

# ---------------------------------------------------------------------------------------------- the proxy
# Chebyshev points of degree n per dimension; one inner call per σ node prices all the k nodes of that σ.
function fit_proxy(inner, plo, phi, n)
    lb, ub = SVector(plo, KLO), SVector(phi, KHI)
    pts = chebpoints((n, n), lb, ub)                      # (n+1) × (n+1), pts[i, j] = (σ_i, k_j)
    ps = [pts[i, 1][1] for i in axes(pts, 1)]
    ks = [pts[1, j][2] for j in axes(pts, 2)]
    vals = Matrix{Float64}(undef, length(ps), length(ks))
    for (i, p) in enumerate(ps)
        vals[i, :] .= price_smile(inner, p, ks)
    end
    return chebinterp(vals, lb, ub; tol = 0.0), length(ps), length(ps) * length(ks)
end

# Size of the trailing coefficients: the largest |c| among the last two degrees of each dimension, and per dimension.
function trailing(c)
    C = abs.(c.coefs)
    t1 = maximum(C[(end-1):end, :])   # σ
    t2 = maximum(C[:, (end-1):end])   # k
    return max(t1, t2), t1, t2
end

function safe_impv(K, price)
    try
        v = blsimpv(S0, K, r, T, price, d, true)
        return isfinite(v) ? v : NaN
    catch
        return NaN
    end
end

nanmax(x) = (y = filter(!isnan, x); isempty(y) ? NaN : maximum(y))

# ---------------------------------------------------------------------------------------------- test set
const rng_test = MersenneTwister(2026)
@muladd function test_set(plo, phi)
    ps = sort(plo .+ (phi - plo) .* rand(rng_test, 50))
    ks = sort(KLO .+ (KHI - KLO) .* rand(rng_test, 50))
    return ps, ks
end

# Errors of a proxy on the 50×50 set. ref[i, j]: the reference prices; refvol[i, j]: the reference vols (NaN when the
# reference price has no implied vol). Vega mask: Black-Scholes vega ≥ 1 (1 bp of vol ≥ 1e-4 in price), at σ_ref.
function errors(c, ps, ks, ref, refvol, vegamask)
    P = [c(SVector(p, k)) for p in ps, k in ks]
    abserr = maximum(abs.(P .- ref))
    pvol = [safe_impv(strike(ks[j]), P[i, j]) for i in eachindex(ps), j in eachindex(ks)]
    dv = abs.(pvol .- refvol)
    fails = count(isnan, dv)
    return (price = abserr, vol = nanmax(dv), vol_masked = nanmax(dv[vegamask]), fails = fails, fails_masked = count(isnan, dv[vegamask]))
end

# 12-strike smile
const k12 = collect(range(-0.45, 0.25; length = 12))
smile_proxy(c, σ) = [c(SVector(σ, k)) for k in k12]

# ---------------------------------------------------------------------------------------------- one study
function study(name, inner, plo, phi; refs, smile_param, degrees = DEGREES)
    println("\n## ", name)
    ps, ks = test_set(plo, phi)
    # references: (label, price matrix, vol matrix)
    reflist = [(lab, f(ps, ks)) for (lab, f) in refs]
    tinner = @belapsed price_smile($inner, $smile_param, $k12)
    @printf("inner pricer, 12-strike smile: %.3g s\n", tinner)
    rows = []
    for n in degrees
        t0 = time()
        c, calls, nodes = fit_proxy(inner, plo, phi, n)
        tfit = time() - t0
        tr, trσ, trk = trailing(c)
        t1 = @belapsed $c(SVector($smile_param, 0.0))
        t12 = @belapsed smile_proxy($c, $smile_param)
        errs = []
        for (lab, (refP, refV, mask)) in reflist
            e = errors(c, ps, ks, refP, refV, mask)
            push!(errs, (lab, e))
        end
        @printf("n=%3d calls=%4d nodes=%5d fit=%.3g s trail=%.2e (σ %.2e, k %.2e) eval1=%.3g ns smile12=%.3g µs (×%.3g vs inner)\n", n, calls, nodes, tfit, tr, trσ, trk, 1e9 * t1, 1e6 * t12, tinner / t12)
        for (lab, e) in errs
            @printf("    vs %-22s max|Δprice|=%.2e  max|Δvol|=%8.2f bp (vega≥1: %8.2f bp)  no-impvol: %d (vega≥1: %d)\n", lab, e.price, 1e4 * e.vol, 1e4 * e.vol_masked, e.fails, e.fails_masked)
        end
        push!(rows, (n = n, calls = calls, nodes = nodes, tfit = tfit, tr = tr, trσ = trσ, trk = trk, t1 = t1, t12 = t12, tinner = tinner, errs = errs))
    end
    return rows
end

# references
function closed_form_ref(ps, ks)
    P = [blsprice(S0, strike(k), r, T, p, d, true) for p in ps, k in ks]
    V = [p for p in ps, k in ks]                         # the true vol: no inversion of the reference
    M = [blsvega(S0, strike(k), r, T, p, d) ≥ 1.0 for p in ps, k in ks]
    return P, V, M
end
function mc_ref(inner, vegaσ)
    return (ps, ks) -> begin
        P = vcat([price_smile(inner, p, ks)' for p in ps]...)
        V = [safe_impv(strike(ks[j]), P[i, j]) for i in eachindex(ps), j in eachindex(ks)]
        M = [blsvega(S0, strike(k), r, T, vegaσ(p), d) ≥ 1.0 for p in ps, k in ks]
        return P, V, M
    end
end

# Partial evaluation for a smile: contract the σ dimension once (1-D Clenshaw over the columns, O(n²)), then one 1-D
# Clenshaw per strike (O(n)), instead of a full 2-D Clenshaw (O(n²)) per strike.
@muladd function clenshaw(c::AbstractVector, x)
    n = length(c)
    n == 1 && return c[1] * one(x)
    bk1, bk = zero(x * c[1]), zero(x * c[1])
    for j = n:-1:2
        bk, bk1 = 2 * x * bk - bk1 + c[j], bk
    end
    return x * bk - bk1 + c[1]
end
@muladd to_unit(x, lo, hi) = 2 * (x - lo) / (hi - lo) - 1
function smile_partial(c, σ, ks)
    xσ = to_unit(σ, c.lb[1], c.ub[1])
    v = [clenshaw(view(c.coefs, :, j), xσ) for j in axes(c.coefs, 2)]
    return [clenshaw(v, to_unit(k, c.lb[2], c.ub[2])) for k in ks]
end

function partial_study()
    println("\n## Smile by partial evaluation (contract σ first), closed-form proxy")
    for n in (8, 16, 24, 32, 48)
        c, = fit_proxy(ClosedForm(), 0.1, 0.5, n)
        full = smile_proxy(c, 0.25)
        part = smile_partial(c, 0.25, k12)
        tf = @belapsed smile_proxy($c, 0.25)
        tp = @belapsed smile_partial($c, 0.25, $k12)
        @printf("n=%3d full 2-D Clenshaw per strike %.3g µs, partial %.3g µs (×%.3g), max diff %.1e\n", n, 1e6 * tf, 1e6 * tp, tf / tp, maximum(abs.(full .- part)))
    end
end

# Outside the box and Float32.
function misc_study()
    println("\n## Outside the box, Float32")
    c, = fit_proxy(ClosedForm(), 0.1, 0.5, 16)
    try
        c(SVector(0.6, 0.0))
    catch e
        println("σ = 0.6 outside the box: ", typeof(e), " (the design asks for DomainError: needs a wrapper)")
    end
    lb, ub = SVector(0.1f0, Float32(KLO)), SVector(0.5f0, Float32(KHI))
    pts = chebpoints((16, 16), lb, ub)
    vals = [Float32(blsprice(S0, strike(Float64(x[2])), r, T, Float64(x[1]), d, true)) for x in pts]
    c32 = chebinterp(vals, lb, ub; tol = 0.0f0)
    y = c32(SVector(0.25f0, 0.0f0))
    println("Float32 proxy: eltype(coefs) = ", eltype(c32.coefs), ", value type = ", typeof(y), ", |Δ| vs Float64 proxy = ", abs(Float64(y) - c(SVector(0.25, 0.0))))
    g = ForwardDiff.derivative(s -> c32(SVector(s, 0.0f0)), 0.25f0)
    println("ForwardDiff on the Float32 proxy: ", typeof(g))
end

# ---------------------------------------------------------------------------------------------- AD
function ad_study(c, label)
    println("\n## AD through FastChebInterp (", label, ")")
    target = [blsprice(S0, strike(k), r, T, 0.23, d, true) for k in k12]
    loss(σ) = sum(abs2, [c(SVector(σ, k)) for k in k12] .- target)
    σ0 = 0.3
    gref = let s = 0.0
        for (k, tg) in zip(k12, target)
            v, g = chebgradient(c, SVector(σ0, k))
            s = @muladd s + 2 * (v - tg) * g[1]
        end
        s
    end
    tl = @belapsed $loss($σ0)
    @printf("loss: %.3g µs; analytic gradient (chebgradient): %.10e\n", 1e6 * tl, gref)
    out = Dict{String, Any}("loss_time" => tl, "gref" => gref)
    for (name, f) in (("ForwardDiff", () -> ForwardDiff.derivative(loss, σ0)), ("Zygote", () -> Zygote.gradient(loss, σ0)[1]))
        try
            g = f()
            t = @belapsed $f()
            @printf("%-12s works: %.10e (rel. diff %.1e), %.3g µs\n", name, g, abs(g - gref) / abs(gref), 1e6 * t)
            out[name] = (ok = true, g = g, t = t)
        catch e
            msg = first(split(sprint(showerror, e), '\n'), 3)
            println(name, " FAILS: ", join(msg, " | "))
            out[name] = (ok = false, msg = join(msg, " | "))
        end
    end
    return out
end

# ---------------------------------------------------------------------------------------------- main
function main()
    println("# Chebyshev proxy prototype, ", Dates_now())
    versioninfo()
    println("Threads: ", Threads.nthreads(), "; NSIM = ", NSIM)
    cf = study("Black-Scholes closed form (blsprice)", ClosedForm(), 0.1, 0.5; refs = [("closed form", closed_form_ref)], smile_param = 0.25)
    bs = MC(BlackScholesProcess, mc_seed)
    mcs = study("Black-Scholes MC, same seed at every node", bs, 0.1, 0.5; refs = [("same-seed MC", mc_ref(bs, identity)), ("closed form", closed_form_ref)], smile_param = 0.25, degrees = [4, 8, 12, 16, 24, 32])
    bsn = MC(BlackScholesProcess, mc_noseed)
    mcn = study("Black-Scholes MC, no fixed seed (new numbers at every node)", bsn, 0.1, 0.5; refs = [("closed form", closed_form_ref)], smile_param = 0.25, degrees = [4, 8, 12, 16, 24, 32])
    vg = MC(vg_model, mc_seed)
    vgs = study("Variance Gamma MC over σ ∈ [0.1, 0.4] (θ = -0.1, κ = 0.2), same seed", vg, 0.1, 0.4; refs = [("same-seed MC", mc_ref(vg, identity))], smile_param = 0.25, degrees = [4, 8, 12, 16, 24, 32])
    c32, = fit_proxy(ClosedForm(), 0.1, 0.5, 32)
    ad = ad_study(c32, "closed-form proxy, n = 32")
    cmc, = fit_proxy(bs, 0.1, 0.5, 16)
    ad2 = ad_study(cmc, "same-seed MC proxy, n = 16")
    partial_study()
    misc_study()
    # Coefficient decay along each dimension (n = 32, closed form and seeded/unseeded MC): max |c| per degree.
    println("\n## Coefficient decay, n = 32: max_j |c[i, j]| (σ degree i) and max_i |c[i, j]| (k degree j)")
    for (lab, inner) in (("closed form", ClosedForm()), ("MC same seed", bs), ("MC no seed", bsn))
        c, = fit_proxy(inner, 0.1, 0.5, 32)
        C = abs.(c.coefs)
        println(lab, " σ: ", join([@sprintf("%.1e", maximum(C[i, :])) for i = 1:4:33], " "))
        println(lab, " k: ", join([@sprintf("%.1e", maximum(C[:, j])) for j = 1:4:33], " "))
    end
    return (; cf, mcs, mcn, vgs, ad, ad2)
end

Dates_now() = string(Libc.strftime("%Y-%m-%d %H:%M UTC", time()))

main()
