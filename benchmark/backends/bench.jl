# One case per process:  julia --project=. bench.jl SCENARIO ARRAYS PART ARGS...
#   SCENARIO  slnm (ShiftedProcess(LogNormalMixture), AnalyticMethod, 4 parameters)
#             vg15 (VarianceGamma, LewisMethod(100, 4001), 3 maturities × 5 strikes: the 15-quote table of the docs)
#             vg   (VarianceGamma, LewisMethod(100, 4001), 3 parameters)
#             heston (Heston, CosMethod(1024), 4 free parameters, λ fixed)
#             big  (Heston, CosMethod(1024), 4 maturities × 500 strikes)
#   ARRAYS    dax64 (host, Float64, the DAX underlying with its dividend curve; not for big)
#             host64 | host32 | dev64 | dev32  (flat dividend, so that the same data go to the GPU)
#   PART      A <backend>                   gradient of the loss and Jacobian of its errors in the variables
#             B <autodiff> <polish> <opt>   calibrate with these CalibrationSettings, opt NM or LBFGS
#             C <outer> <conditions> <x> <y> gradient of w' p* through calibrate in the market inputs
#             J <backend>                   full Jacobian ∂p*/∂x of the calibrated parameters in the market inputs
# The market inputs x: on the host the quotes, the spot, the dividends and the rates; on the device the quotes.
# Quotes are synthetic (a known model on the DAX strikes and maturities): a well-conditioned optimum.
using FinancialCalibrator, FinancialClosedForms, FinancialMonteCarlo, FinancialFFT, Optim, LinearAlgebra, Printf
import ForwardDiff, Zygote, Mooncake, Enzyme
import DifferentiationInterface as DI
using ADTypes
const FC = FinancialCalibrator;
const FMC = FinancialMonteCarlo
const scen, arrays, part = ARGS[1], ARGS[2], ARGS[3]
const device = startswith(arrays, "dev")
if device
    using CUDA, Adapt
end
const T = endswith(arrays, "32") ? Float32 : Float64
backend(name) = name == "FD" ? AutoForwardDiff() : name == "Zygote" ? AutoZygote() : name == "Mooncake" ? AutoMooncake(; config = nothing) : name == "EnzymeR" ? AutoEnzyme(; mode = Enzyme.Reverse, function_annotation = Enzyme.Const) : name == "EnzymeF" ? AutoEnzyme(; mode = Enzyme.Forward, function_annotation = Enzyme.Const) : error(name)
sync() = device ? CUDA.synchronize() : nothing

const market_dax = adapter(retriever(CalibrationID("Dax", "22Aug2016", "EUR"), IOFileInputStrategy()))
# the numbers of a curve at the maturities, and the underlying and the zero rate with them
at_maturities(curve, T) = [FMC.integral(curve, t) / t for t in T]
underlying(S0, dividends, T) = Underlying(S0, FMC.ImpliedCurve(dividends, T))
zero_rate(rates, T) = ZeroRate(FMC.ImpliedCurve(rates, T))
# the options out of the money, from the strikes of each maturity
function options(und, rate, Ts, strikes)
    forward(t) = und.S0 * exp(FMC.integral(rate.r, t) - FMC.integral(und.d, t))
    return FMC.EuropeanOptionSurface(Ts, strikes, [k .>= forward(t) for (t, k) in zip(Ts, strikes)])
end
# (; und, rate, surface, vols) in the number type T, with the quotes of a known model
function build(::Type{T}) where {T}
    dax = market_dax
    S0 = T(dax.und.S0)
    und = arrays == "dax64" ? dax.und : Underlying(S0, T(FC.implied_dividend(dax.und, 1.0)))
    rate, surface = if scen == "vg15"
        # the table of docs/src/backends.md: 3 maturities × 5 strikes around the spot
        r, Ts = ZeroRate(T(0)), T[0.5, 1.0, 2.0]
        r, options(und, r, Ts, fill(collect(range(T(0.8) * S0, T(1.2) * S0; length = 5)), 3))
    elseif scen == "big"
        r, Ts = ZeroRate(T(0)), T[0.5, 1.0, 1.5, 2.0]
        r, options(und, r, Ts, fill(collect(range(T(0.6) * S0, T(1.6) * S0; length = 500)), 4))
    else
        Ts = dax.surface.T
        r = zero_rate(T.(at_maturities(dax.rate.r, Ts)), T.(Ts))
        r, options(und, r, T.(Ts), [T.(k) for k in dax.surface.K])
    end
    method, truth, model = if scen == "slnm"
        AnalyticMethod(), ShiftedProcess(LogNormalMixture(T.((0.15, 0.3)), T.((0.6,))), T(0.1)), ShiftedProcess(LogNormalMixture(T.((0.2, 0.35)), T.((0.5,))), T(0.05))
    elseif scen in ("vg", "vg15")
        LewisMethod(T(100), 4001), VarianceGammaProcess(T(0.2), T(-0.1), T(0.2)), VarianceGammaProcess(T(0.25), T(-0.05), T(0.3))
    else
        CosMethod(1024), HestonProcess(T(0.3), T(0.2), T(0), T(1.5), T(-0.6), T(0.04)), HestonProcess(T(0.25), T(0.25), T(0), T(1.0), T(-0.5), T(0.05))
    end
    # without the quotes that move the price too little, then the quotes of the known model
    surface, _ = reliable_quotes(und, rate, surface, fill(T(0.2), length(flatview(surface.K))))
    vols = implied_vols(und, rate, surface, flatview(pricer(truth, und, rate, method, surface)))
    return method, truth, model, (; und, rate, surface, vols)
end
const method, truth, model, mkt_host = build(T)
const mkt = device ? merge(mkt_host, (surface = Adapt.adapt(CuArray, mkt_host.surface), vols = CuArray(mkt_host.vols))) : mkt_host
# the Float64 host problem with the same data, for the references of C and J
const methodh, _, modelh, mh = T == Float64 ? (method, truth, model, mkt_host) : build(Float64)
method_of(m) = m === mkt ? method : methodh
fmt(t) = t < 1e-3 ? @sprintf("%.1f μs", 1e6t) : t < 1 ? @sprintf("%.2f ms", 1e3t) : @sprintf("%.2f s", t)
function timed(f; n = 0)
    first_ = @elapsed (r = f(); sync())
    second = @elapsed (f(); sync())
    n == 0 && (n = second < 0.005 ? 200 : second < 0.2 ? 20 : second < 2 ? 5 : 2)
    best = min(second, minimum(@elapsed((f(); sync())) for _ = 1:n))
    return r, first_, best
end
failmsg(e) = "FAIL " * replace(first(split(sprint(showerror, e), '\n')), '|' => '/')[1:min(end, 110)]
const p = FC.default_parametrization(model)
const x0 = p.from_params(FMC.get_parameters(model))
params_of(m) = FMC.parameter_vector(FMC.get_parameters(m))
calibrated(model, m, settings...) = calibrate(model, m.und, m.rate, method_of(m), m.surface, m.vols, settings...)
const cache = FC.loss_cache(model, mkt.und, mkt.rate, method, FC.QuotedMarket(mkt.und, mkt.rate, mkt.surface, mkt.vols))
const nq = length(mkt.vols)
tag = "$scen | $arrays | $part | nq $nq"

if part == "A"
    b = backend(ARGS[4])
    L(x) = FC.loss(p.to_params(x), model, cache)
    E(x) = FC.quote_errors(p.to_params(x), model, cache, mkt.vols)
    gref = ForwardDiff.gradient(L, x0)
    Jref = Array(ForwardDiff.jacobian(E, x0))
    _, _, tv = timed(() -> L(x0))
    for (what, f, ref, op) in (("loss gradient", L, gref, DI.gradient), ("errors Jacobian", E, Jref, DI.jacobian))
        res = try
            prep = what == "loss gradient" ? DI.prepare_gradient(f, b, x0) : DI.prepare_jacobian(f, b, x0)
            g, t1, t = timed(() -> op(f, prep, b, x0))
            err = norm(Array(g) - ref) / norm(ref)
            @sprintf("first %s | run %s | err %.0e", fmt(t1), fmt(t), err)
        catch e
            failmsg(e)
        end
        println("RES | $tag | ", ARGS[4], " | ", what, " | ", res, " | value ", fmt(tv))
    end
elseif part == "B"
    a, pb = backend(ARGS[4]), backend(ARGS[5])
    opt = ARGS[6] == "NM" ? NelderMead() : LBFGS()
    res = try
        cal, t1, t = timed(() -> calibrated(model, mkt, CalibrationSettings(; optimizer = opt, autodiff = a, polish_backend = pb)); n = 3)
        perr = norm(params_of(cal.model) - params_of(truth)) / norm(params_of(truth))
        @sprintf("first %s | run %s | loss %.1e | param err %.0e", fmt(t1), fmt(t), cal.diagnostics.loss, perr)
    catch e
        failmsg(e)
    end
    println("RES | $tag | autodiff ", ARGS[4], " polish ", ARGS[5], " ", ARGS[6], " | ", res)
elseif part in ("C", "J")
    np = length(params_of(model))
    w = T.(collect(1:np))
    # the market inputs of a market, and the calibrated parameters as a function of them, starting from a model
    inputs(m) = device ? m.vols : [m.vols; m.und.S0; at_maturities(m.und.d, m.surface.T); at_maturities(m.rate.r, m.surface.T)]
    function parameters_at(x, start, m, settings...)
        n, Ts = length(m.vols), m.surface.T
        k = length(Ts)
        und, rate, vols = device ? (m.und, m.rate, x) : (underlying(x[n+1], x[(n+2):(n+1+k)], Ts), zero_rate(x[(n+2+k):end], Ts), x[1:n])
        return params_of(calibrate(start, und, rate, method_of(m), m.surface, vols, settings...).model)
    end
    v0 = inputs(mkt)
    # the reference, on the Float64 host problem: ForwardDiff outside (default chunk), Zygote on the big surface
    xh = inputs(mh)
    solutionh = calibrated(modelh, mh).model
    fh(x) = parameters_at(x, solutionh, mh)
    big = scen == "big"
    calibrated(model, mkt)   # one calibration: the first call below is the compilation of the derivatives
    # Each timing includes the calibration from `model`. A reverse backend calibrates once; ForwardDiff once for each chunk of inputs, so it starts
    # from the solution, calibrated first. The default chunk: one for all the inputs hits a cliff of DifferentiationInterface's batched pushforward with
    # ImplicitDifferentiation 0.9.5 (2026-12-10: 8 → 88 ms on the mixture; 234 s to compile 100 tangents)
    start_for(outer) = outer == "FD" ? calibrated(model, mkt).model : model
    if part == "C"
        outer, cb, xb, yb = ARGS[4], backend(ARGS[5]), backend(ARGS[6]), backend(ARGS[7])
        gref = big ? Zygote.gradient(x -> dot(Float64.(w), fh(x)), xh)[1] : ForwardDiff.gradient(x -> dot(Float64.(w), fh(x)), xh)
        res = try
            settings = CalibrationSettings(; conditions_backend = cb, implicit_backends = (x = xb, y = yb))
            function grad()
                start = start_for(outer)
                f(x) = dot(w, parameters_at(x, start, mkt, settings))
                return outer == "FD" ? ForwardDiff.gradient(f, v0) : DI.gradient(f, backend(outer), v0)
            end
            g, t1, t = timed(grad; n = 3)
            @sprintf("first %s | run %s | err %.0e", fmt(t1), fmt(t), norm(Array(g) - gref) / norm(gref))
        catch e
            failmsg(e)
        end
        println("RES | $tag | outer ", ARGS[4], " cond ", ARGS[5], " x ", ARGS[6], " y ", ARGS[7], " | ", res)
    else
        Jref = big ? Zygote.jacobian(fh, xh)[1] : ForwardDiff.jacobian(fh, xh)
        bname = ARGS[4]
        res = try
            function jac()
                start = start_for(bname)
                pstar(x) = parameters_at(x, start, mkt)
                return bname == "FD" ? ForwardDiff.jacobian(pstar, v0) : DI.jacobian(pstar, backend(bname), v0)
            end
            J, t1, t = timed(jac; n = 3)
            @sprintf("first %s | run %s | err %.0e", fmt(t1), fmt(t), norm(Array(J) - Jref) / norm(Jref))
        catch e
            failmsg(e)
        end
        println("RES | $tag | jacobian ", bname, " | ", res)
    end
end
