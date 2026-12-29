# Where the time goes, from the market data to the sensitivities of an exotic, for each AD backend: the chain cut into stages.
#   julia --project=benchmark/backends benchmark/backends/stages.jl MODEL BACKEND [STAGE,STAGE...]
#     MODEL    heston (CosMethod(1e-6)) | vg (CosMethod(1e-4)) | mixture (AnalyticMethod)
#     BACKEND  FD | Zygote | Mooncake | EnzymeR | EnzymeF
#     STAGE    all by default, by number:
#       1 implied volatilities of the 99 quotes, in the prices
#       2 characteristic exponent at the frequencies of one maturity, in the parameters        (not the mixture)
#       3 prices of one smile, in the parameters: 2, the range and the cosine sums             (one maturity)
#       4 prices of every maturity, in the variables of the calibration
#       5 the loss: 4 and 1
#       6 the calibration, `autodiff` of the optimizer = BACKEND, the polish with ForwardDiff (the default)
#      11 the calibration, the Jacobian of the polish with BACKEND too
#       7 the calibrated parameters in the market inputs (implicit function), the calibration already done
#       8 the exotic (Asian option by Monte Carlo) in the parameters, the spot and the two curves
#       9 the chain with BACKEND outside: 7 and 8 composed, gradient in every market input
#      10 sensitivities(f, calibration; autodiff = BACKEND)
# A row: first call (compiles), time of an unprepared call, minimum prepared, bytes, the same for the value alone, error against
# ForwardDiff. QUICK=1: few paths and repetitions, to check that the script works. One process for each model and backend, on an idle machine:
#   for m in heston vg mixture; do for b in FD Zygote Mooncake EnzymeR EnzymeF; do julia ... stages.jl $m $b | grep "^RES\|^INFO"; done; done
# The source of the table of docs/src/backends.md, "From the market to an exotic".
using FinancialCalibrator, FinancialClosedForms, FinancialMonteCarlo, FinancialFFT, FinancialToolbox, LinearAlgebra, Printf
import ForwardDiff
import DifferentiationInterface as DI
using ADTypes
const FC, FMC = FinancialCalibrator, FinancialMonteCarlo
const scen, bname = ARGS[1], ARGS[2]
const stages = length(ARGS) > 2 ? parse.(Int, split(ARGS[3], ',')) : collect(1:11)
const QUICK = haskey(ENV, "QUICK")
# only the package that is measured: the others would invalidate and slow down the first calls
bname == "Zygote" && @eval import Zygote
bname == "Mooncake" && @eval import Mooncake
startswith(bname, "Enzyme") && @eval import Enzyme
const ENZYME_MODE = startswith(bname, "Enzyme") ? (bname == "EnzymeR" ? @eval(Enzyme.Reverse) : @eval(Enzyme.Forward)) : nothing
enzyme(mode) = AutoEnzyme(; mode, function_annotation = @eval(Enzyme.Const))
const backend = bname == "FD" ? AutoForwardDiff() : bname == "Zygote" ? AutoZygote() : bname == "Mooncake" ? AutoMooncake(; config = nothing) : enzyme(ENZYME_MODE)
# for the calls that Enzyme refuses without it
const backend_ra = startswith(bname, "Enzyme") ? enzyme(@eval(Enzyme.set_runtime_activity)(ENZYME_MODE)) : nothing

const und, dax = adapter(retriever(CalibrationID("Dax", "22Aug2016", "EUR"), IOFileInputStrategy()))
const method, truth, model = if scen == "mixture"
    AnalyticMethod(), LogNormalMixture((0.15, 0.3), (0.6,)), LogNormalMixture((0.2, 0.35), (0.5,))
elseif scen == "vg"
    CosMethod(1e-4), VarianceGammaProcess(0.2, -0.1, 0.2), VarianceGammaProcess(0.25, -0.05, 0.3)
else
    CosMethod(1e-6), HestonProcess(0.3, 0.2, 0.0, 1.5, -0.6, 0.04), HestonProcess(0.25, 0.25, 0.0, 1.0, -0.5, 0.05)
end
params_of(m) = FMC.parameter_vector(FMC.get_parameters(m))
# the quotes of a known model on the strikes of the DAX surface: a well conditioned optimum
const mkt = let c = FC.loss_cache(truth, und, method, dax), v = copy(flatview(dax.Volatility))
    v[c.flat.positions] .= FC.vol_errors(params_of(truth), truth, method, dax, c; vols = zero(v))
    MarketData(dax.TimeToMaturity, dax.MaturityDates, dax.ZeroRates, dax.Strikes, [v[FC.quote_range(dax, i)] for i in eachindex(dax.Volatility)])
end
const cache = FC.loss_cache(model, und, method, mkt)
const par = FC.default_parametrization(model)
const y0 = par.from_params(FMC.get_parameters(model))

fmt(t) = isnan(t) ? "-" : t < 1e-3 ? @sprintf("%.1f μs", 1e6t) : t < 1 ? @sprintf("%.2f ms", 1e3t) : @sprintf("%.2f s", t)
# the minimum over about `budget` seconds
function best(f; budget = QUICK ? 0.2 : 3.0)
    f()
    once = max(@elapsed(f()), 1e-7)
    inner = max(1, floor(Int, 1e-4 / once))
    n = clamp(floor(Int, budget / (inner * once)), QUICK ? 1 : 5, 10_000)
    t = once
    for _ = 1:n
        t = min(t, @elapsed(for _ = 1:inner
            f()
        end) / inner)
    end
    return t
end
message(e) = first(replace(first(split(sprint(showerror, e), '\n')), '|' => '/'), 150)
row(stage, what, first_, unprepared, warm, bytes, value, err, note = "") = (println(join(("RES", scen, bname, stage, what, "first " * fmt(first_), "unprepared " * fmt(unprepared), "warm " * fmt(warm), "bytes " * Base.format_bytes(bytes), "value " * fmt(value), "ratio " * (isnan(value) || isnan(warm) ? "-" : @sprintf("%.1f", warm / value)), @sprintf("err %.0e", err), note), " | ")); flush(stdout))
fail(stage, what, e) = (println("RES | $scen | $bname | $stage | $what | FAIL ", typeof(e), " ", message(e)); flush(stdout))

function gradient_stage(stage, what, f, x)
    stage in stages || return
    for (b, note) in ((backend, ""), (backend_ra, "runtime activity"))
        b === nothing && continue
        try
            value = best(() -> f(x))
            first_ = @elapsed g = DI.gradient(f, b, x)
            unprepared = best(() -> DI.gradient(f, b, x))
            prep = DI.prepare_gradient(f, b, x)
            warm = best(() -> DI.gradient(f, prep, b, x))
            DI.gradient(f, prep, b, x)
            bytes = @allocated DI.gradient(f, prep, b, x)
            ref = ForwardDiff.gradient(f, x)
            row(stage, what, first_, unprepared, warm, bytes, value, norm(g - ref) / norm(ref), note)
            return
        catch e
            fail(stage, what * (note == "" ? "" : " ($note)"), e)
        end
    end
end

# 1
const prices0 = FC.prices_in_loss(FC.loss_method(cache), model, und.S0, cache, cache.flat)
implied(prices) = (flat = cache.flat; sum(abs2, blsimpv.(cache.S0, flat.strikes, flat.rates, flat.maturities, prices, flat.dividends, flat.is_call)))
gradient_stage(1, "implied volatilities", implied, prices0)

# 2, 3: the maturity in the middle, with the size that the plan chose for it
if scen != "mixture"
    global const i_mid = cache.active[cld(length(cache.active), 2)]
    global const und_m, rate_m, smile_m = FC.maturity_market(cache, i_mid)
    global const fixed_m = FinancialFFT.cos_fixed_method(method, model, und_m, rate_m, smile_m)
    global const range_m = FinancialFFT.cos_range_and_terms(fixed_m.grid, model, und_m, rate_m, smile_m)
    global const u_m = collect(0:range_m[3]) .* (pi / (range_m[2] - range_m[1]))
    global const w_re, w_im = cos.(1:length(u_m)), sin.(1:length(u_m))
    println("INFO | $scen | maturity $(smile_m.T) | $(length(smile_m.K)) strikes | $(range_m[3]) terms")
    function exponent(p)
        m = FMC.with_parameters(model, p)
        ψ = @. FinancialFFT.characteristic_exponent_i(u_m * im, m, smile_m.T)
        return dot(w_re, real.(ψ)) + dot(w_im, imag.(ψ))
    end
    gradient_stage(2, "exponent, one maturity", exponent, params_of(model))
    global const w_smile = cos.(1:length(smile_m.K))
    one_smile(p) = dot(w_smile, vec(pricer(FMC.with_parameters(model, p), und_m, rate_m, fixed_m, smile_m)))
    gradient_stage(3, "prices, one maturity", one_smile, params_of(model))
end

# 4, 5: what the optimizer differentiates
const w_all = cos.(1:length(prices0))
all_prices(y) = dot(w_all, FC.prices_in_loss(FC.loss_method(cache), FMC.with_parameters(model, par.to_params(y)), FC.loss_spot(cache), cache, FC.loss_quotes(cache)))
gradient_stage(4, "prices, every maturity", all_prices, y0)
the_loss(y) = FC.loss(par.to_params(y), model, method, mkt, cache)
gradient_stage(5, "loss", the_loss, y0)

# 6, 11
for (stage, what, polish) in ((6, "calibration", AutoForwardDiff()), (11, "calibration, polish too", backend))
    (stage in stages && (stage == 6 || bname != "FD")) || continue
    try
        run() = calibrate(model, und, method, mkt; autodiff = backend, polish_backend = polish)
        first_ = @elapsed res = run()
        warm = best(run)
        row(stage, what, first_, NaN, warm, @allocated(run()), NaN, norm(res.OptimalParam - params_of(truth)) / norm(params_of(truth)))
    catch e
        fail(stage, what, e)
    end
end

# 7 to 10
if any(in(7:10), stages)
    global const calibration = init(CalibrationProblem(model, und, method, mkt))
    solve!(calibration)
    global const x0 = market_inputs(und, mkt)
    global const mc = MonteCarloConfiguration(QUICK ? 500 : 10_000, 50)
    global const option = AsianFixedStrikeOption(1.0, und.S0)
    global const Ts = mkt.TimeToMaturity
    global const n, m = length(x0) - 1 - 2 * length(Ts), length(Ts)
    exotic(model, und, rate) = pricer(model, und, rate, mc, option)
    global const p_star = Vector(calibrated_parameters(calibration, x0))
    global const k = length(p_star)
    global const w_p = cos.(1:k)
    implicit(x) = dot(w_p, calibrated_parameters(calibration, x))
    # the memo of the calibration keeps the byproduct: this is the derivative alone
    gradient_stage(7, "calibrated parameters", implicit, x0)
    price_at(p, spot, dividends, rates) = exotic(FMC.with_parameters(model, p), Underlying(spot, FMC.ImpliedCurve(dividends, Ts)), ZeroRate(FMC.ImpliedCurve(rates, Ts)))
    exotic_in_all(z) = price_at(z[1:k], z[k+1], z[(k+2):(k+1+m)], z[(k+2+m):end])
    gradient_stage(8, "exotic", exotic_in_all, [p_star; x0[(n+1):end]])
    chain(x) = price_at(calibrated_parameters(calibration, x), x[n+1], x[(n+2):(n+1+m)], x[(n+2+m):end])
    gradient_stage(9, "chain, backend outside", chain, x0)
    if 10 in stages
        for (b, note) in ((backend, ""), (backend_ra, "runtime activity"))
            b === nothing && continue
            try
                run() = sensitivities(exotic, calibration; autodiff = b)
                first_ = @elapsed s = run()
                warm = best(run)
                ref = ForwardDiff.gradient(chain, x0)
                g = [reduce(vcat, s.vols); s.spot; s.dividends; s.rates]
                row(10, "sensitivities", first_, NaN, warm, @allocated(run()), NaN, norm(g - ref) / norm(ref), note)
                break
            catch e
                fail(10, "sensitivities" * (note == "" ? "" : " ($note)"), e)
            end
        end
    end
end
