# Heston on the market of the sample AdjointHestonModel of QuantLibAAD: the DAX of 5 July 2002 (A. Sepp, as in the Heston tests of QuantLib), 13 strikes × 8 expiries. The times of
# QuantLibAAD, how to build it, and why the two are not like for like (prices against volatilities in the objective) are in FinancialCalibrator.jl#65, which docs/src/comparison.md links.
#
# usage: julia --project=benchmark -t 1 benchmark/similar_packages.jl [1e-6 | 1024]     a tolerance or a number of terms of CosMethod; an idle machine, one process for each
using FinancialCalibrator, FinancialMonteCarlo, FinancialFFT, LinearAlgebra, Printf
import ForwardDiff, Zygote

const argument = get(ARGS, 1, "1e-6")
const method = CosMethod(something(tryparse(Int, argument), parse(Float64, argument)))

# the zero curve of QuantLib: linear in time between its dates, Actual/365
const days = [13, 41, 75, 165, 256, 345, 524, 703]
const curve_times, curve_rates = [0; days] ./ 365, [0.0357, 0.0357, 0.0349, 0.0341, 0.0355, 0.0359, 0.0368, 0.0386, 0.0401]
function zero_rate(t)
    i = clamp(searchsortedlast(curve_times, t), 1, length(curve_times) - 1)
    w = min((t - curve_times[i]) / (curve_times[i+1] - curve_times[i]), 1)
    return (1 - w) * curve_rates[i] + w * curve_rates[i+1]
end
# the expiries of its quotes are whole weeks
const maturities = [7 * floor(Int, (d + 3) / 7) / 365 for d in days]
const strikes = [3400.0, 3600, 3800, 4000, 4200, 4400, 4500, 4600, 4800, 5000, 5200, 5400, 5600]
# a row for each strike, a column for each expiry
const quoted = [
    0.6625 0.4875 0.4204 0.3667 0.3431 0.3267 0.3121 0.3121
    0.6007 0.4543 0.3967 0.3511 0.3279 0.3154 0.2984 0.2921
    0.5084 0.4221 0.3718 0.3327 0.3155 0.3027 0.2919 0.2889
    0.4541 0.3869 0.3492 0.3149 0.2963 0.2926 0.2819 0.2800
    0.4060 0.3607 0.3330 0.2999 0.2887 0.2811 0.2751 0.2775
    0.3726 0.3396 0.3108 0.2781 0.2788 0.2722 0.2661 0.2686
    0.3550 0.3277 0.3012 0.2781 0.2781 0.2661 0.2661 0.2681
    0.3428 0.3209 0.2958 0.2740 0.2688 0.2627 0.2580 0.2620
    0.3302 0.3062 0.2799 0.2631 0.2573 0.2533 0.2504 0.2544
    0.3343 0.2959 0.2705 0.2540 0.2504 0.2464 0.2448 0.2462
    0.3460 0.2845 0.2624 0.2463 0.2425 0.2385 0.2373 0.2422
    0.3857 0.2860 0.2578 0.2399 0.2357 0.2327 0.2312 0.2351
    0.3976 0.2860 0.2607 0.2356 0.2297 0.2268 0.2241 0.2320
]
const spot, zero_rates = 4468.17, zero_rate.(maturities)
curve(rates) = ZeroRate(ImpliedCurve(rates, maturities))
const all_quotes = EuropeanOptionSurface(maturities, fill(strikes, 8), [strikes .>= spot * exp(r * T) for (r, T) in zip(zero_rates, maturities)])
const und, rate = Underlying(spot, 0.0), curve(zero_rates)
const surface, vols = reliable_quotes(und, rate, all_quotes, vec(quoted))
# the start of QuantLib (θ 0.1, κ 1, σ 0.5, ρ -0.5, v₀ 0.1)
const start = HestonProcess(0.5, sqrt(0.1), 0.0, 1.0, -0.5, 0.1)

milliseconds(t) = @sprintf("%.1f ms", 1e3 * t)
# the first call compiles; then the fastest of n
best(f; n = 5) = (r = f(); (r, minimum(@elapsed(f()) for _ = 1:n)))

parameters(model) = collect(get_parameters(model))
fit(from, v) = parameters(calibrate(from, und, rate, method, surface, v).model)
println("$method, $(length(vols)) of $(length(quoted)) quotes, FinancialCalibrator $(pkgversion(FinancialCalibrator)), Julia $VERSION, $(Threads.nthreads()) thread")

result, time_start = best(() -> calibrate(start, und, rate, method, surface, vols))
const fitted = result.model
println("calibration: ", milliseconds(time_start), ", converged ", result.diagnostics.converged, @sprintf(", RMSE %.2e in volatility", norm(result.diagnostics.volatilities .- vols) / sqrt(length(vols))), "\n  ", fitted)
_, time_solution = best(() -> fit(fitted, vols))
println("calibration from its solution: ", milliseconds(time_solution))

# what QuantLibAAD differentiates: one number of the calibrated model, in the spot, the rates and the quotes
const n = length(vols)
number(x) = sum(parameters(calibrate(fitted, Underlying(x[n+1], 0.0), curve(x[(n+2):end]), method, surface, x[1:n]).model))
const x₀ = [vols; spot; zero_rates]
g, time_gradient = best(() -> Zygote.gradient(number, x₀)[1])
println("one number in the $(length(x₀)) inputs of the market, Zygote: ", milliseconds(time_gradient), ", with the calibration from its solution")
one_chunk = ForwardDiff.JacobianConfig(v -> fit(fitted, v), vols, ForwardDiff.Chunk{n}())
J, time_jacobian = best(() -> ForwardDiff.jacobian(v -> fit(fitted, v), vols, one_chunk, Val(false)))
println("every parameter in the $n quotes, ForwardDiff in one chunk: ", milliseconds(time_jacobian), @sprintf(", relative difference to Zygote %.0e", norm(vec(sum(J; dims = 1)) - g[1:n]) / norm(g[1:n])))

# a new calibration for each quote, moved both ways
moved(j, h) = fit(fitted, vols .+ h .* (eachindex(vols) .== j))
bumped, time_bumped = best(() -> reduce(hcat, [(moved(j, 1e-5) .- moved(j, -1e-5)) ./ 2e-5 for j = 1:n]); n = 1)
println("every quote moved and calibrated again: ", milliseconds(time_bumped), @sprintf(", relative difference to the derivatives %.0e", norm(bumped - J) / norm(J)))
