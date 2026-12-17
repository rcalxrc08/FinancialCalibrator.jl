# The benchmarks of the home page, measured on the author's laptop and saved in src/assets/benchmarks.toml, which
# docs/figures.jl draws: timings are not taken on the documentation runner, whose hardware changes and has no GPU.
# Run in an environment with the package and the methods (CUDA is optional; without a GPU the device rows are skipped):
#
#   using Pkg; Pkg.activate(temp = true); Pkg.develop(path = "."); Pkg.add(["FinancialFFT", "FinancialMonteCarlo", "ForwardDiff", "Optim", "CUDA", "Adapt", "TOML"])
#   include("docs/benchmarks.jl")
#
# Every timing is the median of several runs after one run that compiles.
using FinancialCalibrator, FinancialMonteCarlo, FinancialFFT, ForwardDiff, Optim, Statistics, TOML, Dates

median_time(f; runs = 5) = (f(); median([@elapsed(f()) for _ = 1:runs]))
rmse_bp(res) = 1e4 * sqrt(2 * res.OptimalValue / count(!isnan, flatview(res.ModelVolatility)))

und, mkt = adapter(retriever(CalibrationID("Dax", "22Aug2016", "EUR"), IOFileInputStrategy()))

models = ["Black–Scholes" => BlackScholesProcess(0.2), "Merton" => MertonProcess(0.2, 0.5, -0.1, 0.2), "Kou" => KouProcess(0.2, 0.5, 0.4, 10.0, 15.0), "Variance Gamma" => VarianceGammaProcess(0.2, -0.03, 0.16), "NIG" => NormalInverseGaussianProcess(0.2, -0.03, 0.16), "Heston" => HestonProcess(0.3, 0.2, 0.0, 1.0, -0.5, 0.04)]

# 1. Method settings (#10): the largest implied volatility error over the quotes of the loss against a converged
# reference, and the cost of one loss, for each model at two points: its starting point and the optimum that calibrate
# reaches from it with the recommended method. Both matter: a calibration walks to parameters the start does not
# show, Kou to p -> 0 and λ₊ -> 1, where the Chernoff range of COS grows to [-4, 32] (a bound of L / λ₊ that
# ignores how rare the up jumps are) and CosMethod(512) is 43 bp off; LBFGS then needs 1000 iterations and 50000
# evaluations (128 s) instead of 1 s. The reference is a Lewis quadrature of a range wide enough for Variance Gamma,
# whose characteristic function decays only as a power at the short maturities (2e-8 at its optimum, against
# CosMethod(16384) and a Lewis range of 12800). The recommended setting of each model is the cheapest one at about
# 1e-6 or below (0.01 bp) at both points whose derivatives are those of its prices: not COS for Variance Gamma and
# NIG, whose truncation range is held constant under differentiation (FinancialFFT.jl#64), a derivative error of 4e-5
# for Variance Gamma with CosMethod(1024).
reference = LewisMethod(3200.0, 512001)
# The tolerance forms (FinancialFFT 0.9, 0.10) choose the size per maturity from a price tolerance ε, in the units of the
# prices (DAX: S0 ≈ 10514, so ε = 1e-4 is 1e-8 of the spot; the volatility error is about ε / vega): no tuning.
# CosMethod(ε) chooses it at every loss; LewisMethod(ε) once, in the cache of the loss, at the parameters the cache is
# built with, and calibrate chooses it again at its optimum (#47): so each point is priced with the cache of its own
# parameters. Where ε needs more than N_max nodes (Lewis on Variance Gamma, whose characteristic function decays as a
# power), the cell says so.
settings = [CosMethod(128), CosMethod(256), CosMethod(512), CosMethod(1024), CosMethod(2048), LewisMethod(100.0, 1001), LewisMethod(100.0, 2001), LewisMethod(100.0, 4001), LewisMethod(200.0, 4001), LewisMethod(400.0, 8001), LewisMethod(800.0, 16001), CosMethod(1e-4), CosMethod(1e-6), LewisMethod(1e-4), LewisMethod(1e-6), CarrMadanLewisMethod(400.0, 14), CarrMadanMethod(400.0, 14)]
method_name(m::CosMethod{<:FinancialFFT.CosTerms}) = "CosMethod($(m.grid.N))"
method_name(m::LewisMethod{<:FinancialFFT.QuadratureGrid}) = "LewisMethod($(round(Int, m.grid.A)), $(m.grid.N))"
method_name(m::Union{CosMethod{<:FinancialFFT.CosTolerance}, LewisMethod{<:FinancialFFT.QuadratureTolerance}}) = "$(nameof(typeof(m)))($(m.grid.ε))"
method_name(m::CarrMadanLewisMethod) = "CarrMadanLewisMethod(400, 14)"
method_name(m::CarrMadanMethod) = "CarrMadanMethod(400, 14)"
recommended = Dict("Black–Scholes" => CosMethod(256), "Merton" => CosMethod(256), "Kou" => LewisMethod(200.0, 4001), "Variance Gamma" => LewisMethod(800.0, 16001), "NIG" => LewisMethod(400.0, 8001), "Heston" => CosMethod(512))
setting_rows = Dict{String, Any}[]
for (name, model) in models
    start = FinancialMonteCarlo.parameter_vector(FinancialMonteCarlo.get_parameters(model))
    optimum = calibrate(model, und, recommended[name], mkt).OptimalParam
    exact = [FinancialCalibrator.vol_errors(p, model, und, reference, mkt) for p in (start, optimum)]
    for method in settings
        # a tolerance that needs more than N_max nodes throws an ArgumentError: no error, no time
        caches = try
            cache_at(p) = FinancialCalibrator.loss_cache(FinancialMonteCarlo.set_parameters!(model, p), und, method, mkt)
            c = (cache_at(start), cache_at(optimum))
            FinancialCalibrator.loss(start, model, method, mkt, c[1])
            FinancialCalibrator.loss(optimum, model, method, mkt, c[2])
            c
        catch err
            err isa ArgumentError || rethrow()
            nothing
        end
        if caches === nothing
            push!(setting_rows, Dict("model" => name, "method" => method_name(method), "max_vol_error_start" => Inf, "max_vol_error_optimum" => Inf, "loss_ms" => Inf, "recommended" => false))
            println(name, " ", method_name(method), ": more than N_max nodes")
            continue
        end
        # Inf where the method gives a price that is not positive (COS(128) at the Kou optimum)
        max_error(p, e, cache) =
            try
                maximum(abs, FinancialCalibrator.vol_errors(p, model, method, mkt, cache) - e)
            catch err
                err isa DomainError || rethrow()
                Inf
            end
        err_start, err_optimum = [max_error(p, e, c) for (p, e, c) in zip((start, optimum), exact, caches)]
        t_loss = median_time(() -> FinancialCalibrator.loss(start, model, method, mkt, caches[1]); runs = 20)
        push!(setting_rows, Dict("model" => name, "method" => method_name(method), "max_vol_error_start" => err_start, "max_vol_error_optimum" => err_optimum, "loss_ms" => 1e3 * t_loss, "recommended" => method == recommended[name]))
        println(name, " ", method_name(method), ": ", round(err_start; sigdigits = 2), " / ", round(err_optimum; sigdigits = 2), ", ", round(1e3 * t_loss; digits = 2), " ms")
    end
end

# 2. Optimizers: the first stage of calibrate, followed by the same Levenberg–Marquardt polish, with the recommended
# method of each model
optimizers = ["NelderMead" => NelderMead(), "LBFGS" => LBFGS(), "BFGS" => BFGS()]
optimizer_rows = Dict{String, Any}[]
for (name, model) in models, (opt_name, opt) in optimizers
    method = recommended[name]
    res = calibrate(model, und, method, mkt, opt)
    t = median_time(() -> calibrate(model, und, method, mkt, opt))
    push!(optimizer_rows, Dict("model" => name, "optimizer" => opt_name, "method" => method_name(method), "seconds" => t, "rmse_bp" => rmse_bp(res), "parameters" => res.OptimalParam))
    println(name, " ", opt_name, ": ", round(t; digits = 3), " s, ", round(rmse_bp(res); digits = 2), " bp")
end

# 3. Pricing engines: Heston, the same surface, three Fourier methods, each at a size accurate to 1e-7 or below, or
# the floor of its method (Carr–Madan: about 1e-6, see the settings)
engines = ["CosMethod(512)" => CosMethod(512), "LewisMethod(200, 4001)" => LewisMethod(200.0, 4001), "CarrMadanLewisMethod(400, 14)" => CarrMadanLewisMethod(400.0, 14)]
engine_rows = Dict{String, Any}[]
heston = last(models[end])
for (name, method) in engines
    cache = FinancialCalibrator.loss_cache(heston, und, method, mkt)
    p = FinancialMonteCarlo.parameter_vector(FinancialMonteCarlo.get_parameters(heston))
    t_loss = median_time(() -> FinancialCalibrator.loss(p, heston, method, mkt, cache); runs = 50)
    res = calibrate(heston, und, method, mkt)
    t = median_time(() -> calibrate(heston, und, method, mkt))
    push!(engine_rows, Dict("engine" => name, "loss_ms" => 1e3 * t_loss, "calibration_seconds" => t, "rmse_bp" => rmse_bp(res)))
    println(name, ": loss ", round(1e3 * t_loss; digits = 2), " ms, calibration ", round(t; digits = 3), " s")
end

# 4. Scaling: one loss on a single smile of n strikes (Black–Scholes, CosMethod(4096)), on the host and on the device
function smile_market(n, ::Type{T}) where {T}
    strikes = collect(range(T(60), T(160); length = n))
    vols = permutedims(T(0.2) .+ T(0.1) .* (strikes ./ 100 .- 1) .^ 2)
    return MarketData(T[1], [Date(2027)], T[0.01], strikes, vols)
end
sizes = [12, 50, 200, 500, 1000, 2000, 5000]
bs(T) = BlackScholesProcess(T(0.2))
bs_und(T) = Underlying(T(100), T(0))
host_ms(n, T) = (m = smile_market(n, T); c = FinancialCalibrator.loss_cache(bs(T), bs_und(T), CosMethod(4096), m; min_vega = 0); 1e3 * median_time(() -> FinancialCalibrator.loss(T[0.21], bs(T), CosMethod(4096), m, c); runs = 20))
scaling = Dict{String, Any}("strikes" => sizes, "host_float64_ms" => [host_ms(n, Float64) for n in sizes])
gpu = try
    @eval using CUDA, Adapt
    Base.invokelatest(() -> CUDA.functional())
catch
    false
end
if gpu
    device_ms(n, T) = Base.invokelatest() do
        m = Adapt.adapt(CUDA.CuArray, smile_market(n, T))
        c = FinancialCalibrator.loss_cache(bs(T), bs_und(T), CosMethod(4096), m; min_vega = 0)
        1e3 * median_time(() -> (FinancialCalibrator.loss(T[0.21], bs(T), CosMethod(4096), m, c); CUDA.synchronize()); runs = 20)
    end
    scaling["device_float64_ms"] = [device_ms(n, Float64) for n in sizes]
    scaling["device_float32_ms"] = [device_ms(n, Float32) for n in sizes]
    scaling["device"] = Base.invokelatest(() -> CUDA.name(CUDA.device()))
end
println(scaling)

benchmarks = Dict("measured" => string(today()), "cpu" => strip(Sys.cpu_info()[1].model), "threads" => Threads.nthreads(), "julia" => string(VERSION), "surface" => "DAX, 22 August 2016: 9 maturities × 12 strikes, 99 quotes in the loss", "optimizers" => optimizer_rows, "settings" => setting_rows, "engines" => engine_rows, "scaling" => scaling)
open(joinpath(@__DIR__, "src", "assets", "benchmarks.toml"), "w") do io
    TOML.print(io, benchmarks; sorted = true)
end
