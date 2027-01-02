# Progress of a long run (~45 minutes): testsets report only when they end, so every file and testset logs its start
# with the time since the run began, and the log (a local run, Kaimon or CI) shows where a run is and what is slow.
# Loading the packages is timed too: on a fresh environment it precompiles for ~15 minutes before the first test.
const RUN_START = time()
function progress(name)
    @info "[$(round(Int, time() - RUN_START)) s] $name"
    flush(stderr)
end
progress("Loading the packages")

using Test
using FinancialCalibrator
using FinancialClosedForms
using Dates
using FinancialMonteCarlo
using FinancialFFT
using Random
using FinancialToolbox
using ForwardDiff
using Zygote
using Optim
using ADTypes: AutoFiniteDiff, AutoForwardDiff, AutoZygote
using LinearAlgebra
using Serialization: serialize, deserialize

const FC = FinancialCalibrator
progress("Packages loaded")

# a method without a pricer: the loss must not hide the MethodError
struct NoPricer <: FinancialMonteCarlo.AbstractMethod end
# a method whose derivatives fail where its values do not: the closed form, and a DomainError on dual numbers. The loss
# must not turn that into Inf and a zero gradient (#42).
struct DerivativeFails <: FinancialMonteCarlo.AbstractMethod end
failing_derivative(::ForwardDiff.Dual, _) = throw(DomainError(NaN, "a derivative that fails"))
failing_derivative(::Real, prices) = prices
FinancialMonteCarlo.pricer(model::BlackScholesProcess, und::FinancialMonteCarlo.AbstractUnderlying, r::FinancialMonteCarlo.AbstractZeroRateCurve, ::DerivativeFails, smile::FinancialMonteCarlo.EuropeanOptionSmile) = failing_derivative(model.σ, pricer(model, und, r, AnalyticMethod(), smile))

# a method whose lowest price is at the rounding of the spot: just above zero in plain floats, zero in the arithmetic of a
# derivative (dual numbers, the forward pass of Zygote), as the sums of a Fourier method can be. The loss is Inf there (#98).
struct PriceAtRounding <: FinancialMonteCarlo.AbstractMethod end
at_rounding(σ::ForwardDiff.Dual, prices) = vcat(σ - ForwardDiff.value(σ), prices[2:end])
at_rounding(::Real, prices) = vcat(1e-12, prices[2:end])
Zygote.@adjoint at_rounding(σ::Real, prices) = vcat(0.0, prices[2:end]), Δ -> (zero(σ), vcat(0.0, Δ[2:end]))
FinancialMonteCarlo.pricer(model::BlackScholesProcess, und::FinancialMonteCarlo.AbstractUnderlying, r::FinancialMonteCarlo.AbstractZeroRateCurve, ::PriceAtRounding, smile::FinancialMonteCarlo.EuropeanOptionSmile) = at_rounding(model.σ, pricer(model, und, r, AnalyticMethod(), smile))

# a method whose second derivatives are not those of its prices, as those of a series with too few terms can be (#88): the
# closed form, less a term whose value and first derivative are zero
struct WrongSecondDerivative <: FinancialMonteCarlo.AbstractMethod end
function FinancialMonteCarlo.pricer(model::BlackScholesProcess, und::FinancialMonteCarlo.AbstractUnderlying, r::FinancialMonteCarlo.AbstractZeroRateCurve, ::WrongSecondDerivative, smile::FinancialMonteCarlo.EuropeanOptionSmile)
    dσ = model.σ - FinancialToolbox.PrimalValues.innermost_value(model.σ)
    return pricer(model, und, r, AnalyticMethod(), smile) .- 1e3 * und.S0 * dσ^2 .* (smile.K .> und.S0)
end

# a method whose first derivatives are not those of its prices, as those of an inaccurate one are not: the closed form, plus a term whose value is zero
struct WrongDerivative <: FinancialMonteCarlo.AbstractMethod end
function FinancialMonteCarlo.pricer(model::BlackScholesProcess, und::FinancialMonteCarlo.AbstractUnderlying, r::FinancialMonteCarlo.AbstractZeroRateCurve, ::WrongDerivative, smile::FinancialMonteCarlo.EuropeanOptionSmile)
    dσ = model.σ - FinancialToolbox.PrimalValues.innermost_value(model.σ)
    return pricer(model, und, r, AnalyticMethod(), smile) .- 1e3 * und.S0 * dσ
end

# The DAX of 22 August 2016, (; und, rate, surface, vols, dates): the arguments of calibrate but the model and the method. Every quote with min_vega = 0.
dax(::Type{T} = Float64; min_vega = 1e-3) where {T} = adapter(retriever(CalibrationID("Dax", "22Aug2016", "EUR"), IOFileInputStrategy()), T; min_vega)
# calls from deep in the money to out of it, quoted at the volatility of BlackScholesProcess(0.2), and a grid too coarse for them: every price is positive and below
# the forward, those in the money are up to 0.83 below their value for a volatility of zero, where no implied volatility exists
function calls_in_the_money()
    surface = FinancialMonteCarlo.EuropeanOptionSurface([0.5, 1.0], [collect(60.0:5.0:120.0) for _ = 1:2], [fill(true, 13) for _ = 1:2])
    return (; und = Underlying(100.0, 0.01), rate = ZeroRate(0.02), surface, vols = fill(0.2, 26))
end
const TOO_COARSE = LewisMethod(6.0, 41)
parameters(model) = FinancialMonteCarlo.parameter_vector(FinancialMonteCarlo.get_parameters(model))
calibrate_to(market, model, method, settings...) = calibrate(model, market.und, market.rate, method, market.surface, market.vols, settings...)
# the implied volatilities of `model` at the quotes, and the loss of calibrate from them, by the public functions
model_volatilities(market, model, method) = implied_vols(market.und, market.rate, market.surface, pricer(model, market.und, market.rate, method, market.surface))
half_squares(market, model, method) = sum(abs2, model_volatilities(market, model, method) .- market.vols) / 2
# the same market, its quotes those of `model`, or near them: with a perturbation no model of the family fits them exactly
with_quotes_of(market, model, method, perturbation = 0) = merge(market, (vols = model_volatilities(market, model, method) .* (1 .+ perturbation .* sin.(1:length(market.surface))),))
# The loss at the start of the search and its gradient by `autodiff`, as the optimizer sees them: from its state, by a callback that stops it there
function start_of_search(market, model, method; autodiff = AutoForwardDiff(), parametrization = Parametrization())
    seen = Ref{Any}(nothing)
    first_point(state) = (seen[] = (loss = state.f_x, gradient = copy(state.g_x)); true)
    options = Optim.Options(callback = first_point)
    try
        calibrate_to(market, model, method, CalibrationSettings(; optimizer = Optim.LBFGS(), options, parametrization, autodiff))
    catch
        # after the start, where `model` rejects the parameters themselves: calibrate has no model to return
        seen[] === nothing && rethrow()
    end
    return seen[]
end
# The default parametrization of `model`, which counts the evaluations of the calibration: every point goes through it, those of the derivatives too
function counted_parametrization(model)
    variables, evaluations = default_parametrization(model), Ref(0)
    return Parametrization(x -> (evaluations[] += 1; variables.to_params(x)), variables.from_params), evaluations
end
function counting_settings(model)
    parametrization, evaluations = counted_parametrization(model)
    return CalibrationSettings(; parametrization), evaluations
end

# Each file logs when it starts and how long it took: a hung file shows up by name instead of a silent process.
function logged(f, name)
    progress("Running $name")
    elapsed = @elapsed f()
    progress("Finished $name in $(round(elapsed, digits = 1)) s")
end
# The files can be selected: Pkg.test(test_args = ["core", "cboe"]) runs core.jl and cboe.jl, Pkg.test() all of them.
for name in ARGS
    any(isfile, (joinpath(@__DIR__, "$name.jl"), joinpath(@__DIR__, "local", "$name.jl"))) || error("no test file named $name")
end
selected(file) = isempty(ARGS) || first(splitext(basename(file))) in ARGS
logged_include(file) = selected(file) && logged(() -> include(file), file)

# CI runs them in parallel jobs (context.jl checks that every file is in one)
const TEST_FILES = ["core", "models_methods", "derivatives", "financialfft_example", "cboe", "constants", "context", "aqua"]
foreach(name -> logged_include("$name.jl"), TEST_FILES)
# market data that is not in the repository: run where it is on disk
if isfile(joinpath(@__DIR__, "..", "data", "json", "cboe", "2026-11-12", "CboeOptions_SPX12Nov2026.json"))
    logged_include(joinpath("local", "cboe_spx.jl"))
else
    @info "No SPX option chain in data/json/cboe/2026-11-12: skipping the local tests"
end

using CUDA
if CUDA.functional()
    logged_include("gpu.jl")
else
    @info "No functional GPU: skipping the GPU tests"
end
