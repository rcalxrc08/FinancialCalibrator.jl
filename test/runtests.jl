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
using LinearAlgebra
using Serialization: serialize, deserialize

const FC = FinancialCalibrator
progress("Packages loaded")

# Prices of the call smile of `model` re-parametrized with `p`, through the `pricer` interface.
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

function smile_prices(model, und, method, p, K, r, T)
    smile = FinancialMonteCarlo.EuropeanOptionSmile(T, K, fill!(similar(K, Bool), true))
    return vec(pricer(FinancialMonteCarlo.with_parameters(model, p), und, ZeroRate(r), FC.calibration_method(method, K), smile))
end

# The implied volatilities of `model` at the quotes `positions` of `mkt`, from the prices of its surface by the public functions
function surface_volatilities(model, und, method, mkt, positions)
    surface = FinancialMonteCarlo.EuropeanOptionSurface(mkt, und)
    prices = pricer(model, und, ZeroRate(mkt), method, surface)[positions]
    of_quotes(values) = values[surface.maturity_of][positions]
    dividends = [FinancialMonteCarlo.integral(und.d, t) / t for t in mkt.TimeToMaturity]
    return blsimpv.(und.S0, flatview(surface.K)[positions], of_quotes(mkt.ZeroRates), of_quotes(mkt.TimeToMaturity), prices, of_quotes(dividends), flatview(surface.isCall)[positions])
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

logged_include("core.jl")
logged_include("models_methods.jl")
logged_include("financialfft_example.jl")
logged_include("cboe.jl")
logged_include("constants.jl")
# market data that is not in the repository: run where it is on disk
if isfile(joinpath(@__DIR__, "..", "data", "json", "cboe", "2026-11-12", "CboeOptions_SPX12Nov2026.json"))
    logged_include(joinpath("local", "cboe_spx.jl"))
else
    @info "No SPX option chain in data/json/cboe/2026-11-12: skipping the local tests"
end
logged_include("context.jl")
logged_include("aqua.jl")

using CUDA
if CUDA.functional()
    logged_include("gpu.jl")
else
    @info "No functional GPU: skipping the GPU tests"
end
