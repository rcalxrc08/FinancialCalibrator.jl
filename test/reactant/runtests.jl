# The closed-form loss and its Enzyme gradient compiled by Reactant (XLA), against plain Julia. Not run on CI (Reactant
# takes minutes to precompile); run it locally after a change to the analytic pricers, the loss or the Reactant
# extension:
#     julia --project=test/reactant -e 'import Pkg; Pkg.instantiate(); include("test/reactant/runtests.jl")'
# The XLA backend comes from the environment variable REACTANT_BACKEND ("cpu" by default, "cuda" on Linux with a GPU).
# On Windows the XLA CPU compiler cannot link the implied volatility (EnzymeAD/Reactant.jl#3848): Linux CPU and CUDA.
using Test, Reactant, Enzyme, ForwardDiff, FinancialCalibrator, FinancialClosedForms, FinancialMonteCarlo
const FC = FinancialCalibrator

const BACKEND = get(ENV, "REACTANT_BACKEND", "cpu")
Reactant.set_default_backend(BACKEND)

const MARKET = adapter(retriever(CalibrationID("Dax", "22Aug2016", "EUR"), IOFileInputStrategy()))
const MODELS = ("bs" => BlackScholesProcess(0.2), "lnm" => LogNormalMixture((0.2, 0.3), (0.4,)), "slnm" => ShiftedProcess(LogNormalMixture((0.2, 0.25, 0.3), (0.2, 0.3)), -0.1))

# the market data and the cache are constants of the program (the quotes, out of the money: puts below the forward,
# calls above it, a traced flag per quote in FinancialToolbox); the parameters are traced. Internal: calibrate runs an optimizer, no program for XLA
errors_of(model, cache) = q -> FC.quote_errors(q, model, cache, MARKET.vols)
loss_of(model, cache) = q -> FC.loss(q, model, cache)
gradient_of(L) = q -> Enzyme.gradient(Reverse, L, q)[1]

@testset "Reactant ($BACKEND)" begin
    @testset "$name" for (name, model) in MODELS
        cache = FC.loss_cache(model, MARKET.und, MARKET.rate, AnalyticMethod(), FC.QuotedMarket(MARKET.und, MARKET.rate, MARKET.surface, MARKET.vols))
        p = FinancialMonteCarlo.parameter_vector(FinancialMonteCarlo.get_parameters(model))
        pr = Reactant.to_rarray(p)
        E, L = errors_of(model, cache), loss_of(model, cache)
        @test Array(@jit(E(pr))) ≈ E(p) atol = 1e-13
        @test Float64(@jit(L(pr))) ≈ L(p) rtol = 1e-12
        @test Array(@jit(gradient_of(L)(pr))) ≈ ForwardDiff.gradient(L, p) rtol = 1e-10
    end
end
