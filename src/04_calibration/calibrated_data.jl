# What calibrated_parameters differentiates a calibration from: the calibration, its solution in the variables of the
# parametrization, and the market inputs it was run on (market_inputs). A constant for every AD back-end. The last inputs
# with their solution and its byproduct are kept (#48): ForwardDiff differentiates the implicit function in chunks,
# one call per chunk, each with the same values. A vector of at most one entry, not a Ref of a Union with Nothing: there V, X
# and Q were unbound parameters of the constructor for Julia 1.10 (Aqua). Behind a lock: a result may be differentiated
# by several threads.
struct CalibrationState{cacheType, V <: AbstractVector, X <: AbstractVector, Q}
    cache::cacheType
    inputs::V
    variables::X
    memo::Vector{Tuple{V, X, Q}}
    lock::ReentrantLock
end

"""
    CalibratedData

The result of [`calibrate`](@ref): `OptimalParam`, the calibrated parameters of the model (in the order of
`FinancialMonteCarlo.parameter_vector(FinancialMonteCarlo.get_parameters(model))`), `OptimalValue`, the loss there, and `ModelVolatility`, the implied volatilities
of the calibrated model at the quotes, shaped as the surface: `ModelVolatility[i][j]` is that of the `j`-th strike of
maturity `i`, as `Volatility` of the `MarketData` (`NaN` at the quotes left out of the loss; on the host, whatever the
quotes), and `flatview(ModelVolatility)` every quote.
`Converged` is `Optim.converged` of the optimizer (before the polish), true too where the default options stopped it at
the rounding of the loss, `Iterations` and `LossCalls` its iterations and
its evaluations of the loss (`Optim.iterations`, `Optim.f_calls`): `calibrate` warns when the optimizer stopped at its
iteration or time limit. The result also keeps the calibration it comes from, for [`calibrated_parameters`](@ref).
"""
struct CalibratedData{T <: AbstractFloat, S <: VectorOfVectors{T}, stateType <: CalibrationState}
    OptimalParam::Vector{T}
    OptimalValue::T
    ModelVolatility::S
    Converged::Bool
    Iterations::Int
    LossCalls::Int
    state::stateType
end
# the parameters by name, and the diagnostics: the surface and the calibration behind it would fill the screen
function Base.show(io::IO, res::CalibratedData)
    parameters = FinancialMonteCarlo.get_parameters(FinancialMonteCarlo.with_parameters(res.state.cache.problem.model, res.OptimalParam))
    print(io, "CalibratedData(OptimalParam = ", parameters, ", OptimalValue = ", res.OptimalValue, ", Converged = ", res.Converged, ", Iterations = ", res.Iterations, ", LossCalls = ", res.LossCalls, ")")
end
