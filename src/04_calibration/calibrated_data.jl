"""
    CalibratedData

The result of [`calibrate`](@ref): `OptimalParam`, the calibrated parameters of the model (in the order of
`FinancialMonteCarlo.parameter_vector(FinancialMonteCarlo.get_parameters(model))`), `OptimalValue`, the loss there, and `ModelVolatility`, the implied volatilities
of the calibrated model at the quotes, shaped as the surface: `ModelVolatility[i][j]` is that of the `j`-th strike of
maturity `i`, as `Volatility` of the `MarketData` (`NaN` at the quotes left out of the loss; on the host, whatever the
quotes), and `flatview(ModelVolatility)` every quote.
`Converged` is `Optim.converged` of the optimizer (before the polish), `Iterations` and `LossCalls` its iterations and
its evaluations of the loss (`Optim.iterations`, `Optim.f_calls`): `calibrate` warns when the optimizer stopped at its
iteration or time limit.
"""
struct CalibratedData{T <: AbstractFloat, S <: VectorOfVectors{T}}
    OptimalParam::Vector{T}
    OptimalValue::T
    ModelVolatility::S
    Converged::Bool
    Iterations::Int
    LossCalls::Int
end
function CalibratedData(OptimalParameters::AbstractVector{T}, minima::Real, ModelVolatility::VectorOfVectors, converged::Bool, iterations::Integer, loss_calls::Integer) where {T <: AbstractFloat}
    # the volatilities in the type of the parameters, as the Matrix{T} of the surface before #25
    S = VectorOfVectors{T}(ModelVolatility)
    return CalibratedData{T, typeof(S)}(OptimalParameters, T(minima), S, converged, iterations, loss_calls)
end
