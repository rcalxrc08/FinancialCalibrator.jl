"""
    CalibratedData

The result of [`calibrate`](@ref) and [`solve!`](@ref), numbers only:

- `model`: the calibrated model, ready to price;
- `OptimalParam`: its parameters as a vector, in the order of `FinancialMonteCarlo.parameter_vector(FinancialMonteCarlo.get_parameters(model))`;
- `OptimalValue`: the loss there;
- `ModelVolatility`: the implied volatilities of the calibrated model at the quotes, shaped as the surface.
  `ModelVolatility[i][j]` is that of the `j`-th strike of maturity `i`, as `Volatility` of the `MarketData` (`NaN` at the quotes left out of the
  loss; on the host, whatever the quotes), and `flatview(ModelVolatility)` every quote;
- `Converged`: `Optim.converged` of the optimizer (before the polish), true too where the default options stopped it at the rounding of the loss;
- `Iterations`, `LossCalls`: its iterations and its evaluations of the loss (`Optim.iterations`, `Optim.f_calls`). `calibrate` warns when the
  optimizer stopped at its iteration or time limit.

The calibration itself, with the market, the plan of the pricing method and the solution that [`sensitivities`](@ref) differentiates, is what
[`init`](@ref) returns.
"""
struct CalibratedData{T <: AbstractFloat, S <: VectorOfVectors{T}, modelType <: FinancialMonteCarlo.BaseProcess}
    model::modelType
    OptimalParam::Vector{T}
    OptimalValue::T
    ModelVolatility::S
    Converged::Bool
    Iterations::Int
    LossCalls::Int
end
# the parameters by name, and the diagnostics: the surface would fill the screen
Base.show(io::IO, res::CalibratedData) = print(io, "CalibratedData(", nameof(typeof(res.model)), FinancialMonteCarlo.get_parameters(res.model), ", OptimalValue = ", res.OptimalValue, ", Converged = ", res.Converged, ", Iterations = ", res.Iterations, ", LossCalls = ", res.LossCalls, ")")
