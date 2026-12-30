"""
    CalibrationSettings(; optimizer, options, parametrization, autodiff, polish_backend, conditions_backend, implicit_backends)

How [`calibrate`](@ref) works: its last argument, optional, which many calibrations can share. Each setting has a default.

# Arguments
- `optimizer`: the Optim optimizer of the first stage. By default `LBFGS(linesearch = MoreThuente())`, or `NelderMead()` when `autodiff` is `AutoFiniteDiff()`.
- `options`: its `Optim.Options` (iterations, time limit, tolerances). The default stops it at a tolerance of 1e-6, or where the loss changes by no more than its rounding: the
  refinement that follows converges from there.
- `parametrization`: the variables of the search, a [`Parametrization`](@ref); [`default_parametrization`](@ref) of the model by default.
- `autodiff`: the backend (ADTypes) of the gradients of `optimizer`.
- `polish_backend`: that of the Jacobian of the refinement.
- `conditions_backend`: that of the gradient of the loss in the optimality conditions, for the derivatives of the calibration.
- `implicit_backends = (x = ..., y = ...)`: how these conditions are differentiated in the market (`x`) and in the variables of the search (`y`).

The backends are ForwardDiff when it is loaded and finite differences otherwise: a calibration has few parameters. They are those inside of `calibrate`; the package that
differentiates `calibrate` itself is chosen by its caller.
"""
struct CalibrationSettings{optimizerType <: Optim.AbstractOptimizer, optionsType <: Optim.Options, parametrizationType <: Union{Nothing, Parametrization}, autodiffType <: ADTypes.AbstractADType, polishType <: ADTypes.AbstractADType, conditionsType <: ADTypes.AbstractADType, implicitType <: NamedTuple{(:x, :y)}}
    optimizer::optimizerType
    options::optionsType
    parametrization::parametrizationType
    autodiff::autodiffType
    polish_backend::polishType
    conditions_backend::conditionsType
    implicit_backends::implicitType
end
function CalibrationSettings(; optimizer::Optim.AbstractOptimizer = DEFAULT_OPTIMIZER, options::Optim.Options = DEFAULT_OPTIONS, parametrization::Union{Nothing, Parametrization} = nothing, autodiff::ADTypes.AbstractADType = default_backend(), polish_backend::ADTypes.AbstractADType = default_backend(), conditions_backend::ADTypes.AbstractADType = default_backend(), implicit_backends::NamedTuple{(:x, :y)} = (x = default_backend(), y = default_backend()))
    return CalibrationSettings(optimizer, options, parametrization, autodiff, polish_backend, conditions_backend, implicit_backends)
end
parametrization_of(settings::CalibrationSettings{<:Any, <:Any, Nothing}, model) = default_parametrization(model)
parametrization_of(settings::CalibrationSettings, model) = settings.parametrization

"""
    CalibrationResult

What [`calibrate`](@ref) returns:

- `model`: the calibrated model, ready for `pricer`; its parameters are `FinancialMonteCarlo.get_parameters(model)`;
- `diagnostics`: `loss`, half the sum of the squared errors in volatility; `volatilities`, those of the calibrated model at the quotes, in the shape of the quotes, on the host; `converged`, whether
  the optimizer met its tolerances; `iterations`, how many it took.

Where the parameters cannot be priced, `loss` is `Inf` and `volatilities` are `NaN`.
"""
struct CalibrationResult{modelType <: FinancialMonteCarlo.BaseProcess, T <: AbstractFloat, V <: AbstractVector}
    model::modelType
    diagnostics::@NamedTuple{loss::T, volatilities::V, converged::Bool, iterations::Int}
end
# the model first; the volatilities would fill the screen
function Base.show(io::IO, res::CalibrationResult)
    (; loss, volatilities, converged, iterations) = res.diagnostics
    return print(io, "CalibrationResult(", nameof(typeof(res.model)), FinancialMonteCarlo.get_parameters(res.model), ", loss = ", loss, ", ", converged ? "converged" : "not converged", " in ", iterations, " iterations)")
end

function calibrate(model::FinancialMonteCarlo.BaseProcess, und::FinancialMonteCarlo.AbstractUnderlying, rate::FinancialMonteCarlo.AbstractZeroRateCurve, method::FinancialMonteCarlo.AbstractMethod, surface::FinancialMonteCarlo.EuropeanOptionSurface, vols::AbstractVector, settings::CalibrationSettings = CalibrationSettings())
    calibration, res = calibrate_values(model, und, rate, method, surface, vols, settings)
    volatilities = shaped_as(vols, flat_values(res.ModelVolatility), maturity_offsets(res.ModelVolatility))
    return CalibrationResult(res.model, (loss = res.OptimalValue, volatilities = volatilities, converged = res.Converged, iterations = res.Iterations))
end
# The calibration on plain numbers and its result
function calibrate_values(model, und, rate, method, surface, vols, settings)
    market = QuotedMarket(und, rate, surface, vols)
    check_volatilities(market.vols)
    problem = CalibrationProblem(model, und, method, market, parametrization_of(settings, model), 0)
    loss_data = loss_cache(model, und, method, market; zero_rate = rate, quoted = every_quote(market))
    calibration = calibration_cache(problem, market, loss_data, settings.optimizer, settings.options, start_variables(problem); autodiff = settings.autodiff, polish_backend = settings.polish_backend)
    return calibration, solve!(calibration)
end
# one reduction on the device; a NaN is not positive
check_volatilities(vols) = all(>(0), vols) ? nothing : throw(DomainError(minimum(vols), "the implied volatilities must be positive: reliable_quotes leaves out the quotes that cannot be used"))
