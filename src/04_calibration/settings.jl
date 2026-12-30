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
parametrization_or_default(::Nothing, model) = default_parametrization(model)
parametrization_or_default(parametrization::Parametrization, model) = parametrization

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

"""
    calibrate(model, und, rate, method, surface, vols, settings = CalibrationSettings())

Calibrate the parameters of `model` to the implied volatilities `vols` of the options of `surface`: the arguments of `pricer`, and the quotes. The result has the calibrated model and
some diagnostics ([`CalibrationResult`](@ref FinancialCalibrator.CalibrationResult)).

```julia
(; und, rate, surface, vols) = adapter(retriever(CalibrationID("Dax", "22Aug2016", "EUR"), IOFileInputStrategy()))
res = calibrate(HestonProcess(0.3, 0.2, 0.0, 1.5, -0.6, 0.04), und, rate, CosMethod(1e-6), surface, vols)
pricer(res.model, und, rate, mc, payoff)                                  # price anything with the calibrated model
calibrate(res.model, und, rate, CosMethod(1e-6), surface, new_vols)       # the quotes of the next day: start from the last solution
```

It minimizes half the sum of the squared errors in volatility, starting from the parameters of `model`: an optimizer first, then a Levenberg–Marquardt refinement that brings it to where the gradient
vanishes. Every quote is used, each option as the call or the put that `surface` says: leave out first the quotes that cannot be priced accurately ([`reliable_quotes`](@ref); `adapter`
does it), and prefer the options out of the money.

`calibrate` is differentiable in `vols`, in the spot, the dividends and the rates, with ForwardDiff, Zygote, Mooncake and Enzyme, as any other function:

```julia
exotic(v) = pricer(calibrate(res.model, und, rate, method, surface, v).model, und, rate, mc, payoff)
DifferentiationInterface.gradient(exotic, AutoEnzyme(; mode = Enzyme.Reverse), vols)
```

The derivatives come from the solution, by the implicit function theorem: the optimizer is not differentiated. Only `res.model` carries them, the diagnostics are plain numbers (their
derivatives are zero). The strikes and the maturities have none: an error for dual numbers. For the many quotes of a surface use a reverse mode; ForwardDiff calibrates once for each chunk of
directions, so start it from the solution. ForwardDiff gives second derivatives too.

# Arguments
- `model`: the model; its parameters are the start of the search, and have no derivatives.
- `und`: the `Underlying`, spot and dividends, flat or a curve.
- `rate`: the zero rate, flat or a curve.
- `method`: any `FinancialMonteCarlo.AbstractMethod` that prices `model`: `AnalyticMethod()` of FinancialClosedForms, a method of FinancialFFT, a Monte Carlo configuration.
- `surface`: the options, a `FinancialMonteCarlo.EuropeanOptionSurface`. With its strikes on the GPU the prices are computed there.
- `vols`: their implied volatilities, flat in the order of `flatview(surface.K)` or a vector per maturity. For quotes given as prices see [`implied_vols`](@ref).
- `settings`: the optimizer and the backends, see [`CalibrationSettings`](@ref).
"""
function calibrate(model::FinancialMonteCarlo.BaseProcess, und::FinancialMonteCarlo.AbstractUnderlying, rate::FinancialMonteCarlo.AbstractZeroRateCurve, method::FinancialMonteCarlo.AbstractMethod, surface::FinancialMonteCarlo.EuropeanOptionSurface, vols::AbstractVector, settings::CalibrationSettings = default_settings())
    # the calibration on the values of the arguments, a constant for every AD package; the derivatives come from its solution, by the implicit function theorem
    calibration, diagnostics = calibrate_values(model, und, rate, method, surface, vols, settings)
    y = solution_variables(flat_quotes(vols), curve_numbers(und, rate, surface.T), calibration, settings.conditions_backend, settings.implicit_backends)
    return CalibrationResult(calibrated_model(calibration, y), diagnostics)
end
# without arguments, so that no AD package traces the construction of an optimizer
default_settings() = CalibrationSettings()

# The calibration on plain numbers, and its diagnostics
function calibrate_values(model, und, rate, method, surface, vols, settings)
    check_surface(surface)
    with_derivatives = QuotedMarket(und, rate, surface, vols)
    market, start = plain_market(with_derivatives), plain_model(model)
    plain_und, plain_rate = plain_curves(und, rate, with_derivatives)
    check_volatilities(market.vols)
    problem = CalibrationProblem(start, plain_und, method, market, parametrization_or_default(settings.parametrization, start), 0)
    loss_data = loss_cache(start, plain_und, method, market; zero_rate = plain_rate, quoted = every_quote(market))
    calibration = calibration_cache(problem, market, loss_data, settings.optimizer, settings.options, start_variables(problem); autodiff = settings.autodiff, polish_backend = settings.polish_backend)
    res = solve!(calibration)
    volatilities = shaped_as(vols, flat_values(res.ModelVolatility), maturity_offsets(res.ModelVolatility))
    return calibration, (loss = res.OptimalValue, volatilities = volatilities, converged = res.Converged, iterations = res.Iterations)
end
calibrated_model(calibration, y) = FinancialMonteCarlo.with_parameters(calibration.problem.model, calibration.problem.parametrization.to_params(y))
# The strikes and the maturities have no derivative here: an error for dual numbers, not a zero
function check_surface(surface)
    eltype(flat_values(surface.K)) <: PlainNumber && eltype(surface.T) <: PlainNumber || throw(ArgumentError("calibrate has no derivatives in the strikes and the maturities of the surface: only in the quotes, the underlying and the rate"))
    return nothing
end
# one reduction on the device; a NaN is not positive
check_volatilities(vols) = all(>(0), vols) ? nothing : throw(DomainError(minimum(vols), "the implied volatilities must be positive: reliable_quotes leaves out the quotes that cannot be used"))
ChainRulesCore.@non_differentiable default_settings()
ChainRulesCore.@non_differentiable calibrate_values(::Any...)
