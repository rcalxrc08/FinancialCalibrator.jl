"""
    CalibrationSettings(; optimizer, options, parametrization, autodiff, polish_backend, conditions_backend, hessian_backend)

How [`calibrate`](@ref) works: its last argument, optional, which many calibrations can share. Each setting has a default.

# Arguments
- `optimizer`: the Optim optimizer of the first stage. By default `LBFGS(linesearch = MoreThuente())`, or `NelderMead()` when `autodiff` is `AutoFiniteDiff()`.
- `options`: its `Optim.Options` (iterations, time limit, tolerances). The default stops it at a tolerance of 1e-6, or where the loss changes by no more than its rounding: the
  refinement that follows converges from there.
- `parametrization`: the variables of the search, a [`Parametrization`](@ref); [`default_parametrization`](@ref) of the model by default.
- `autodiff`: the backend (ADTypes) of the gradients of `optimizer`.
- `polish_backend`: that of the Jacobian of the refinement.
- `conditions_backend`: that of the gradient of the loss in the optimality conditions, for the derivatives of the calibration.
- `hessian_backend`: that of the derivative of this gradient, the Hessian of the loss at the solution.

The backends are ForwardDiff when it is loaded and finite differences otherwise: a calibration has few parameters. With finite differences the derivatives of a calibration are
approximate, to 1e-2 or better where the parameters are hard to tell apart: load ForwardDiff for them. They are those inside of `calibrate`; the package that
differentiates `calibrate` itself is chosen by its caller.
"""
struct CalibrationSettings{optimizerType <: Optim.AbstractOptimizer, optionsType <: Optim.Options, parametrizationType <: Union{Nothing, Parametrization}, autodiffType <: ADTypes.AbstractADType, polishType <: ADTypes.AbstractADType, conditionsType <: ADTypes.AbstractADType, hessianType <: ADTypes.AbstractADType}
    optimizer::optimizerType
    options::optionsType
    parametrization::parametrizationType
    autodiff::autodiffType
    polish_backend::polishType
    conditions_backend::conditionsType
    hessian_backend::hessianType
end
function CalibrationSettings(; optimizer::Optim.AbstractOptimizer = DEFAULT_OPTIMIZER, options::Optim.Options = DEFAULT_OPTIONS, parametrization::Union{Nothing, Parametrization} = nothing, autodiff::ADTypes.AbstractADType = default_backend(), polish_backend::ADTypes.AbstractADType = default_backend(), conditions_backend::ADTypes.AbstractADType = default_backend(), hessian_backend::ADTypes.AbstractADType = default_backend())
    return CalibrationSettings(optimizer, options, parametrization, autodiff, polish_backend, conditions_backend, hessian_backend)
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
start = res.model   # a variable of its own: Enzyme asks for runtime activity where a function reads a field of a global variable
exotic(v) = pricer(calibrate(start, und, rate, method, surface, v).model, und, rate, mc, payoff)
DifferentiationInterface.gradient(exotic, AutoEnzyme(; mode = Enzyme.Reverse), vols)
```

The derivatives come from the solution, by the implicit function theorem: the optimizer is not differentiated. Only `res.model` carries them, the diagnostics are plain numbers (their
derivatives are zero). The strikes and the maturities have none: an error for dual numbers. Start a differentiated calibration from the solution. ForwardDiff calibrates once for each chunk
of inputs, so give it all the inputs in one, `ForwardDiff.Chunk{length(vols)}()`; it gives second derivatives too. For many quotes and a price by simulation a reverse mode is faster
and needs less memory.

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
    calibration = calibrate_values(model, und, rate, method, surface, vols, settings)
    y = solution_variables(flat_quotes(vols), curve_numbers(und, rate, surface.T), calibration)
    return CalibrationResult(calibrated_model(calibration, y), diagnostics_beside(calibration, y))
end
# The diagnostics in the result that has the derivatives of y. They have none, and Enzyme refuses the memory of a constant in an active struct (EnzymeRuntimeActivityError, wherever
# calibrate is not inlined: called from a script with global variables, for example): its extension gives the volatilities zeros as their shadow. Built field by field: a merge starts
# from the constant tuple, refused as well.
diagnostics_beside(calibration, y) = (loss = calibration.diagnostics.loss, volatilities = volatilities_beside(calibration, y), converged = calibration.diagnostics.converged, iterations = calibration.diagnostics.iterations)
volatilities_beside(calibration, y) = calibration.diagnostics.volatilities
ChainRulesCore.@non_differentiable diagnostics_beside(::Any, ::Any)
# without arguments, so that no AD package traces the construction of an optimizer
default_settings() = CalibrationSettings()

# The calls of the versions before 0.9.0, without the rate as an argument
calibrate(::FinancialMonteCarlo.BaseProcess, ::FinancialMonteCarlo.AbstractUnderlying, ::FinancialMonteCarlo.AbstractMethod, args...; kwargs...) = throw(ArgumentError("since FinancialCalibrator 0.9.0: calibrate(model, und, rate, method, surface, vols, settings), with (; und, rate, surface, vols) = adapter(...) and settings = CalibrationSettings(; optimizer, options, parametrization, ...)"))

# A calibration that has run, what its derivatives need (05_sensitivities): the loss at the start's model, and the solution `variables`, in the variables of the parametrization, with the
# diagnostics that calibrate returns (the loss there, Inf where it cannot be priced). A constant for every AD package.
struct Calibration{modelType <: FinancialMonteCarlo.BaseProcess, parametrizationType <: Parametrization, lossType, settingsType <: CalibrationSettings, X <: AbstractVector{<:Real}, diagnosticsType <: NamedTuple}
    model::modelType
    parametrization::parametrizationType
    loss_cache::lossType
    settings::settingsType
    variables::X
    diagnostics::diagnosticsType
end

# The calibration on plain numbers
function calibrate_values(model, und, rate, method, surface, vols, settings)
    check_surface(surface)
    with_derivatives = QuotedMarket(und, rate, surface, vols)
    market, start = plain_market(with_derivatives), plain_model(model)
    check_volatilities(market.vols)
    parametrization = parametrization_or_default(settings.parametrization, start)
    loss_data = loss_cache(start, plain_curves(und, rate, with_derivatives)..., method, market)
    x, e, result, iterations = optimal_variables_and_errors(start, parametrization, loss_data, settings, parametrization.from_params(FinancialMonteCarlo.get_parameters(start)))
    warn_if_stopped_by_limit(result)
    # Everything in the float type P of the parameters, which may differ from that of the quotes (a Float64 model on Float32 quotes). The model volatilities from the errors
    # at the solution, on the host
    P = eltype(parametrization.to_params(x))
    loss_there = e === nothing ? P(Inf) : P(sum(abs2, e) / 2)
    volatilities = e === nothing ? fill(P(NaN), length(market.vols)) : convert(Vector{P}, Array(market.vols) .+ Array(e))
    diagnostics = (loss = loss_there, volatilities = shaped_as(vols, volatilities, copy(maturity_offsets(surface.K))), converged = stage_converged(result, settings.options), iterations = iterations)
    return Calibration(start, parametrization, loss_data, settings, x, diagnostics)
end
calibrated_model(calibration, y) = FinancialMonteCarlo.with_parameters(calibration.model, calibration.parametrization.to_params(y))
# The strikes and the maturities have no derivative here: an error for dual numbers, not a zero
function check_surface(surface)
    eltype(flat_values(surface.K)) <: PlainNumber && eltype(surface.T) <: PlainNumber || throw(ArgumentError("calibrate has no derivatives in the strikes and the maturities of the surface: only in the quotes, the underlying and the rate"))
    return nothing
end
# one reduction on the device; a NaN is not positive
check_volatilities(vols) = all(>(0), vols) ? nothing : throw(DomainError(minimum(vols), "the implied volatilities must be positive: reliable_quotes leaves out the quotes that cannot be used"))
ChainRulesCore.@non_differentiable default_settings()
ChainRulesCore.@non_differentiable calibrate_values(::Any...)
