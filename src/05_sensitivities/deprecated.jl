# The two functions of the quotes that calibrated_parameters(res, x) replaces (#75), kept for 0.7 with a warning. They take
# the quotes only: the spot, the dividends and the zero rates of `und` and `mktData` complete them.

deprecated_form(name, replacement) = Base.depwarn("`$name` is deprecated, use `$replacement`, which differentiates in the spot, the dividends and the zero rates too.", :calibrated_parameters)
ChainRulesCore.@non_differentiable deprecated_form(::Any, ::Any)

# calibrates in the setup of the implicit function, so that no backend traces the calibration
implicit_calibration(problem::CalibrationProblem, opt_method, opt_options, autodiff, polish_backend, conditions_backend, implicit_backends) = implicit_calibration(solve!(init(problem, opt_method, opt_options; autodiff = autodiff, polish_backend = polish_backend)), conditions_backend, implicit_backends)

"""
    calibrated_parameters(model, und, pricing_method, mktData, vols = flatview(mktData.Volatility), opt_method, opt_options; parametrization, autodiff, polish_backend, conditions_backend, implicit_backends, min_vega)

Deprecated: `res = calibrate(model, und, pricing_method, mktData)`, then `calibrated_parameters(res, x)`, with `x` the
[`market_inputs`](@ref). This form calibrates at every call, and takes the quotes only.
"""
function calibrated_parameters(model::FinancialMonteCarlo.BaseProcess, und::FinancialMonteCarlo.AbstractUnderlying, pricing_method::FinancialMonteCarlo.AbstractMethod, mktData::MarketData, vols::AbstractVector = flat_values(mktData.Volatility), opt_method::Optim.AbstractOptimizer = DEFAULT_OPTIMIZER, opt_options::Optim.Options = DEFAULT_OPTIONS; parametrization::Parametrization = default_parametrization(model), autodiff::ADTypes.AbstractADType = default_backend(), polish_backend::ADTypes.AbstractADType = default_backend(), conditions_backend::ADTypes.AbstractADType = default_backend(), implicit_backends::NamedTuple{(:x, :y)} = (x = default_backend(), y = default_backend()), min_vega::Real = 1e-3)
    deprecated_form("calibrated_parameters(model, und, method, mktData, vols)", "calibrated_parameters(calibrate(model, und, method, mktData), market_inputs(und, mktData))")
    check_surface_size(vols, mktData)
    problem = CalibrationProblem(model, und, pricing_method, mktData, parametrization, min_vega)
    x = vcat(flat_quotes(vols), market_numbers(und, mktData))
    return parametrization.to_params(calibrated_variables(x, problem, opt_method, opt_options, autodiff, polish_backend, conditions_backend, implicit_backends))
end

"""
    calibrated_parameters_function(model, und, pricing_method, mktData, opt_method, opt_options; ...)

Deprecated: `x -> calibrated_parameters(res, x)`, with `res = calibrate(model, und, pricing_method, mktData)` and `x` the
[`market_inputs`](@ref). The function `vols -> parameters`, of the quotes only.
"""
function calibrated_parameters_function(model::FinancialMonteCarlo.BaseProcess, und::FinancialMonteCarlo.AbstractUnderlying, pricing_method::FinancialMonteCarlo.AbstractMethod, mktData::MarketData, opt_method::Optim.AbstractOptimizer = DEFAULT_OPTIMIZER, opt_options::Optim.Options = DEFAULT_OPTIONS; conditions_backend::ADTypes.AbstractADType = default_backend(), implicit_backends::NamedTuple{(:x, :y)} = (x = default_backend(), y = default_backend()), kwargs...)
    deprecated_form("calibrated_parameters_function(model, und, method, mktData)", "x -> calibrated_parameters(calibrate(model, und, method, mktData), x)")
    res = calibrate(model, und, pricing_method, mktData, opt_method, opt_options; kwargs...)
    return CalibratedParametersFunction(res, market_numbers(und, mktData), conditions_backend, implicit_backends)
end

struct CalibratedParametersFunction{R <: CalibratedData, N, B, I}
    res::R
    numbers::N
    conditions_backend::B
    implicit_backends::I
end
function (f::CalibratedParametersFunction)(vols::AbstractVector)
    check_surface_size(vols, f.res.state.cache.problem.market)
    return calibrated_parameters(f.res, vcat(flat_quotes(vols), f.numbers); conditions_backend = f.conditions_backend, implicit_backends = f.implicit_backends)
end
