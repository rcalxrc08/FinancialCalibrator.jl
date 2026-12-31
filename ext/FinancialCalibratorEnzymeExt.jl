# Enzyme rules of solution_variables, the variables of a calibration as a function of the quotes and of the other numbers of the market (#129, D-038): the products of
# SolutionDerivatives. The calibration gets no derivative, as in the ChainRules rule.
module FinancialCalibratorEnzymeExt

using FinancialCalibrator: FinancialCalibrator, Calibration, CalibrationSettings, check_differentiable, solution_cotangents, solution_derivatives, solution_tangent, solution_variables, volatilities_beside
using EnzymeCore: Annotation, BatchDuplicated, Const, Duplicated, make_zero
using EnzymeCore.EnzymeRules: EnzymeRules, FwdConfig, RevConfig, AugmentedReturn, needs_primal, needs_shadow, width

# What a forward rule returns: the value, the shadows, both or neither. `shadow(i)` is that of the direction i.
function forward_return(shadow::F, config::FwdConfig, value) where {F}
    needs_shadow(config) || return needs_primal(config) ? value : nothing
    W = width(config)
    shadows = W == 1 ? shadow(1) : ntuple(shadow, Val(W))
    needs_primal(config) || return shadows
    return W == 1 ? Duplicated(value, shadows) : BatchDuplicated(value, shadows)
end
# The zero shadows of an augmented primal, one for each direction
function zero_shadows(config::RevConfig, value)
    needs_shadow(config) || return nothing
    W = width(config)
    return W == 1 ? make_zero(value) : ntuple(_ -> make_zero(value), Val(W))
end
direction(shadows::Tuple, i) = shadows[i]
direction(shadow, i) = shadow

# With set_runtime_activity, market inputs that are constant only at run time come with themselves as their tangent or shadow: taken for a derivative, a wrong number in forward
# mode, and in reverse mode the adjoint added to the market of the caller.
constant_market(inputs::Annotation) = inputs isa Const || direction(inputs.dval, 1) === inputs.val
derivatives_in(calibration, vols, numbers) = solution_derivatives(calibration, Val(!constant_market(vols)), Val(!constant_market(numbers)))

function EnzymeRules.forward(config::FwdConfig, ::Const{typeof(solution_variables)}, ::Type{<:Annotation}, vols::Annotation{<:AbstractVector}, numbers::Annotation{<:AbstractVector}, calibration::Annotation{<:Calibration})
    check_differentiable(calibration.val)
    y = copy(calibration.val.variables)
    constant_market(vols) && constant_market(numbers) && return forward_return(_ -> zero(y), config, y)
    derivatives = derivatives_in(calibration.val, vols, numbers)
    tangent(x, i) = constant_market(x) ? nothing : direction(x.dval, i)
    return forward_return(i -> solution_tangent(derivatives, tangent(vols, i), tangent(numbers, i))::typeof(y), config, y)
end

function EnzymeRules.augmented_primal(config::RevConfig, ::Const{typeof(solution_variables)}, ::Type{<:Annotation}, vols::Annotation{<:AbstractVector}, numbers::Annotation{<:AbstractVector}, calibration::Annotation{<:Calibration})
    check_differentiable(calibration.val)
    y = copy(calibration.val.variables)
    shadows = zero_shadows(config, y)
    # the reverse pass reads what Enzyme accumulates into the shadows of the variables
    return AugmentedReturn(needs_primal(config) ? y : nothing, shadows, (derivatives_in(calibration.val, vols, numbers), shadows))
end

function EnzymeRules.reverse(config::RevConfig, ::Const{typeof(solution_variables)}, ::Type{<:Annotation}, (derivatives, shadows), vols::Annotation{<:AbstractVector}, numbers::Annotation{<:AbstractVector}, calibration::Annotation{<:Calibration})
    shadows === nothing && return (nothing, nothing, nothing)
    for i in 1:width(config)
        dy = direction(shadows, i)
        dvols, dnumbers = solution_cotangents(derivatives, dy)
        dvols === nothing || (direction(vols.dval, i) .+= dvols)
        dnumbers === nothing || (direction(numbers.dval, i) .+= dnumbers)
        fill!(dy, false)
    end
    return (nothing, nothing, nothing)
end

# The volatilities of the diagnostics, constants in a result with derivatives: zeros of their own as shadow, which nothing reads back
function EnzymeRules.forward(config::FwdConfig, ::Const{typeof(volatilities_beside)}, ::Type{<:Annotation}, calibration::Annotation{<:Calibration}, y::Annotation)
    v = calibration.val.diagnostics.volatilities
    return forward_return(_ -> make_zero(v), config, v)
end
function EnzymeRules.augmented_primal(config::RevConfig, ::Const{typeof(volatilities_beside)}, ::Type{<:Annotation}, calibration::Annotation{<:Calibration}, y::Annotation)
    v = calibration.val.diagnostics.volatilities
    return AugmentedReturn(needs_primal(config) ? v : nothing, zero_shadows(config, v), nothing)
end
EnzymeRules.reverse(::RevConfig, ::Const{typeof(volatilities_beside)}, ::Type{<:Annotation}, tape, calibration::Annotation{<:Calibration}, y::Annotation) = (nothing, nothing)

# The constants for differentiation of the package. The list, and what is left out of it here, is in src/03_loss/constants.jl. Until Enzyme 0.13.222 an
# inactive call computed sqrt and inv of a ComplexF32 wrong (EnzymeAD/Enzyme.jl#4108, the Heston exponent in Float32, #41 group 7): priceable said
# "cannot be priced", and the rules here called it through invokelatest instead.
for f in setdiff(FinancialCalibrator.CONSTANTS, FinancialCalibrator.NOT_ENZYME)
    @eval EnzymeRules.inactive(::$(typeof(f)), args...) = true
end
# a calibration that has run, and the settings of one, are constants
EnzymeRules.inactive_type(::Type{<:Calibration}) = true
EnzymeRules.inactive_type(::Type{<:CalibrationSettings}) = true

end # module
