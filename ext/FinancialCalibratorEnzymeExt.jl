# Enzyme rules for calibrated_variables, the implicit function of calibrated_parameters built and called. Enzyme cannot
# trace the construction of the implicit function (implicit_calibration): even marked inactive, the struct it returns
# (the calibration, on the GPU device pointers) goes on Enzyme's tape, which fails (a tape type mismatch on
# the host when the solver was not inferred, an LLVM assertion with GPU quotes, #21). The rules below build it as plain
# Julia code and hand it, annotated `Const`, to the Enzyme rules of ImplicitDifferentiation, which return the variables
# and a byproduct: only the variables are kept. The other arguments (the calibration, backends, ...) get no
# derivative, as in the ChainRules rule.
module FinancialCalibratorEnzymeExt

using FinancialCalibrator: FinancialCalibrator, CalibrationSolver, calibrated_variables, check_differentiable, joined_inputs, solution_variables, CalibrationCache, implicit_calibration
using EnzymeCore: Active, Annotation, BatchDuplicated, BatchDuplicatedNoNeed, Const, Duplicated, DuplicatedNoNeed
using EnzymeCore.EnzymeRules: EnzymeRules, FwdConfig, RevConfig, AugmentedReturn, needs_primal, width

# the variables of (y, z) and of its shadows, for each return configuration of a forward rule
variables_return(::FwdConfig{true, true, 1}, r) = Duplicated(first(r.val), first(r.dval))
variables_return(::FwdConfig{true, true}, r) = BatchDuplicated(first(r.val), map(first, r.dval))
variables_return(::FwdConfig{false, true, 1}, r) = first(r)
variables_return(::FwdConfig{false, true}, r) = map(first, r)
variables_return(::FwdConfig{true, false}, r) = first(r)
variables_return(::FwdConfig{false, false}, r) = nothing

# The return activity of the implicit function, whose output is (variables, byproduct), from the activity RT of the
# variables: ImplicitDifferentiation ≥ 0.9.5 types its returns by eltype of the activity it is given
# (ImplicitDifferentiation.jl#235), so it must be that of its own output, not of the variables alone.
output_type(implicit) = output_type(implicit.solver)
output_type(::CalibrationSolver{<:CalibrationCache{<:Any, X, Q}}) where {X, Q} = Tuple{X, Q}
activity_of(::Type{<:Const}, T) = Const{T}
activity_of(::Type{<:Duplicated}, T) = Duplicated{T}
activity_of(::Type{<:DuplicatedNoNeed}, T) = DuplicatedNoNeed{T}
activity_of(::Type{<:BatchDuplicated{<:Any, W}}, T) where {W} = BatchDuplicated{T, W}
activity_of(::Type{<:BatchDuplicatedNoNeed{<:Any, W}}, T) where {W} = BatchDuplicatedNoNeed{T, W}
implicit_activity(RT, implicit) = activity_of(RT, output_type(implicit))

# With set_runtime_activity, market inputs that are constant only at run time come with themselves as their tangent or shadow. The rules of
# ImplicitDifferentiation take that for a derivative (ImplicitDifferentiation.jl#247): a wrong number in forward mode, and in reverse mode
# the adjoint added to the market of the caller.
constant_market(inputs::Annotation) = inputs isa Const || (inputs.dval isa Tuple ? first(inputs.dval) : inputs.dval) === inputs.val

function EnzymeRules.forward(config::FwdConfig, ::Const{typeof(calibrated_variables)}, RT::Type{<:Annotation}, inputs::Annotation, setup::Vararg{Annotation, N}) where {N}
    implicit = implicit_calibration(map(a -> a.val, setup)...)
    activity = implicit_activity(RT, implicit)
    constant_market(inputs) && return variables_return(config, EnzymeRules.forward(config, Const(implicit), activity, Const(inputs.val)))
    return variables_return(config, EnzymeRules.forward(config, Const(implicit), activity, inputs))
end

variables_shadow(::RevConfig{<:Any, true, 1}, shadow) = first(shadow)
variables_shadow(::RevConfig{<:Any, true}, shadow) = map(first, shadow)
variables_shadow(::RevConfig{<:Any, false}, shadow) = nothing

function EnzymeRules.augmented_primal(config::RevConfig, ::Const{typeof(calibrated_variables)}, RT::Type{<:Annotation}, inputs::Annotation, setup::Vararg{Annotation, N}) where {N}
    implicit = implicit_calibration(map(a -> a.val, setup)...)
    # the shadows of the variables are those of ImplicitDifferentiation's rule: its reverse pass reads what Enzyme
    # accumulates into them
    r = EnzymeRules.augmented_primal(config, Const(implicit), implicit_activity(RT, implicit), inputs)
    primal = needs_primal(config) ? first(r.primal) : nothing
    return AugmentedReturn(primal, variables_shadow(config, r.shadow), (implicit, r.tape))
end

function EnzymeRules.reverse(config::RevConfig, ::Const{typeof(calibrated_variables)}, RT::Type{<:Annotation}, tape, inputs::Annotation, setup::Vararg{Annotation, N}) where {N}
    implicit, implicit_tape = tape
    constant_market(inputs) || EnzymeRules.reverse(config, Const(implicit), implicit_activity(RT, implicit), implicit_tape, inputs)
    # no derivative for the setup; an active number (that of a setting) needs a zero
    return (nothing, map(a -> a isa Active ? zero(a.val) : nothing, setup)...)
end

# The rules of solution_variables, what calibrate differentiates (#129): as above, on the quotes and the other numbers of the market joined in one vector, the inputs of the
# calibration, which are never written to.
tangent_of(x::Annotation, i) = constant_market(x) ? zero(x.val) : x.dval isa Tuple ? x.dval[i] : x.dval
function with_shadows(shadow::F, config, x, vols, numbers) where {F}
    constant_market(vols) && constant_market(numbers) && return Const(x)
    W = width(config)
    return W == 1 ? Duplicated(x, shadow(1)) : BatchDuplicated(x, ntuple(shadow, Val(W)))
end
function solution_implicit(calibration, conditions_backend, implicit_backends)
    check_differentiable(calibration)
    return implicit_calibration(calibration, conditions_backend, implicit_backends)
end

function EnzymeRules.forward(config::FwdConfig, ::Const{typeof(solution_variables)}, RT::Type{<:Annotation}, vols::Annotation{<:AbstractVector}, numbers::Annotation{<:AbstractVector}, calibration::Annotation{<:CalibrationCache}, setup::Vararg{Annotation, 2})
    x = calibration.val.inputs
    inputs = with_shadows(i -> joined_inputs(eltype(x), tangent_of(vols, i), tangent_of(numbers, i)), config, x, vols, numbers)
    implicit = solution_implicit(calibration.val, map(a -> a.val, setup)...)
    return variables_return(config, EnzymeRules.forward(config, Const(implicit), implicit_activity(RT, implicit), inputs))
end

function EnzymeRules.augmented_primal(config::RevConfig, ::Const{typeof(solution_variables)}, RT::Type{<:Annotation}, vols::Annotation{<:AbstractVector}, numbers::Annotation{<:AbstractVector}, calibration::Annotation{<:CalibrationCache}, setup::Vararg{Annotation, 2})
    x = calibration.val.inputs
    inputs = with_shadows(_ -> zero(x), config, x, vols, numbers)
    implicit = solution_implicit(calibration.val, map(a -> a.val, setup)...)
    r = EnzymeRules.augmented_primal(config, Const(implicit), implicit_activity(RT, implicit), inputs)
    primal = needs_primal(config) ? first(r.primal) : nothing
    return AugmentedReturn(primal, variables_shadow(config, r.shadow), (implicit, r.tape, inputs))
end

function EnzymeRules.reverse(config::RevConfig, ::Const{typeof(solution_variables)}, RT::Type{<:Annotation}, tape, vols::Annotation{<:AbstractVector}, numbers::Annotation{<:AbstractVector}, calibration::Annotation{<:CalibrationCache}, setup::Vararg{Annotation, 2})
    implicit, implicit_tape, inputs = tape
    if !(inputs isa Const)
        EnzymeRules.reverse(config, Const(implicit), implicit_activity(RT, implicit), implicit_tape, inputs)
        n = length(vols.val)
        for i in 1:width(config)
            dx = tangent_of(inputs, i)
            constant_market(vols) || (tangent_of(vols, i) .+= @view(dx[1:n]))
            constant_market(numbers) || (tangent_of(numbers, i) .+= Array(dx[(n+1):end]))
        end
    end
    return (nothing, nothing, nothing, nothing, nothing)
end

# The constants for differentiation of the package. The list, and what is left out of it here, is in src/03_loss/constants.jl. Until Enzyme 0.13.222 an
# inactive call computed sqrt and inv of a ComplexF32 wrong (EnzymeAD/Enzyme.jl#4108, the Heston exponent in Float32, #41 group 7): priceable said
# "cannot be priced", and the rules here called it through invokelatest instead.
for f in setdiff(FinancialCalibrator.CONSTANTS, FinancialCalibrator.NOT_ENZYME)
    @eval EnzymeRules.inactive(::$(typeof(f)), args...) = true
end
# a calibration, captured by the functions that differentiate it, is a constant
EnzymeRules.inactive_type(::Type{<:CalibrationCache}) = true

end # module
