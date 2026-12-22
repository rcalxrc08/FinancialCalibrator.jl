# Enzyme rules for calibrated_variables, the implicit function of calibrated_parameters built and called. Enzyme cannot
# trace the construction of the implicit function (implicit_calibration): even marked inactive, the struct it returns
# (the calibration, on the GPU device pointers) goes on Enzyme's tape, which fails (a tape type mismatch on
# the host when the solver was not inferred, an LLVM assertion with GPU quotes, #21). The rules below build it as plain
# Julia code and hand it, annotated `Const`, to the Enzyme rules of ImplicitDifferentiation, which return the variables
# and a byproduct: only the variables are kept. The other arguments (the result of the calibration, backends, ...) get no
# derivative, as in the ChainRules rule.
module FinancialCalibratorEnzymeExt

using FinancialCalibrator: CalibrationSolver, calibrated_variables, CalibratedData, CalibrationCache, CalibrationState, implicit_calibration, market_at, priceable, widen_plan!
using EnzymeCore: Active, Annotation, BatchDuplicated, BatchDuplicatedNoNeed, Const, Duplicated, DuplicatedNoNeed
using EnzymeCore.EnzymeRules: EnzymeRules, FwdConfig, RevConfig, AugmentedReturn, needs_primal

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
output_type(::CalibrationSolver{<:CalibrationState{<:Any, <:Any, X, Q}}) where {X, Q} = Tuple{X, Q}
activity_of(::Type{<:Const}, T) = Const{T}
activity_of(::Type{<:Duplicated}, T) = Duplicated{T}
activity_of(::Type{<:DuplicatedNoNeed}, T) = DuplicatedNoNeed{T}
activity_of(::Type{<:BatchDuplicated{<:Any, W}}, T) where {W} = BatchDuplicated{T, W}
activity_of(::Type{<:BatchDuplicatedNoNeed{<:Any, W}}, T) where {W} = BatchDuplicatedNoNeed{T, W}
implicit_activity(RT, implicit) = activity_of(RT, output_type(implicit))

function EnzymeRules.forward(config::FwdConfig, ::Const{typeof(calibrated_variables)}, RT::Type{<:Annotation}, inputs::Annotation, setup::Vararg{Annotation, N}) where {N}
    implicit = implicit_calibration(map(a -> a.val, setup)...)
    return variables_return(config, EnzymeRules.forward(config, Const(implicit), implicit_activity(RT, implicit), inputs))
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
    EnzymeRules.reverse(config, Const(implicit), implicit_activity(RT, implicit), implicit_tape, inputs)
    # no derivative for the setup; an active number (that of a setting) needs a zero
    return (nothing, map(a -> a isa Active ? zero(a.val) : nothing, setup)...)
end

# The check of loss that the values of the parameters can be priced (#42): a Bool, nothing to differentiate. Until
# Enzyme 0.13.222 an inactive call computed sqrt and inv of a ComplexF32 wrong (EnzymeAD/Enzyme.jl#4108, the Heston
# exponent in Float32, #41 group 7): it said "cannot be priced", and the rules here called it through invokelatest instead.
EnzymeRules.inactive(::typeof(priceable), args...) = true
# the widening of the plan of the cache where the objective of the optimizer is Inf (#47): run as is
EnzymeRules.inactive(::typeof(widen_plan!), args...) = true
# the market and the loss cache at the inputs of the solution, constants of the conditions (#75)
EnzymeRules.inactive(::typeof(market_at), args...) = true
# the result of a calibration, captured by the functions that differentiate it, is a constant
EnzymeRules.inactive_type(::Type{<:Union{CalibratedData, CalibrationCache, CalibrationState}}) = true

end # module
