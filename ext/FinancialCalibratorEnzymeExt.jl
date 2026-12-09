# Enzyme rules for calibrated_variables, the implicit function of calibrated_parameters built and called. Enzyme cannot
# trace the construction of the implicit function (implicit_calibration): even marked inactive, the struct it returns
# (the market data, the cache, on the GPU device pointers) goes on Enzyme's tape, which fails (a tape type mismatch on
# the host when the solver was not inferred, an LLVM assertion with GPU quotes, #21). The rules below build it as plain
# Julia code and hand it, annotated `Const`, to the Enzyme rules of ImplicitDifferentiation, which return the variables
# and a byproduct: only the variables are kept. The other arguments (model, market data, backends, ...) get no
# derivative, as in the ChainRules rule.
module FinancialCalibratorEnzymeExt

using FinancialCalibrator: CalibrationSolver, calibrated_variables, implicit_calibration, priceable, resize_methods!
using EnzymeCore: Active, Annotation, make_zero, BatchDuplicated, BatchDuplicatedNoNeed, Const, Duplicated, DuplicatedNoNeed
using EnzymeCore.EnzymeRules: EnzymeRules, FwdConfig, RevConfig, AugmentedReturn, needs_primal, needs_shadow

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
output_type(::CalibrationSolver{M, P, D, C, O, S, Z, A, B, G, V, X, Q}) where {M, P, D, C, O, S, Z, A, B, G, V, X, Q} = Tuple{X, Q}
activity_of(::Type{<:Const}, T) = Const{T}
activity_of(::Type{<:Duplicated}, T) = Duplicated{T}
activity_of(::Type{<:DuplicatedNoNeed}, T) = DuplicatedNoNeed{T}
activity_of(::Type{<:BatchDuplicated{<:Any, W}}, T) where {W} = BatchDuplicated{T, W}
activity_of(::Type{<:BatchDuplicatedNoNeed{<:Any, W}}, T) where {W} = BatchDuplicatedNoNeed{T, W}
implicit_activity(RT, implicit) = activity_of(RT, output_type(implicit))

function EnzymeRules.forward(config::FwdConfig, ::Const{typeof(calibrated_variables)}, RT::Type{<:Annotation}, vols::Annotation, setup::Vararg{Annotation, N}) where {N}
    implicit = implicit_calibration(map(a -> a.val, setup)...)
    return variables_return(config, EnzymeRules.forward(config, Const(implicit), implicit_activity(RT, implicit), vols))
end

variables_shadow(::RevConfig{<:Any, true, 1}, shadow) = first(shadow)
variables_shadow(::RevConfig{<:Any, true}, shadow) = map(first, shadow)
variables_shadow(::RevConfig{<:Any, false}, shadow) = nothing

function EnzymeRules.augmented_primal(config::RevConfig, ::Const{typeof(calibrated_variables)}, RT::Type{<:Annotation}, vols::Annotation, setup::Vararg{Annotation, N}) where {N}
    implicit = implicit_calibration(map(a -> a.val, setup)...)
    # the shadows of the variables are those of ImplicitDifferentiation's rule: its reverse pass reads what Enzyme
    # accumulates into them
    r = EnzymeRules.augmented_primal(config, Const(implicit), implicit_activity(RT, implicit), vols)
    primal = needs_primal(config) ? first(r.primal) : nothing
    return AugmentedReturn(primal, variables_shadow(config, r.shadow), (implicit, r.tape))
end

function EnzymeRules.reverse(config::RevConfig, ::Const{typeof(calibrated_variables)}, RT::Type{<:Annotation}, tape, vols::Annotation, setup::Vararg{Annotation, N}) where {N}
    implicit, implicit_tape = tape
    EnzymeRules.reverse(config, Const(implicit), implicit_activity(RT, implicit), implicit_tape, vols)
    # no derivative for the setup; an active number (min_vega) needs a zero
    return (nothing, map(a -> a isa Active ? zero(a.val) : nothing, setup)...)
end

# The check of loss that the values of the parameters can be priced (#42): a Bool, nothing to differentiate. Not
# `inactive`: an inactive call is compiled into Enzyme's code, and so is the body of a rule, with the values Enzyme
# computes there; where those are wrong (EnzymeAD/Enzyme.jl#4108: sqrt and inv of a ComplexF32, the Heston exponent in
# Float32, #41 group 7) it said "cannot be priced", and loss returned Inf with a zero gradient at a point that can be
# priced. The rules call it through invokelatest, a dynamic call into the code Julia compiles: there it says "priceable",
# and loss throws the DomainError of the derivatives (#42).
plain_priceable(args) = Base.invokelatest(priceable, map(a -> a.val, args)...)::Bool
function EnzymeRules.forward(config::FwdConfig, ::Const{typeof(priceable)}, ::Type{<:Const}, args::Vararg{Annotation, N}) where {N}
    p = plain_priceable(args)
    return needs_primal(config) ? p : nothing
end
function EnzymeRules.augmented_primal(config::RevConfig, ::Const{typeof(priceable)}, ::Type{<:Const}, args::Vararg{Annotation, N}) where {N}
    p = plain_priceable(args)
    return AugmentedReturn(needs_primal(config) ? p : nothing, nothing, nothing)
end
EnzymeRules.reverse(::RevConfig, ::Const{typeof(priceable)}, ::Type{<:Const}, tape, args::Vararg{Annotation, N}) where {N} = map(a -> a isa Active ? make_zero(a.val) : nothing, args)
# the widening of the grids of the cache where the objective of the optimizer is Inf (#47): run as is
EnzymeRules.inactive(::typeof(resize_methods!), args...) = true

end # module
