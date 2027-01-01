# The Mooncake rules of FinancialCalibrator: that of solution_variables, what calibrate differentiates (#129, D-038), that of the loss, whose `try` Mooncake rejects, and the list of
# constants. The first calls the pullback of the ChainRules rule: Mooncake's @from_rrule converts tangents well only for simple types.
module FinancialCalibratorMooncakeExt

using FinancialCalibrator
using FinancialCalibrator: Calibration, CalibrationSettings
using Mooncake: Mooncake, CoDual, NoRData, primal, tangent, zero_rdata, zero_fcodual, build_rrule, @is_primitive, @zero_derivative, DefaultCtx, ReverseMode

# The constants for differentiation of the package. The list, and what is left out of it here, is in src/03_loss/constants.jl.
for f in setdiff(FinancialCalibrator.CONSTANTS, FinancialCalibrator.NOT_MOONCAKE)
    @eval @zero_derivative DefaultCtx Tuple{$(typeof(f)), Vararg}
end
# A calibration that has run, and the settings of one, are constants: no tangents for the plan (a dictionary behind a lock, FFTW's pointers) and the options of Optim that they hold.
Mooncake.tangent_type(::Type{<:Calibration}) = Mooncake.NoTangent
Mooncake.tangent_type(::Type{<:CalibrationSettings}) = Mooncake.NoTangent

@is_primitive DefaultCtx ReverseMode Tuple{typeof(FinancialCalibrator.solution_variables), AbstractVector{<:Base.IEEEFloat}, AbstractVector{<:Base.IEEEFloat}, Calibration}

function Mooncake.rrule!!(::CoDual{typeof(FinancialCalibrator.solution_variables)}, vols::CoDual{<:AbstractVector{<:Base.IEEEFloat}}, numbers::CoDual{<:AbstractVector{<:Base.IEEEFloat}}, calibration::CoDual{<:Calibration})
    y, market_pullback = FinancialCalibrator.solution_and_pullback(primal(calibration))
    # an array: Mooncake accumulates into it before calling the pullback
    ȳ = zero(y)
    function solution_variables_pullback(::NoRData)
        dvols, dnumbers = market_pullback(ȳ)
        tangent(vols) .+= dvols
        tangent(numbers) .+= dnumbers
        return NoRData(), NoRData(), NoRData(), NoRData()
    end
    return CoDual(y, ȳ), solution_variables_pullback
end

# The loss: Mooncake rejects the try/catch of loss in reverse mode (#40), so this rule runs the try itself around the
# rule Mooncake derives for the loss without it. Where the forward pass throws a numerical failure the loss is Inf with
# a zero gradient, as with ForwardDiff and Enzyme, and as the ChainRules rrule gives Zygote (which Mooncake.@from_rrule
# cannot call: it needs a RuleConfig).
# The derived rules are kept and reused (#41): build_rrule caches the code but returns a copy, whose inner rules
# (LazyDerivedRule, e.g. that of maturity_errors) start unbuilt and whose stacks start empty, so a rule built at every
# call compiled its inner rules again each time (opaque closures, 60% of the Mooncake gradient of the Heston/Cos loss,
# 2026-12-08). A rule is not reentrant while its pullback is pending (its stacks hold that call's state), nor safe
# across threads: each call takes one out of the pool of its signature, or builds one, and gives it back once its
# pullback has run. A rule whose forward pass threw is not given back.
const LOSS_RULES = Dict{Any, Vector{Any}}()
const LOSS_RULES_LOCK = ReentrantLock()

function take_loss_rule(sig, R, args)
    rule = lock(LOSS_RULES_LOCK) do
        pool = get(LOSS_RULES, sig, nothing)
        return isnothing(pool) || isempty(pool) ? nothing : pop!(pool)
    end
    return isnothing(rule) ? build_rrule(FinancialCalibrator.loss_value, R, args...) : rule
end
give_back_loss_rule(sig, rule) = lock(() -> push!(get!(Vector{Any}, LOSS_RULES, sig), rule), LOSS_RULES_LOCK)

@is_primitive DefaultCtx ReverseMode Tuple{typeof(FinancialCalibrator.loss), Type, AbstractVector{<:Real}, Vararg}

function Mooncake.rrule!!(::CoDual{typeof(FinancialCalibrator.loss)}, R::CoDual, args::Vararg{CoDual, N}) where {N}
    primals = map(primal, args)
    sig = Tuple{typeof(FinancialCalibrator.loss_value), Type{primal(R)}, map(typeof, primals)...}
    rule = take_loss_rule(sig, primal(R), primals)
    try
        return loss_rule_call(rule, sig, R, args)
    catch e
        value = FinancialCalibrator.failed_loss(primal(R), e, primals...)
        failure_pullback(_) = (NoRData(), NoRData(), map(a -> zero_rdata(primal(a)), args)...)
        return zero_fcodual(value), failure_pullback
    end
end

# a function barrier: the rule comes out of the pool untyped
function loss_rule_call(rule, sig, R, args)
    value, value_pullback = rule(zero_fcodual(FinancialCalibrator.loss_value), R, args...)
    function loss_pullback(dy)
        rdata = value_pullback(dy)
        give_back_loss_rule(sig, rule)
        return (NoRData(), Base.tail(rdata)...)
    end
    return value, loss_pullback
end

# reduce(vcat, prices) in maturity_errors: Mooncake differentiates it itself since 0.5.74 (chalk-lab/Mooncake.jl#1484;
# before, the KernelAbstractions launch of _typed_vcat! on CuArrays bitcast a CuPtr, #41). The rule of our own that was
# kept for speed is removed: timed as fast (see the PR).

end # module
