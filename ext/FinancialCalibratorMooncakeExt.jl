# A Mooncake rule for the solution of the implicit function of calibrated_parameters (FinancialCalibrator.implicit_variables). ImplicitDifferentiation gives a
# ChainRules rrule for it, which takes a RuleConfig to choose the backends of the conditions; Mooncake's @from_rrule
# calls rules without one, and converts tangents well only for simple types (the implicit function is a struct of
# closures). calibrated_parameters always passes its backends, so the config is never used: a config without modes
# reaches the rrule, and the rule below moves the tangents of the inputs between Mooncake and ChainRules.
# Upstream: ImplicitDifferentiation#239 (open, 2026-12-08) adds Mooncake frule!!/rrule!! for an ImplicitFunction called
# on an Array; when released, the host could drop this rule and gain Mooncake forward mode for calibrated_parameters.
# Keep the rule for the device: #239 rejects inputs that are not an Array (a CuVector of quotes).
module FinancialCalibratorMooncakeExt

using FinancialCalibrator
using FinancialCalibrator: CalibratedData, CalibrationCache, CalibrationState
using ChainRulesCore: ChainRulesCore, RuleConfig, NoForwardsMode, NoReverseMode, NoTangent, unthunk
using ImplicitDifferentiation: ImplicitFunction
using Mooncake: Mooncake, CoDual, NoRData, primal, tangent, zero_rdata, zero_fcodual, build_rrule, @is_primitive, @zero_derivative, DefaultCtx, ReverseMode

# The setup of the implicit function does not depend on the inputs being differentiated (they enter through
# implicit_variables), so it has no derivative; without this, Mooncake would differentiate it, and fail on the copies
# of the quotes from the GPU. Its result holds the arguments (the model, the market data), but no tangent flows into it:
# the rule of implicit_variables gives the implicit function no cotangent.
@zero_derivative DefaultCtx Tuple{typeof(FinancialCalibrator.implicit_calibration), Vararg}
# The loss cache depends neither on the parameters nor on the quotes being differentiated (which quotes enter is a
# selection), so it has no derivative either; the loss and vol_errors build it when it is not passed. On the device it
# copies the vega mask to the host, whose CUDA copy has a try/finally that Mooncake rejects (#41).
@zero_derivative DefaultCtx Tuple{typeof(FinancialCalibrator.loss_cache), Vararg}
# the widening of the plan of the cache where the objective of the optimizer is Inf (#47): no derivative
@zero_derivative DefaultCtx Tuple{typeof(FinancialCalibrator.widen_plan!), Vararg}
# the check of the prices, a reduction of several device arrays there
@zero_derivative DefaultCtx Tuple{typeof(FinancialCalibrator.check_prices), Any, Any, Any}
# The result of a calibration, captured by the functions that differentiate it (#75), is a constant: no tangents for the
# market data, the plan (a dictionary behind a lock, FFTW's pointers) and the options of Optim it holds.
Mooncake.tangent_type(::Type{<:Union{CalibratedData, CalibrationCache, CalibrationState}}) = Mooncake.NoTangent
# Its checks, and the setup that depends on it only.
@zero_derivative DefaultCtx Tuple{typeof(FinancialCalibrator.check_differentiable), Any}
@zero_derivative DefaultCtx Tuple{typeof(FinancialCalibrator.check_market_inputs), Any, Any}
@zero_derivative DefaultCtx Tuple{typeof(FinancialCalibrator.market_numbers), Any, Any}
@zero_derivative DefaultCtx Tuple{typeof(FinancialCalibrator.market_at), Any, Any}
@zero_derivative DefaultCtx Tuple{typeof(FinancialCalibrator.deprecated_form), Any, Any}

struct NoModesConfig <: RuleConfig{Union{NoForwardsMode, NoReverseMode}} end

@is_primitive DefaultCtx ReverseMode Tuple{typeof(FinancialCalibrator.implicit_variables), ImplicitFunction, AbstractVector{<:Base.IEEEFloat}}

function Mooncake.rrule!!(::CoDual{typeof(FinancialCalibrator.implicit_variables)}, implicit::CoDual{<:ImplicitFunction}, inputs::CoDual{<:AbstractVector{<:Base.IEEEFloat}})
    (y, z), pullback = ChainRulesCore.rrule(NoModesConfig(), primal(implicit), primal(inputs))
    # the tangent of the variables, an array: Mooncake accumulates into it before calling the pullback
    ȳ = zero(y)
    function implicit_variables_pullback(::NoRData)
        dx = unthunk(pullback((ȳ, NoTangent()))[2])
        tangent(inputs) .+= dx
        # the implicit function holds numbers (the data of the calibration): its rdata is not NoRData, and it gets no
        # cotangent, as in the rrule of ImplicitDifferentiation
        return NoRData(), zero_rdata(primal(implicit)), NoRData()
    end
    return CoDual(y, ȳ), implicit_variables_pullback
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
