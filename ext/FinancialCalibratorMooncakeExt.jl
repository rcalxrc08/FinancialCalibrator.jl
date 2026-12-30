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
using FinancialCalibrator: CalibrationCache
using ChainRulesCore: ChainRulesCore, RuleConfig, NoForwardsMode, NoReverseMode, NoTangent, unthunk
using ImplicitDifferentiation: ImplicitFunction
using Mooncake: Mooncake, CoDual, NoRData, primal, tangent, zero_rdata, zero_fcodual, build_rrule, @is_primitive, @zero_derivative, DefaultCtx, ReverseMode

# The constants for differentiation of the package. The list, and what is left out of it here, is in src/03_loss/constants.jl. Among them
# implicit_calibration, which Mooncake would differentiate, failing on the copies of the quotes from the GPU (its result holds the model and the
# market data, but the rule of implicit_variables gives it no cotangent), and loss_cache, which on the device copies the vega mask to the host with a
# try/finally that Mooncake rejects (#41).
for f in setdiff(FinancialCalibrator.CONSTANTS, FinancialCalibrator.NOT_MOONCAKE)
    @eval @zero_derivative DefaultCtx Tuple{$(typeof(f)), Vararg}
end
# A calibration, captured by the functions that differentiate it (#75), is a constant: no tangents for the
# market data, the plan (a dictionary behind a lock, FFTW's pointers) and the options of Optim it holds.
Mooncake.tangent_type(::Type{<:CalibrationCache}) = Mooncake.NoTangent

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

# What calibrate differentiates (#129): the pullback of the ChainRules rule, with the tangents of the two arguments
@is_primitive DefaultCtx ReverseMode Tuple{typeof(FinancialCalibrator.solution_variables), AbstractVector{<:Base.IEEEFloat}, AbstractVector{<:Base.IEEEFloat}, CalibrationCache, Any, Any}

function Mooncake.rrule!!(::CoDual{typeof(FinancialCalibrator.solution_variables)}, vols::CoDual{<:AbstractVector{<:Base.IEEEFloat}}, numbers::CoDual{<:AbstractVector{<:Base.IEEEFloat}}, calibration::CoDual{<:CalibrationCache}, conditions_backend::CoDual, implicit_backends::CoDual)
    setup = (calibration, conditions_backend, implicit_backends)
    y, market_pullback = FinancialCalibrator.solution_and_pullback(map(primal, setup)...)
    # an array: Mooncake accumulates into it before calling the pullback
    ȳ = zero(y)
    function solution_variables_pullback(::NoRData)
        dvols, dnumbers = market_pullback(ȳ)
        tangent(vols) .+= dvols
        tangent(numbers) .+= dnumbers
        return (NoRData(), NoRData(), NoRData(), map(a -> zero_rdata(primal(a)), setup)...)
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
