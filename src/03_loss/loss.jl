# What the loss needs that depends neither on the parameters nor on the optimizer iteration: the numbers of the market, the options and their quotes, and the
# plan of the pricing method in the mode of the strikes (calibration_method: CudaMode for a CuArray). Built once per calibration: the with_mode of a
# MonteCarloConfiguration rebuilds its random state. `flat` holds one value per quote in one array each, where the quotes live, so that the implied volatilities
# of all the maturities are one broadcast.
function loss_cache(model::FinancialMonteCarlo.BaseProcess, und::FinancialMonteCarlo.AbstractUnderlying, rate::FinancialMonteCarlo.AbstractZeroRateCurve, method::FinancialMonteCarlo.AbstractMethod, market::QuotedMarket)
    (; spot, dividends, rates, surface, vols) = market
    strikes = flat_values(surface.K)
    of_quotes(values) = spread_over_quotes(values, surface.K)
    flat = (strikes = strikes, rates = of_quotes(rates), maturities = of_quotes(surface.T), dividends = of_quotes(dividends), is_call = flat_values(surface.isCall))
    # the options are priced in one call on the plan, whose market is the underlying and the curve of the rates (#129, D-037)
    plan = calibration_plan(calibration_method(method, strikes), model, und, rate, surface)
    return (S0 = spot, rates = rates, dividends = dividends, flat = flat, surface = surface, plan = plan, vols = vols)
end

# The same cache on another spot, dividends and zero rates (one of each per maturity), of any number type; the plan keeps its sizes. What the implicit
# function differentiates (05_sensitivities).
function with_market_numbers(cache, S0, dividends, rates)
    curve(values) = FinancialMonteCarlo.ImpliedCurve(values, cache.surface.T)
    flat = merge(cache.flat, (rates = spread_over_quotes(rates, cache.surface.K), dividends = spread_over_quotes(dividends, cache.surface.K)))
    plan = with_market(cache.plan, FinancialMonteCarlo.Underlying(S0, curve(dividends)), ZeroRate(curve(rates)))
    return merge(cache, (S0 = S0, rates = rates, dividends = dividends, flat = flat, plan = plan))
end

# The sizes of the plan widened to meet the tolerance of its method at the parameters `params` too, where those chosen so
# far do not (FinancialMonteCarlo.widen!): the parameters can move far from the start (Kou on DAX, FinancialFFT#101), and a
# grid chosen at the start may not even price a vertex of the first simplex (Heston on DAX, LewisMethod(1e-6)). Returns
# whether a size changed. Called by the objective of the optimizer where the loss is Inf and by the solver at the
# optimum; never differentiated (a constant for every backend, as priceable).
# Parameters outside the domain of the model (an Inf loss of the objective for that reason, a mixture whose weights
# do not sum below 1) or where the size cannot be chosen (a DomainError of the tolerance): nothing changes there. At a
# `trial` point of the optimizer also where the tolerance needs more nodes than the method allows (an ArgumentError): the
# loss stays Inf and the line search steps back. At the optimum that error is the caller's to see: N_max is too small.
function widen_plan!(cache, model, params, trial::Bool)
    changed = false
    try
        changed = FinancialMonteCarlo.widen!(with_model(cache.plan, FinancialMonteCarlo.with_parameters(model, params)), cache.surface)
    catch e
        numerical_failure(e) || (trial && e isa ArgumentError) || rethrow()
    end
    return changed
end

# The same cache with a plan of its own, sized at `model` as loss_cache does: widened, it leaves the plan of `cache` as it is.
function with_new_plan(cache, model)
    (; plan, surface) = cache
    return merge(cache, (plan = calibration_plan(plan.method, model, plan.underlying, plan.zero_rate, surface),))
end

# The volatility errors: the implied volatilities of `model` with the parameters `params` minus the quotes `vols`, one per option. Generic in the number type of
# both, so that they are differentiated in both. Throws on invalid parameters, and a DomainError on a price that is not positive.
# The market (spot, dividends, rates, strikes) is a constant for Zygote and Mooncake, which would otherwise carry its derivatives through every maturity.
# Positional arguments only on the differentiated path: Zygote differentiates the lowering of a keyword call, 5x slower, and one typed by a UnionAll builds the
# type at run time (318 μs, #41).
function quote_errors(params, model, cache, vols)
    # the model with the parameters of this evaluation; the errors are a function of their own, a barrier should a model's type not be inferred
    return surface_errors(FinancialMonteCarlo.with_parameters(model, params), loss_spot(cache), cache, vols)
end

function surface_errors(new_model, S0, cache, vols)
    # the surface is priced in one call, for every method, and the prices checked once: the check reads a reduction of the prices back to
    # the host, a synchronization of the GPU. Then one broadcast for the implied volatilities of all the quotes
    flat = loss_quotes(cache)
    prices = solve(with_model(loss_plan(cache), new_model), loss_surface(cache))
    check_prices(prices, S0, flat)
    return blsimpv.(S0, flat.strikes, flat.rates, flat.maturities, prices, flat.dividends, flat.is_call) .- vols
end

# What the errors read of the cache, each part through a function that Zygote and Mooncake take as a constant (constants.jl). Read as fields,
# the parts of the cache are inputs for Zygote, which then accumulates a cotangent for the whole market at every maturity only to drop it: three
# quarters of its gradient of the mixture's loss, nine tenths on Black-Scholes. ForwardDiff and finite differences read no mark: through them the
# errors stay differentiable in the numbers of the market (with_market_numbers, market_columns). A derivative in the quotes passes them to quote_errors.
loss_spot(cache) = cache.S0
loss_plan(cache) = cache.plan
loss_surface(cache) = cache.surface
loss_quotes(cache) = cache.flat
loss_vols(cache) = cache.vols
ChainRulesCore.@non_differentiable loss_spot(::Any)
ChainRulesCore.@non_differentiable loss_plan(::Any)
ChainRulesCore.@non_differentiable loss_surface(::Any)
ChainRulesCore.@non_differentiable loss_quotes(::Any)
ChainRulesCore.@non_differentiable loss_vols(::Any)

# The checks on the differentiated path are validations (their branches are not traced, #39): named functions marked
# @non_differentiable and called directly, not ChainRulesCore.@ignore_derivatives blocks, whose closures Zygote traces
# (~11 μs each, FinancialMonteCarlo#80, #85; #43). The throws are out of line (Enzyme, EnzymeAD/Enzyme.jl#4053).
@noinline throw_domain_error(value, msg) = throw(DomainError(value, msg))
function check_prices(prices)
    lowest = minimum(prices)
    return lowest > 0 ? nothing : throw_domain_error(lowest, "a model price is not positive")
end
# A price has two more bounds: the discounted forward of a call or the discounted strike of a put above, and below its value for a volatility of
# zero, which is not zero for an option in the money. On the host blsimpv throws the DomainError of a price outside of them. In a GPU kernel its throw
# reaches the host as a KernelException, which does not say that the parameters cannot be priced, and ended the calibration (#113): the CUDA extension
# checks the bounds before the kernel.
check_prices(prices, S0, flat) = check_prices(prices)
ChainRulesCore.@non_differentiable check_prices(::Any)
ChainRulesCore.@non_differentiable check_prices(::Any, ::Any, ::Any)
ChainRulesCore.@non_differentiable widen_plan!(::Any, ::Any, ::Any, ::Any)
ChainRulesCore.@non_differentiable loss_cache(::Any, ::Any, ::Any, ::Any, ::Any)

# Half the sum of the squared volatility errors: smooth in the parameters, also where a maturity is fitted exactly. `Inf` where the parameters cannot be priced
# (numerical_failure), which an Optim optimizer ranks as the worst point; any other exception propagates. Every backend differentiates it, with a zero gradient
# where it is `Inf`: ForwardDiff and Enzyme through the `try`, Zygote through a ChainRules rule and Mooncake through a rule of its extension, both of which run
# the `try` themselves around the reverse pass of the loss without it (#40: neither differentiates a `catch`).
loss(params::AbstractVector{<:Number}, model::FinancialMonteCarlo.BaseProcess, cache) = loss(promote_type(eltype(params), eltype(loss_vols(cache))), params, model, cache)

# the type of the result as a parameter, so that the loss and the Inf of a failure have the same type. No return type
# assertion: the errors are inferred (Float64 and dual numbers, host and device), so the conversion is too.
# A numerical failure is Inf only where the values cannot be priced either: a failure of the derivatives alone
# propagates (#42), an Inf there would be a zero gradient at a point that can be priced, where an optimizer stops
# believing it is stationary (see priceable). The check runs after the try, not in the catch: the catch would keep the
# arguments live into it, and Enzyme then asks for runtime activity on the parameters (measured on Heston/Cos Float32,
# both modes). The exception is thrown again without its original backtrace.
function loss(::Type{R}, params, model, cache) where {R}
    failure = try
        return loss_value(R, params, model, cache)
    catch e
        numerical_failure(e) || rethrow()
        e
    end
    priceable(failure, params, model, cache) && throw(failure)
    # enable with JULIA_DEBUG=FinancialCalibrator to see why
    @debug "loss: parameters that cannot be priced, Inf" params exception = failure
    return R(Inf)
end

# The loss without the try, which is what the reverse rules differentiate.
loss_value(::Type{R}, params, model, cache) where {R} = R(half_squared_errors(params, model, cache, loss_vols(cache)))
half_squared_errors(params, model, cache, vols) = sum(abs2, quote_errors(params, model, cache, vols)) / 2

# The same decision for the reverse rules, which run their own try, around the forward pass (not differentiated, so in the
# catch, where rethrow() keeps the backtrace).
function failed_loss(::Type{R}, e, params, model, cache) where {R}
    numerical_failure(e) || rethrow()
    priceable(e, params, model, cache) && rethrow()
    @debug "loss: parameters that cannot be priced, Inf" params exception = e
    return R(Inf)
end

# Whether the parameters can be priced without their derivatives, although pricing them failed. Decided in the arithmetic
# that failed: the lowest price of a deep out-of-the-money quote is at the rounding of the spot, where plain floats can
# give a positive number and dual numbers zero (#98). So dual numbers are priced again with zero partials, and with plain
# floats (which are what Enzyme and the reverse rules have too) the failure is already one of the values. A NaN is no price
# out of its domain but arithmetic that broke down for a number type: there the plain values decide (#42).
# Inactive for Enzyme (its extension): a Bool, nothing to differentiate.
function priceable(failure, params, model, cache)
    values = innermost_value.(params)
    isnan_failure(failure) && return can_price(values, model, cache)
    eltype(params) <: AbstractFloat && return false
    return can_price(oftype.(params, values), model, cache)
end
isnan_failure(failure::DomainError)::Bool = failure.val isa Real && isnan(failure.val)

function can_price(params, model, cache)
    try
        quote_errors(params, model, cache, loss_vols(cache))
        return true
    catch e
        numerical_failure(e) || rethrow()
        return false
    end
end

# Zygote cannot differentiate a catch (pop_exception, #40), so its rule runs the try itself, around the forward pass of
# the loss without it; where that throws a numerical failure the loss is Inf with a zero gradient, as ForwardDiff and
# Enzyme give through the try. The Mooncake extension has the same rule (Mooncake.@from_rrule passes no RuleConfig).
# Julia does not infer the `rrule_via_ad` of a rule that Zygote runs, and everything around it was dynamic too: 8% of the gradient of a Black–Scholes loss (FinancialClosedForms#27).
# So the types are said here: the value is an R, the pullback is one dynamic call, and the gradient has the type of an array like the parameters. The model and the cache have no
# derivative: every parameter comes from `params`, and the errors read the cache through constants.
struct LossPullback{P <: AbstractVector, G <: AbstractVector}
    params::P
    pullback::Any
end
function (back::LossPullback{P, G})(Δ) where {P, G}
    # zero(params), not ZeroTangent(): Zygote turns that into `nothing`, which DifferentiationInterface returns as is
    dparams = isnothing(back.pullback) ? zero(back.params) : ChainRulesCore.unthunk(back.pullback(Δ)[3])
    return NoTangent(), NoTangent(), convert(G, dparams)::G, NoTangent(), NoTangent()
end
function ChainRulesCore.rrule(config::ChainRulesCore.RuleConfig{>:ChainRulesCore.HasReverseMode}, ::typeof(loss), ::Type{R}, params, model, cache) where {R}
    value, value_pullback = try
        ChainRulesCore.rrule_via_ad(config, loss_value, R, params, model, cache)
    catch e
        failed_loss(R, e, params, model, cache), nothing
    end
    return value::R, LossPullback{typeof(params), typeof(zero(params))}(params, value_pullback)
end

# The exceptions that mean "these parameters cannot be priced", not a bug: a price that is not positive or has no implied
# volatility, or a model constructor rejecting its parameters: both DomainErrors (FinancialMonteCarlo ≥ 0.8 throws a
# DomainError for every parameter out of its domain, #31, FinancialMonteCarlo#71; an AssertionError is now a bug, as
# is the DimensionMismatch of a wrong number of parameters). The default parametrizations keep the constructors from
# failing (the shift of a ShiftedProcess included, α = 1 - e^{-x}); with Parametrization() they can.
# Anything else (a MethodError after an API change, ...) is a bug and propagates (#3). A constant penalty used to stand
# in for the loss there (#24): a plateau that a line search can stall on, and that looked like a value.
numerical_failure(e) = e isa DomainError
