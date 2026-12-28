# Everything the loss needs that depends neither on the parameters nor on the optimizer iteration: the quotes that enter
# it, the smiles, the rates and the dividends of each maturity, and the pricing method in the mode of the strikes
# (calibration_method: CudaMode for a CuArray). Built once per calibration: the with_mode of a MonteCarloConfiguration
# rebuilds its random state.
# Each smile holds out of the money options only, puts below the forward and calls above it: an in the money option is
# mostly intrinsic value, and its implied volatility is ill-conditioned. For the same reason the quotes whose vega, at the
# quoted volatility, is below `min_vega * S0` are left out: their prices are so small that the error of a numerical
# method is a large error in volatility, and it moves erratically with the parameters (on the DAX surface one such quote,
# priced 1e-10, keeps the loss from being smooth at the 1e-6 level).
function loss_cache(model::FinancialMonteCarlo.BaseProcess, und::FinancialMonteCarlo.AbstractUnderlying, method::FinancialMonteCarlo.AbstractMethod, mktData::MarketData; min_vega::Real = 1e-3)
    S0 = und.S0
    maturities, rates = mktData.TimeToMaturity, mktData.ZeroRates
    # the strikes of all the maturities, flat; those of maturity i at quote_range(mktData, i) (#25)
    strikes = quoted_strike_values(mktData)
    dividends = [implied_dividend(und, t) for t in maturities]
    # the indices of the quotes kept within their maturity, on the host; the strikes and the call flags live where the
    # strikes live
    quoted = [findall(Array(blsvega.(S0, mktData.Strikes[i], rates[i], maturities[i], mktData.Volatility[i], dividends[i]) .>= min_vega * S0)) for i in eachindex(maturities)]
    # the position of each quote kept in the flat quotes, flatview(mktData.Volatility), maturity by maturity
    quote_positions = [quote_range(mktData, i)[quoted[i]] for i in eachindex(maturities)]
    quoted_strikes = [strikes[p] for p in quote_positions]
    is_call = [out_of_the_money_calls(k, S0, r, d, t) for (k, t, r, d) in zip(quoted_strikes, maturities, rates, dividends)]
    smiles = [FinancialMonteCarlo.EuropeanOptionSmile(t, k, c) for (t, k, c) in zip(maturities, quoted_strikes, is_call)]
    # the maturities that have quotes, and the quotes of all of them in one array each (strikes, rates, maturities, dividends,
    # call flags, and the position of each quote in the flat quotes), so that the implied volatilities of all the
    # maturities are one broadcast and their errors one subtraction, without concatenating them
    # Nothing here mutates an array: Zygote traces loss_cache when it differentiates calibrated_parameters (through
    # implicit_calibration) and rejects any copyto!/fill!, even of constants. The positions stay on the host: indexing
    # the quotes with them moves them to the device, without a bounds check there (see maturity_errors).
    active = [i for i in eachindex(quoted) if !isempty(quoted[i])]
    repeated(values) = reduce(vcat, [zero(quoted_strikes[i]) .+ values[i] for i in active])
    positions = reduce(vcat, quote_positions[active])
    flat = (strikes = reduce(vcat, quoted_strikes[active]), rates = repeated(rates), maturities = repeated(maturities), dividends = repeated(dividends), is_call = reduce(vcat, is_call[active]), positions = positions)
    # the underlying of each maturity with its flat-equivalent dividend, as the rate: the pricers integrate a number, not
    # the dividend curve, at every evaluation (FinancialMonteCarlo#72)
    underlyings = [FinancialMonteCarlo.Underlying(S0, d) for d in dividends]
    zero_rates = [ZeroRate(r) for r in rates]
    # the plan of the method, its sizes chosen at the parameters of `model` for the maturities that have quotes
    plan = calibration_plan(calibration_method(method, strikes), model, underlyings[active], zero_rates[active], smiles[active])
    return (S0 = S0, underlyings = underlyings, quoted = quoted, strikes = quoted_strikes, smiles = smiles, is_call = is_call, zero_rates = zero_rates, rates = rates, dividends = dividends, plan = plan, active = active, flat = flat)
end

# The same cache on another spot, dividends and zero rates (one of each per maturity), of any number type: the quotes in
# the loss, their call flags and the plan are kept. What the implicit function differentiates (05_sensitivities).
function with_market_numbers(cache, S0, dividends, rates)
    repeated(values) = reduce(vcat, [zero(cache.strikes[i]) .+ values[i] for i in cache.active])
    flat = merge(cache.flat, (rates = repeated(rates), dividends = repeated(dividends)))
    return merge(cache, (S0 = S0, underlyings = [FinancialMonteCarlo.Underlying(S0, d) for d in dividends], zero_rates = [ZeroRate(rate) for rate in rates], rates = rates, dividends = dividends, flat = flat))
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
        new_model = FinancialMonteCarlo.with_parameters(model, params)
        # every maturity, also after one that changed
        for i in cache.active
            changed |= widen_sizes!(cache.plan, new_model, cache.underlyings[i], cache.zero_rates[i], cache.smiles[i])
        end
    catch e
        numerical_failure(e) || (trial && e isa ArgumentError) || rethrow()
    end
    return changed
end

# The same cache with a plan of its own, sized at `model` as loss_cache does: widened, it leaves the plan of `cache` as it is.
function with_new_plan(cache, model)
    (; active, underlyings, zero_rates, smiles, plan) = cache
    return merge(cache, (plan = calibration_plan(plan.method, model, underlyings[active], zero_rates[active], smiles[active]),))
end

"""
    vol_errors(params, model, und, method, mktData, cache = loss_cache(model, und, method, mktData); vols = flatview(mktData.Volatility))
    vol_errors(params, model, method, mktData, cache; vols = flatview(mktData.Volatility))

Model implied volatilities minus the quoted ones, for the parameters `params` of `model` on the underlying `und` (spot
and dividends; with a cache, those it was built with): one entry per quote that enters
the loss (see `loss_cache`: out of the money options, vega at least `min_vega * S0`), maturity by maturity. `vols` are
the quoted volatilities, flat as `flatview(mktData.Volatility)` (every quote, maturity by maturity), or shaped as
`mktData.Volatility`. Generic in the number type of `params` and of `vols`, so that it can be differentiated with respect
to both. Throws on invalid parameters, and a `DomainError` on a price that is not positive.

The market itself (spot, dividends, rates, strikes) is a constant for Zygote and Mooncake, which would otherwise carry its derivatives
through every maturity: with them the derivatives of the errors in these inputs are zero, or `nothing`. The derivatives of the calibrated
parameters with respect to every market input come from [`calibrated_parameters`](@ref), with every backend.
"""
vol_errors(params::AbstractVector{<:Number}, model::FinancialMonteCarlo.BaseProcess, und::FinancialMonteCarlo.AbstractUnderlying, method::FinancialMonteCarlo.AbstractMethod, mktData::MarketData, cache = loss_cache(model, und, method, mktData); vols::AbstractVector = quoted_volatilities(mktData)) = vol_errors(params, model, method, mktData, cache; vols = vols)
vol_errors(params::AbstractVector{<:Number}, model::FinancialMonteCarlo.BaseProcess, method::FinancialMonteCarlo.AbstractMethod, mktData::MarketData, cache; vols::AbstractVector = quoted_volatilities(mktData)) = quote_errors(params, model, method, mktData, cache, vols)

# vol_errors with the quotes as a positional argument: what the package differentiates (the loss, the polish, the
# conditions). Zygote differentiates the lowering of a keyword call as well: a keyword is 5x slower than a positional
# argument (a toy `f(x; v::AbstractVector = x)`: 4.8 μs, `f(x, v)`: 1 μs), and one typed by a UnionAll
# (`v::AbstractVector{<:Number}`, the keyword of vol_errors before #25) builds the type at run time, a call with DataType
# arguments whose pullback Zygote generates again at every call (IRTools reflection, 318 μs; 60% of the Zygote gradient
# of the mixture's loss, 2026-12-08, #41).
# Quotes shaped as the surface are checked against its layout and flattened here, once; flat quotes go on as they are.
# Not through an identity function (flat_quotes): Enzyme compiles it as a call that returns the quotes, and when they are
# the constant data of the market (vol_errors with its default, captured in a closure) it cannot prove that returned
# memory inactive: the Jacobian of vol_errors on the Fourier methods needed runtime activity (#41, a regression of #25).
function quote_errors(params, model, method, mktData, cache, vols::VectorOfVectors)
    check_surface_size(vols, mktData)
    return quote_errors(params, model, method, mktData, cache, flatview(vols))
end
function quote_errors(params, model, method, mktData, cache, vols)
    # the model with the parameters of this evaluation (inferred since FinancialMonteCarlo 0.7; the loop
    # over the maturities stays a function of its own, a barrier should a model's type not be inferred).
    new_model = FinancialMonteCarlo.with_parameters(model, params)
    # the positions of the quotes in the cache index the quotes of mktData: checked here on the sizes, on the host, so that
    # maturity_errors reads them without a bounds check, which on the GPU is a reduction read back to the host (a sync)
    check_surface_size(vols, mktData)
    return maturity_errors(new_model, loss_spot(cache), cache, vols)
end

function maturity_errors(new_model, S0, cache, vols)
    # all the maturities are priced first, on one plan, and the prices checked once: the check reads a reduction of the prices back to
    # the host, a synchronization of the GPU that one per maturity would repeat. Then one broadcast for the implied
    # volatilities of all the quotes
    flat = loss_quotes(cache)
    prices = prices_in_loss(loss_method(cache), new_model, S0, cache, flat)
    check_prices(prices, S0, flat)
    # in bounds: the positions come from the offsets of the maturities of the surface, whose size vol_errors has checked
    return blsimpv.(S0, flat.strikes, flat.rates, flat.maturities, prices, flat.dividends, flat.is_call) .- @inbounds(vols[flat.positions])
end

# A closed form prices the quotes of all the maturities in one broadcast, one kernel on the device: each quote has the rate, the dividend and the
# maturity of its smile next to its strike. The other methods price a maturity at a time, on the plan.
prices_in_loss(::AnalyticMethod, new_model, S0, cache, flat) = quote_prices(new_model, S0, flat.strikes, flat.rates, flat.dividends, flat.maturities, flat.is_call)
prices_in_loss(::FinancialMonteCarlo.AbstractMethod, new_model, S0, cache, flat) = all_active_prices(new_model, cache, flat.strikes)

# The prices of the quotes of every maturity with quotes, in order; inferred with dual numbers (tested with `@inferred`):
# the pricer of a maturity is a function of its own, so its return type is known. On host arrays a loop of vcats: the
# closure of a comprehension stores a field of the constant cache next to the active model, which Enzyme rejects in
# Float32 (EnzymeRuntimeActivityError, #41 item 9); a mutation would stop Zygote. Elsewhere (the device, traced arrays) the
# comprehension and one reduce(vcat), which Mooncake differentiates on the device through its rule (#41 group 3b).
function all_active_prices(new_model, cache, ::Array)
    plan = with_model(loss_plan(cache), new_model)
    prices = prices_on(plan, active_market(cache, 1))
    for j = 2:active_count(cache)
        prices = vcat(prices, prices_on(plan, active_market(cache, j)))
    end
    return prices
end
function all_active_prices(new_model, cache, ::AbstractArray)
    plan = with_model(loss_plan(cache), new_model)
    return reduce(vcat, [prices_on(plan, active_market(cache, j)) for j = 1:active_count(cache)])
end

# The model prices of the quotes of maturity i that enter the loss, on the plan of the model: the market of the maturity
# is its own, what the plan computed from the parameters is shared.
prices_on(plan, (und, zero_rate, smile)::Tuple) = vec(solve(with_market(plan, und, zero_rate), smile))
model_prices(new_model, cache, i::Integer) = prices_on(with_model(cache.plan, new_model), maturity_market(cache, i))

# What the errors read of the cache, each part through a function that Zygote and Mooncake take as a constant (constants.jl). Read as fields,
# the parts of the cache are inputs for Zygote, which then accumulates a cotangent for the whole market at every maturity only to drop it: three
# quarters of its gradient of the mixture's loss, nine tenths on Black-Scholes. ForwardDiff and finite differences read no mark: through them the
# errors stay differentiable in the numbers of the market (with_market_numbers, market_columns).
loss_spot(cache) = cache.S0
loss_plan(cache) = cache.plan
loss_method(cache) = cache.plan.method
loss_quotes(cache) = cache.flat
active_count(cache) = length(cache.active)
# the underlying, the zero rate and the smile of maturity i, and of the j-th maturity with quotes
maturity_market(cache, i) = (cache.underlyings[i], cache.zero_rates[i], cache.smiles[i])
active_market(cache, j) = maturity_market(cache, cache.active[j])
ChainRulesCore.@non_differentiable loss_spot(::Any)
ChainRulesCore.@non_differentiable loss_plan(::Any)
ChainRulesCore.@non_differentiable loss_method(::Any)
ChainRulesCore.@non_differentiable loss_quotes(::Any)
ChainRulesCore.@non_differentiable active_count(::Any)
ChainRulesCore.@non_differentiable active_market(::Any, ::Any)

# The checks on the differentiated path are validations (their branches are not traced, #39): named functions marked
# @non_differentiable and called directly, not ChainRulesCore.@ignore_derivatives blocks, whose closures Zygote traces
# (~11 μs each, FinancialMonteCarlo#80, #85; #43). The throws are out of line (Enzyme, EnzymeAD/Enzyme.jl#4053).
@noinline throw_dimension_mismatch(vols, mktData) = throw(DimensionMismatch("vols has $(length(vols)) quotes, the surface of mktData $(length(flat_values(mktData.Volatility)))"))
@noinline throw_layout_mismatch(vols, mktData) = throw(DimensionMismatch("vols has $(quote_counts(vols)) quotes per maturity, the surface of mktData $(quote_counts(mktData.Volatility))"))
@noinline throw_domain_error(value, msg) = throw(DomainError(value, msg))
# The quotes: flat (every quote of the surface, maturity by maturity), or shaped as the surface, a smile per maturity.
check_surface_size(vols::AbstractVector, mktData) = length(vols) == length(flat_values(mktData.Volatility)) ? nothing : throw_dimension_mismatch(vols, mktData)
check_surface_size(vols::VectorOfVectors, mktData) = vols.elem_ptr == mktData.Volatility.elem_ptr ? nothing : throw_layout_mismatch(vols, mktData)
flat_quotes(vols::AbstractVector) = vols
flat_quotes(vols::VectorOfVectors) = flatview(vols)
function check_prices(prices)
    lowest = minimum(prices)
    return lowest > 0 ? nothing : throw_domain_error(lowest, "a model price is not positive")
end
ChainRulesCore.@non_differentiable check_surface_size(::Any, ::Any)
# A price has an upper bound too, the discounted forward of a call and the discounted strike of a put. On the host blsimpv throws the DomainError
# of a price above it. In a GPU kernel its throw reaches the host as a KernelException, which does not say that the parameters cannot be
# priced, and ended the calibration (#113): the CUDA extension checks the bound before the kernel.
check_prices(prices, S0, flat) = check_prices(prices)
ChainRulesCore.@non_differentiable check_prices(::Any)
ChainRulesCore.@non_differentiable check_prices(::Any, ::Any, ::Any)
# The quotes and the strikes of the surface as flat vectors, as data: the loss and vol_errors are functions of the
# parameters, and a derivative with respect to the quotes passes them explicitly (`vols`, the conditions of
# calibrated_parameters); the strikes are never differentiated. No derivative, so that Zygote does not project a cotangent
# onto the VectorOfVectors: on the device that projection is an ArraysOfArrays kernel taking a type argument, which CUDA
# refuses (the GPU test of the Zygote gradient, #25; loss builds its cache inside the differentiated function).
quoted_volatilities(mktData) = flat_values(mktData.Volatility)
quoted_strike_values(mktData) = flat_values(mktData.Strikes)
ChainRulesCore.@non_differentiable quoted_volatilities(::Any)
ChainRulesCore.@non_differentiable quoted_strike_values(::Any)
ChainRulesCore.@non_differentiable widen_plan!(::Any, ::Any, ::Any, ::Any)
ChainRulesCore.@non_differentiable loss_cache(::Any, ::Any, ::Any, ::Any)

implied_volatilities(S0, mktData::MarketData, cache, prices, i::Integer) = blsimpv.(S0, cache.strikes[i], mktData.ZeroRates[i], mktData.TimeToMaturity[i], prices, cache.dividends[i], cache.is_call[i])

# The model implied volatilities of the quotes of maturity i that enter the loss.
function model_volatilities(new_model, S0, mktData::MarketData, cache, i::Integer)
    prices = model_prices(new_model, cache, i)
    check_prices(prices)
    return implied_volatilities(S0, mktData, cache, prices, i)
end

"""
    loss(params, model, und, method, mktData, cache = loss_cache(model, und, method, mktData))
    loss(params, model, method, mktData, cache)

Half the sum of the squared volatility errors of [`vol_errors`](@ref): smooth in the parameters, also where a maturity
is fitted exactly. `Inf` where the parameters cannot be priced (see `numerical_failure`), which an Optim optimizer ranks
as the worst point; any other exception propagates.

Every backend differentiates it, with a zero gradient where it is `Inf`: ForwardDiff and Enzyme through the `try`
(Enzyme without runtime activity since FinancialMonteCarlo 0.9, whose dividend curves are isbits,
FinancialMonteCarlo#79), Zygote through a ChainRules `rrule` and Mooncake through a rule of its extension, both of which
run the `try` themselves around the reverse pass of the loss without it (#40: neither differentiates a `catch`).
"""
loss(params::AbstractVector{<:Number}, model::FinancialMonteCarlo.BaseProcess, und::FinancialMonteCarlo.AbstractUnderlying, method::FinancialMonteCarlo.AbstractMethod, mktData::MarketData, cache = loss_cache(model, und, method, mktData)) = loss(params, model, method, mktData, cache)
loss(params::AbstractVector{<:Number}, model::FinancialMonteCarlo.BaseProcess, method::FinancialMonteCarlo.AbstractMethod, mktData::MarketData{T}, cache) where {T} = loss(promote_type(eltype(params), T), params, model, method, mktData, cache)

# the type of the result as a parameter, so that the loss and the Inf of a failure have the same type. No return type
# assertion: vol_errors is inferred (Float64 and dual numbers, host and device), so the conversion is too.
# A numerical failure is Inf only where the values cannot be priced either: a failure of the derivatives alone
# propagates (#42), an Inf there would be a zero gradient at a point that can be priced, where an optimizer stops
# believing it is stationary (see priceable). The check runs after the try, not in the catch: the catch would keep the
# arguments live into it, and Enzyme then asks for runtime activity on the parameters (measured on Heston/Cos Float32,
# both modes). The exception is thrown again without its original backtrace.
function loss(::Type{R}, params, model, method, mktData, cache) where {R}
    failure = try
        return loss_value(R, params, model, method, mktData, cache)
    catch e
        numerical_failure(e) || rethrow()
        e
    end
    priceable(failure, params, model, method, mktData, cache) && throw(failure)
    # enable with JULIA_DEBUG=FinancialCalibrator to see why
    @debug "loss: parameters that cannot be priced, Inf" params exception = failure
    return R(Inf)
end

# The loss without the try, which is what the reverse rules differentiate.
loss_value(::Type{R}, params, model, method, mktData, cache) where {R} = R(half_squared_errors(params, model, method, mktData, cache, quoted_volatilities(mktData)))

# Half the sum of the squared volatility errors: the errors of vol_errors, then their squares. Every method and backend
# takes this broadcast form: the closed form on the host had a scalar loop of its own (#44), which FinancialToolbox 0.8.5
# and FinancialClosedForms 0.1.4 made the slower one (#61, D-014 superseded).
half_squared_errors(params, model, method, mktData, cache, vols) = sum(abs2, quote_errors(params, model, method, mktData, cache, vols)) / 2

# The same decision for the reverse rules, which run their own try, around the forward pass (not differentiated, so in the
# catch, where rethrow() keeps the backtrace).
function failed_loss(::Type{R}, e, params, model, method, mktData, cache) where {R}
    numerical_failure(e) || rethrow()
    priceable(e, params, model, method, mktData, cache) && rethrow()
    @debug "loss: parameters that cannot be priced, Inf" params exception = e
    return R(Inf)
end

# Whether the parameters can be priced without their derivatives, although pricing them failed. Decided in the arithmetic
# that failed: the lowest price of a deep out-of-the-money quote is at the rounding of the spot, where plain floats can
# give a positive number and dual numbers zero (#98). So dual numbers are priced again with zero partials, and with plain
# floats (which are what Enzyme and the reverse rules have too) the failure is already one of the values. A NaN is no price
# out of its domain but arithmetic that broke down for a number type: there the plain values decide (#42).
# Inactive for Enzyme (its extension): a Bool, nothing to differentiate.
function priceable(failure, params, model, method, mktData, cache)
    values = innermost_value.(params)
    isnan_failure(failure) && return can_price(values, model, method, mktData, cache)
    eltype(params) <: AbstractFloat && return false
    return can_price(oftype.(params, values), model, method, mktData, cache)
end
isnan_failure(failure::DomainError)::Bool = failure.val isa Real && isnan(failure.val)

function can_price(params, model, method, mktData, cache)
    try
        quote_errors(params, model, method, mktData, cache, quoted_volatilities(mktData))
        return true
    catch e
        numerical_failure(e) || rethrow()
        return false
    end
end

# Zygote cannot differentiate a catch (pop_exception, #40), so its rule runs the try itself, around the forward pass of
# the loss without it; where that throws a numerical failure the loss is Inf with a zero gradient, as ForwardDiff and
# Enzyme give through the try. The Mooncake extension has the same rule (Mooncake.@from_rrule passes no RuleConfig).
function ChainRulesCore.rrule(config::ChainRulesCore.RuleConfig{>:ChainRulesCore.HasReverseMode}, ::typeof(loss), ::Type{R}, params, model, method, mktData, cache) where {R}
    value, value_pullback = try
        ChainRulesCore.rrule_via_ad(config, loss_value, R, params, model, method, mktData, cache)
    catch e
        failed_loss(R, e, params, model, method, mktData, cache), nothing
    end
    no_tangents = ntuple(_ -> ChainRulesCore.NoTangent(), 4)
    function loss_pullback(Δ)
        # zero(params), not ZeroTangent(): Zygote turns that into `nothing`, which DifferentiationInterface returns as is
        isnothing(value_pullback) && return (ChainRulesCore.NoTangent(), ChainRulesCore.NoTangent(), zero(params), no_tangents...)
        return (ChainRulesCore.NoTangent(), Base.tail(value_pullback(Δ))...)
    end
    return value, loss_pullback
end

# The exceptions that mean "these parameters cannot be priced", not a bug: a price that is not positive or has no implied
# volatility, or a model constructor rejecting its parameters: both DomainErrors (FinancialMonteCarlo ≥ 0.8 throws a
# DomainError for every parameter out of its domain, #31, FinancialMonteCarlo#71; an AssertionError is now a bug, as
# is the DimensionMismatch of a wrong number of parameters). The default parametrizations keep the constructors from
# failing (the shift of a ShiftedProcess included, α = 1 - e^{-x}); with Parametrization() they can.
# Anything else (a MethodError after an API change, ...) is a bug and propagates (#3). A constant penalty used to stand
# in for the loss there (#24): a plateau that a line search can stall on, and that looked like a value.
numerical_failure(e) = e isa DomainError
