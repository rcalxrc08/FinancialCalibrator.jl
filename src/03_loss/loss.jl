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
    is_call = [k .>= S0 * exp((r - d) * t) for (k, t, r, d) in zip(quoted_strikes, maturities, rates, dividends)]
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
    # the method of each maturity that has quotes (in the order of active), its size chosen here if the method chooses it
    # from a tolerance (maturity_method, #47). A vector that resize_methods! may update at the optimum: not built by
    # mutation, so Zygote still traces this function.
    method = calibration_method(method, strikes)
    methods = [maturity_method(method, model, underlyings[i], zero_rates[i], smiles[i]) for i in active]
    return (S0 = S0, underlyings = underlyings, quoted = quoted, strikes = quoted_strikes, smiles = smiles, is_call = is_call, zero_rates = zero_rates, dividends = dividends, method = method, methods = methods, active = active, flat = flat)
end

# The methods of the cache widened to meet their tolerance at the parameters `params` too, where those chosen so far do
# not (method_covers, method_union): the parameters can move far from the start (Kou on DAX, FinancialFFT#101), and a
# grid chosen at the start may not even price a vertex of the first simplex (Heston on DAX, LewisMethod(1e-6)). Returns
# whether a method changed. Called by the objective of the optimizer where the loss is Inf and by the solver at the
# optimum; never differentiated (a constant for every backend, as priceable).
# Parameters outside the domain of the model (an Inf loss of the objective for that reason, a mixture whose weights
# do not sum below 1) or where the size cannot be chosen (a DomainError of the tolerance): nothing changes there.
function resize_methods!(cache, model, params)
    changed = false
    try
        new_model = FinancialMonteCarlo.set_parameters!(model, params)
        for (j, i) in enumerate(cache.active)
            required = maturity_method(cache.method, new_model, cache.underlyings[i], cache.zero_rates[i], cache.smiles[i])
            method_covers(cache.methods[j], required) && continue
            cache.methods[j] = method_union(cache.methods[j], required)
            changed = true
        end
    catch e
        numerical_failure(e) || rethrow()
    end
    return changed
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
    # set_parameters! returns a new model, it does not mutate `model` (inferred since FinancialMonteCarlo 0.7; the loop
    # over the maturities stays a function of its own, a barrier should a model's type not be inferred).
    new_model = FinancialMonteCarlo.set_parameters!(model, params)
    # the positions of the quotes in the cache index the quotes of mktData: checked here on the sizes, on the host, so that
    # maturity_errors reads them without a bounds check, which on the GPU is a reduction read back to the host (a sync)
    check_surface_size(vols, mktData)
    return maturity_errors(new_model, cache.S0, cache, vols)
end

# The comprehension over the maturities is inferred with dual numbers (tested with `@inferred`): the pricer of a maturity
# is a function of its own, so its return type is known.
function maturity_errors(new_model, S0, cache, vols)
    # all the maturities are priced first, and the prices checked once: the check reads a reduction of the prices back to
    # the host, a synchronization of the GPU that one per maturity would repeat. Then one broadcast for the implied
    # volatilities of all the quotes
    prices = reduce(vcat, [active_prices(new_model, cache, j) for j in eachindex(cache.active)])
    check_prices(prices)
    flat = cache.flat
    # in bounds: the positions come from the offsets of the maturities of the surface, whose size vol_errors has checked
    return blsimpv.(S0, flat.strikes, flat.rates, flat.maturities, prices, flat.dividends, flat.is_call) .- @inbounds(vols[flat.positions])
end

# The model prices of the quotes that enter the loss, of the j-th maturity that has quotes (cache.active[j]), with its
# method; model_prices takes the index of the maturity.
function active_prices(new_model, cache, j::Integer)
    i = cache.active[j]
    return vec(pricer(new_model, cache.underlyings[i], cache.zero_rates[i], cache.methods[j], cache.smiles[i]))
end
model_prices(new_model, cache, i::Integer) = active_prices(new_model, cache, findfirst(==(i), cache.active))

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
check_price(price) = price > 0 ? nothing : throw_domain_error(price, "a model price is not positive")
ChainRulesCore.@non_differentiable check_price(::Any)
ChainRulesCore.@non_differentiable check_surface_size(::Any, ::Any)
ChainRulesCore.@non_differentiable check_prices(::Any)
# The quotes and the strikes of the surface as flat vectors, as data: the loss and vol_errors are functions of the
# parameters, and a derivative with respect to the quotes passes them explicitly (`vols`, the conditions of
# calibrated_parameters); the strikes are never differentiated. No derivative, so that Zygote does not project a cotangent
# onto the VectorOfVectors: on the device that projection is an ArraysOfArrays kernel taking a type argument, which CUDA
# refuses (the GPU test of the Zygote gradient, #25; loss builds its cache inside the differentiated function).
quoted_volatilities(mktData) = flat_values(mktData.Volatility)
quoted_strike_values(mktData) = flat_values(mktData.Strikes)
ChainRulesCore.@non_differentiable quoted_volatilities(::Any)
ChainRulesCore.@non_differentiable quoted_strike_values(::Any)
ChainRulesCore.@non_differentiable resize_methods!(::Any, ::Any, ::Any)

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
# A numerical failure is Inf only where the values of the parameters cannot be priced either: a failure of the
# derivatives alone propagates (#42), an Inf there would be a zero gradient at a point that can be priced, where an
# optimizer stops believing it is stationary. The check runs after the try, not in the catch: the catch would keep the
# arguments live into it, and Enzyme then asks for runtime activity on the parameters (measured on Heston/Cos Float32,
# both modes). It costs one more evaluation of the errors, on the failure path only; the exception is thrown again
# without its original backtrace.
function loss(::Type{R}, params, model, method, mktData, cache) where {R}
    failure = try
        return loss_value(R, params, model, method, mktData, cache)
    catch e
        numerical_failure(e) || rethrow()
        e
    end
    priceable(params, model, method, mktData, cache) && throw(failure)
    # enable with JULIA_DEBUG=FinancialCalibrator to see why
    @debug "loss: parameters that cannot be priced, Inf" params exception = failure
    return R(Inf)
end

# The loss without the try, which is what the reverse rules differentiate.
loss_value(::Type{R}, params, model, method, mktData, cache) where {R} = R(half_squared_errors(cache.method, params, model, method, mktData, cache, quoted_volatilities(mktData)))

# Half the sum of the squared volatility errors: the errors of vol_errors, then their squares. The closed form on the
# host has a loop of its own (below).
half_squared_errors(::Any, params, model, method, mktData, cache, vols) = sum(abs2, quote_errors(params, model, method, mktData, cache, vols)) / 2

# The closed form on the host, one quote at a time (#44): the kernel of each maturity once (strike_pricer of
# FinancialClosedForms, the prices of `pricer` bit for bit), then its price, its implied volatility and the square of its
# error, accumulated by muladd. No array is allocated: the value, ForwardDiff and Enzyme are about 4% faster than prices
# per maturity, a vcat and one broadcast of blsimpv, Mooncake 15%; Zygote is about 2x slower on the scalar loop (#54).
# On the device (CudaMode) and for traced numbers (the Reactant extension) the broadcast stays.
function half_squared_errors(m::FinancialClosedForms.AnalyticMethod{FinancialMonteCarlo.SerialMode}, params, model, method, mktData, cache, vols)
    scalar_loop(params, vols) || return half_squared_errors(nothing, params, model, method, mktData, cache, vols)
    new_model = FinancialMonteCarlo.set_parameters!(model, params)
    check_surface_size(vols, mktData)
    return analytic_half_squares(new_model, cache, vols)
end
# Zygote differentiates the scalar loop at twice the cost of the broadcast (a pullback per scalar operation, #54): it
# takes the broadcast form, through this rule. Enzyme and Mooncake do not read ChainRules rules here and keep the loop
# (faster for them, #44); ForwardDiff runs it as is.
function ChainRulesCore.rrule(config::ChainRulesCore.RuleConfig{>:ChainRulesCore.HasReverseMode}, ::typeof(half_squared_errors), m::FinancialClosedForms.AnalyticMethod{FinancialMonteCarlo.SerialMode}, args...)
    value, pullback = ChainRulesCore.rrule_via_ad(config, half_squared_errors, nothing, args...)
    broadcast_pullback(Δ) = (ChainRulesCore.NoTangent(), ChainRulesCore.NoTangent(), Base.tail(Base.tail(pullback(Δ)))...)
    return value, broadcast_pullback
end
# Whether the arrays can be read one number at a time: not when Reactant traces them (its extension), where the loop would
# be unrolled over the quotes and the check of each price would branch on a traced number.
scalar_loop(params, vols) = true
function analytic_half_squares(new_model, cache, vols)
    flat, S0 = cache.flat, cache.S0
    K_type = eltype(flat.strikes)
    total = zero(promote_type(FinancialMonteCarlo.price_type(new_model), K_type, eltype(vols)))
    k = 0
    for i in cache.active
        T = cache.smiles[i].T
        price_of = FinancialClosedForms.strike_pricer(new_model, cache.underlyings[i], cache.zero_rates[i], T, K_type)
        for _ in eachindex(cache.strikes[i])
            k += 1
            # in bounds: k runs over the flat quotes, maturity by maturity in the order of cache.active, and the positions
            # come from the offsets of the maturities of the surface, whose size is checked
            @inbounds K, isCall, r, d, position = flat.strikes[k], flat.is_call[k], flat.rates[k], flat.dividends[k], flat.positions[k]
            price = price_of(K, isCall)
            check_price(price)
            error = blsimpv(S0, K, r, T, price, d, isCall) - @inbounds(vols[position])
            total = muladd(error, error, total)
        end
    end
    return total / 2
end

# The same decision for the reverse rules, which run their own try (not differentiated, so in the catch, where rethrow()
# keeps the backtrace).
function failed_loss(::Type{R}, e, params, model, method, mktData, cache) where {R}
    numerical_failure(e) || rethrow()
    priceable(params, model, method, mktData, cache) && rethrow()
    @debug "loss: parameters that cannot be priced, Inf" params exception = e
    return R(Inf)
end

# Whether the values of the parameters, without their derivatives, can be priced. Inactive for Enzyme (its extension):
# a Bool, nothing to differentiate.
function priceable(params, model, method, mktData, cache)
    try
        quote_errors(primal_value.(params), model, method, mktData, cache, quoted_volatilities(mktData))
        return true
    catch e
        numerical_failure(e) || rethrow()
        return false
    end
end

# The value of a number without its derivatives (#42): a method per dual number type in the extensions (ForwardDiff); a
# float is its own value, and so are the arguments of Enzyme and of the reverse rules, whose derivatives live apart.
primal_value(x) = x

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
