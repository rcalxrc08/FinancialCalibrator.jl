# The market of a calibration, internal (#129): plain numbers read once from the arguments (D-007), which every stage after this one works on.
# spot, dividends (flat-equivalent up to each maturity) and rates are numbers on the host; the strikes and the call flags of `surface`, and `vols`,
# one implied volatility per option in the order of flatview(surface.K), live where the quotes live.
struct QuotedMarket{T <: Real, D <: AbstractVector, R <: AbstractVector, S <: FinancialMonteCarlo.EuropeanOptionSurface, V <: AbstractVector}
    spot::T
    dividends::D
    rates::R
    surface::S
    vols::V
end
# From MarketData, whose options are the out of the money ones, computed where the strikes live.
function QuotedMarket(und::FinancialMonteCarlo.AbstractUnderlying, mktData::MarketData)
    T, rates = mktData.TimeToMaturity, mktData.ZeroRates
    dividends = [implied_dividend(und, t) for t in T]
    is_call = reduce(vcat, [out_of_the_money_calls(mktData.Strikes[i], und.S0, rates[i], dividends[i], T[i]) for i in eachindex(T)])
    surface = FinancialMonteCarlo.EuropeanOptionSurface(T, mktData.Strikes, vectors_between(is_call, maturity_offsets(mktData.Strikes)))
    return QuotedMarket(und.S0, dividends, rates, surface, flat_values(mktData.Volatility))
end
# From the arguments of calibrate: the rate and the dividend of a maturity are the integrals of the curves up to it over the maturity
function QuotedMarket(und::FinancialMonteCarlo.AbstractUnderlying, rate::FinancialMonteCarlo.AbstractZeroRateCurve, surface::FinancialMonteCarlo.EuropeanOptionSurface, vols::AbstractVector)
    check_quotes(surface, vols)
    T = surface.T
    return QuotedMarket(und.S0, [implied_dividend(und, t) for t in T], [zero_rate_to(rate, t) for t in T], surface, flat_quotes(vols))
end
zero_rate_to(rate, t) = FinancialMonteCarlo.integral(rate.r, t) / t
# One value per option of the surface: flat, in the order of flatview(surface.K), or a vector per maturity
flat_quotes(vols::AbstractVector{<:Real}) = vols
flat_quotes(vols::VectorOfVectors) = flat_values(vols)
flat_quotes(vols::AbstractVector{<:AbstractVector}) = reduce(vcat, vols)
# Flat values of the options in the shape in which the caller gave the quotes
shaped_as(::AbstractVector{<:Real}, flat, offsets) = flat
shaped_as(::AbstractVector{<:AbstractVector}, flat, offsets) = vectors_between(flat, offsets)

function check_quotes(surface, vols::AbstractVector{<:Real})
    length(vols) == length(surface) || throw_quotes_mismatch("$(length(vols)) quotes", length(surface))
    return check_storage(surface)
end
function check_quotes(surface, vols::AbstractVector{<:AbstractVector})
    length.(vols) == quote_counts(surface.K) || throw_quotes_mismatch("$(length.(vols)) quotes per maturity", quote_counts(surface.K))
    vols isa VectorOfVectors && !exact_storage(vols) && throw_storage("quotes")
    return check_storage(surface)
end
check_storage(surface) = exact_storage(surface.K) && exact_storage(surface.isCall) ? nothing : throw_storage("strikes and the call flags of the surface")
@noinline throw_quotes_mismatch(quotes, options) = throw(DimensionMismatch("one quote per option of the surface: $quotes for $options options"))
@noinline throw_storage(what) = throw(ArgumentError("the $what must store their values only (a VectorOfVectors built from vectors of vectors)"))

# The number types without derivatives, those that are their own value for FinancialToolbox.PrimalValues
const PlainNumber = Union{AbstractFloat, Integer, Rational, AbstractIrrational}
# The arguments of calibrate without their derivatives, any nesting of dual numbers: the optimizer runs on plain numbers. Arguments without any stay as they are; a curve with
# derivatives becomes the curve through its values at the maturities, all that the loss reads of it.
plain_vector(x::AbstractArray{<:PlainNumber}) = x
plain_vector(x::AbstractArray) = innermost_value.(x)
plain_market(market::QuotedMarket) = QuotedMarket(innermost_value(market.spot), plain_vector(market.dividends), plain_vector(market.rates), market.surface, plain_vector(market.vols))
plain_curves(und, rate, ::QuotedMarket{<:PlainNumber, <:AbstractVector{<:PlainNumber}, <:AbstractVector{<:PlainNumber}}) = und, rate
function plain_curves(und, rate, market::QuotedMarket)
    (; spot, dividends, rates) = plain_market(market)
    curve(values) = FinancialMonteCarlo.ImpliedCurve(values, maturities_of(market))
    return FinancialMonteCarlo.Underlying(spot, curve(dividends)), ZeroRate(curve(rates))
end
function plain_model(model)
    p = FinancialMonteCarlo.parameter_vector(FinancialMonteCarlo.get_parameters(model))
    return eltype(p) <: PlainNumber ? model : FinancialMonteCarlo.with_parameters(model, innermost_value.(p))
end

# What the later stages read of a market, the same for MarketData and QuotedMarket: the maturities, the offsets of their quotes (on the host), the quotes.
maturities_of(market::MarketData) = market.TimeToMaturity
maturities_of(market::QuotedMarket) = market.surface.T
maturity_offsets(market::MarketData) = maturity_offsets(market.Volatility)
maturity_offsets(market::QuotedMarket) = maturity_offsets(market.surface.K)
# The quotes flat, as data: the loss and vol_errors are functions of the
# parameters, and a derivative with respect to the quotes passes them explicitly (`vols`, the conditions of
# calibrated_parameters). No derivative, so that Zygote does not project a cotangent
# onto the VectorOfVectors: on the device that projection is an ArraysOfArrays kernel taking a type argument, which CUDA
# refuses (the GPU test of the Zygote gradient, #25; loss builds its cache inside the differentiated function).
quoted_volatilities(market::MarketData) = flat_values(market.Volatility)
quoted_volatilities(market::QuotedMarket) = market.vols
ChainRulesCore.@non_differentiable quoted_volatilities(::Any)

# The positions of the quotes of maturity i among all of them, flat.
quote_range(market, i::Integer) = maturity_offsets(market)[i]:(maturity_offsets(market)[i+1]-1)
# Values of the quotes in the layout of the surface (the offsets of its maturities, on the host) from their flat vector.
with_surface_layout(market, flat::AbstractVector) = vectors_between(flat, maturity_offsets(market))
# The same market with the quotes `vols`, flat, converted to the array type of its quotes.
with_volatilities(market::QuotedMarket, vols::AbstractVector{<:Real}) = QuotedMarket(market.spot, market.dividends, market.rates, market.surface, convert(typeof(market.vols), vols))
