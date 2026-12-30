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
