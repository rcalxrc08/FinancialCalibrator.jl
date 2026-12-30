# The quotes of a surface: those accurate enough to calibrate to, and the implied volatilities of prices (#129).

"""
    reliable_quotes(und, rate, surface, vols; min_vega = 1e-3)

The options of `surface` and their implied volatilities `vols` without the quotes that a numerical method cannot price accurately enough: those whose
Black–Scholes vega, at the quoted volatility, is below `min_vega` times the spot. Their prices are so small that the error of the method
is a large error in volatility. A maturity left without quotes is dropped. [`adapter`](@ref) does this by default, [`calibrate`](@ref) uses every quote it gets.

```julia
surface, vols = reliable_quotes(und, rate, surface, vols)
```

# Arguments
- `und`: the `Underlying`, spot and dividends.
- `rate`: the zero rate, flat or a curve.
- `surface`: a `FinancialMonteCarlo.EuropeanOptionSurface`. Prefer the out of the money options: an option in the money is mostly intrinsic value, and its implied volatility is not
  accurate.
- `vols`: the implied volatilities, flat in the order of `flatview(surface.K)` or a vector per maturity; they are returned in the same shape.
- `min_vega`: the smallest vega kept, relative to the spot.
"""
function reliable_quotes(und::FinancialMonteCarlo.AbstractUnderlying, rate::FinancialMonteCarlo.AbstractZeroRateCurve, surface::FinancialMonteCarlo.EuropeanOptionSurface, vols::AbstractVector; min_vega::Real = 1e-3)
    market = QuotedMarket(und, rate, surface, vols)
    quoted = quotes_with_vega(market, min_vega)
    all(isempty, quoted) && throw_no_quotes(min_vega)
    kept, positions, _ = select_quotes(market, quoted)
    return kept, shaped_as(vols, market.vols[positions], maturity_offsets(kept.K))
end
@noinline throw_no_quotes(min_vega) = throw(ArgumentError("no quote of the surface has a vega of at least $min_vega times the spot"))

"""
    implied_vols(und, rate, surface, prices)

The Black–Scholes implied volatilities of the `prices` of the options of `surface` (FinancialToolbox's `blsimpv`), what [`calibrate`](@ref) takes. Differentiable in the prices, the
spot, the dividends and the rates.

# Arguments
- `und`: the `Underlying`, spot and dividends.
- `rate`: the zero rate, flat or a curve.
- `surface`: a `FinancialMonteCarlo.EuropeanOptionSurface`.
- `prices`: one per option, flat in the order of `flatview(surface.K)` or a vector per maturity; the volatilities are returned in the same shape.
"""
function implied_vols(und::FinancialMonteCarlo.AbstractUnderlying, rate::FinancialMonteCarlo.AbstractZeroRateCurve, surface::FinancialMonteCarlo.EuropeanOptionSurface, prices::AbstractVector)
    market = QuotedMarket(und, rate, surface, prices)
    of_quotes(values) = spread_over_quotes(values, surface.K)
    vols = blsimpv.(market.spot, flat_values(surface.K), of_quotes(market.rates), of_quotes(surface.T), market.vols, of_quotes(market.dividends), flat_values(surface.isCall))
    return shaped_as(prices, vols, maturity_offsets(surface.K))
end

# The quotes with a vega of at least min_vega times the spot, at the quoted volatility: their indices within each maturity, on the host. On the DAX surface one quote
# below 1e-3, priced 1e-10, keeps the loss from being smooth at the 1e-6 level.
function quotes_with_vega(market::QuotedMarket, min_vega)
    (; spot, dividends, rates, surface, vols) = market
    T, smiles = surface.T, with_surface_layout(market, vols)
    return [findall(Array(blsvega.(spot, surface.K[i], rates[i], T[i], smiles[i], dividends[i]) .>= min_vega * spot)) for i in eachindex(T)]
end
every_quote(market::QuotedMarket) = [collect(1:n) for n in quote_counts(market.surface.K)]

# The options of the quotes `quoted` (their indices within each maturity), their positions among all the quotes, on the host, and the maturities that have some.
# Nothing here mutates an array: Zygote traces it and rejects any copyto!/fill!, even of constants.
function select_quotes(market::QuotedMarket, quoted)
    (; surface) = market
    active = [i for i in eachindex(quoted) if !isempty(quoted[i])]
    positions = reduce(vcat, [quote_range(market, i)[quoted[i]] for i in active])
    offsets = cumsum([1; length.(quoted[active])])
    kept = FinancialMonteCarlo.EuropeanOptionSurface(surface.T[active], vectors_between(flat_values(surface.K)[positions], offsets), vectors_between(flat_values(surface.isCall)[positions], offsets))
    return kept, positions, active
end

# A value per maturity repeated over its strikes, where the strikes live
spread_over_quotes(values, K::VectorOfVectors) = reduce(vcat, [zero(K[i]) .+ values[i] for i in eachindex(values)])

# What adapter returns from 0.9.0 on (#129; the name goes to `adapter` when MarketData is removed): the arguments of calibrate, with the out of the money options and the
# reliable quotes only, and the date of each maturity.
function adapted_quotes(raw::RawMarketData, ::Type{T} = Float64; min_vega::Real = 1e-3) where {T <: AbstractFloat}
    S0, times, maturity_dates, rates, dividends, strikes, vols = general_adapter_strategy(raw.SpotString, raw.RfString, raw.ImplDivString, raw.VolatString, (0.1, 5.0), (0.7, 2.0), raw.basis)
    maturities = Vector{T}(times)
    curve(values) = FinancialMonteCarlo.ImpliedCurve(Vector{T}(values), maturities)
    und, rate = FinancialMonteCarlo.Underlying(T(S0), curve(dividends)), ZeroRate(curve(rates))
    K = VectorOfVectors{T}(strikes)
    is_call = VectorOfVectors([Vector{Bool}(out_of_the_money_calls(K[i], und.S0, zero_rate_to(rate, t), implied_dividend(und, t), t)) for (i, t) in enumerate(maturities)])
    surface, kept_vols = reliable_quotes(und, rate, FinancialMonteCarlo.EuropeanOptionSurface(maturities, K, is_call), flat_values(VectorOfVectors{T}(vols)); min_vega = min_vega)
    return (und = und, rate = rate, surface = surface, vols = kept_vols, dates = maturity_dates[indexin(surface.T, maturities)])
end
