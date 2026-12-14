# The market data as an option surface of FinancialMonteCarlo (0.10.2, its #83), and back (#56, D-018). A surface has
# one underlying and one rate curve, while MarketData has a zero rate per maturity and the loss prices each maturity with
# it and with the flat-equivalent dividend of the underlying (D-007). The two agree: ZeroRate(mkt) is the curve whose
# integral up to each maturity is the zero rate of that maturity times the maturity (FinancialMonteCarlo.ImpliedCurve),
# so a surface priced on it, with the underlying and its dividend curve, has the prices of the loss, to rounding. The
# loss keeps pricing maturity by maturity: a surface priced in one call waits for a method that specializes it
# (rcalxrc08/FinancialFFT.jl#92).

# The out of the money options of a smile: calls at the strikes at or above the forward, puts below (the loss, the
# surface of the quotes).
out_of_the_money_calls(K, S0, r, d, t) = K .>= S0 * exp((r - d) * t)

"""
    ZeroRate(mkt::MarketData)

The zero rate curve of `mkt`: piecewise linear instantaneous rates whose integral up to each maturity of `mkt` is its
zero rate times the maturity (`FinancialMonteCarlo.ImpliedCurve`). With `EuropeanOptionSurface(mkt, und)` it prices
the quotes of `mkt` as the loss does maturity by maturity.
"""
FinancialMonteCarlo.ZeroRate(mkt::MarketData) = ZeroRate(FinancialMonteCarlo.ImpliedCurve(mkt.ZeroRates, mkt.TimeToMaturity))

"""
    FinancialMonteCarlo.EuropeanOptionSurface(mkt::MarketData, und)

The European options of the quotes of `mkt`, a smile per maturity at the strikes of `mkt`: out of the money, as in the
loss, calls at the strikes at or above the forward of `und` with the zero rates of `mkt`, puts below. A surface in
FinancialMonteCarlo's sense (0.10.2): `pricer(model, und, ZeroRate(mkt), method, surface)` returns one price per quote,
in the order of `flatview(mkt.Volatility)`, for every pricing method; with the calibrated model, the prices of the quotes.
Build it from market data on the host, and move it with `Adapt.adapt` if needed.
"""
function FinancialMonteCarlo.EuropeanOptionSurface(mkt::MarketData, und::FinancialMonteCarlo.AbstractUnderlying)
    T = mkt.TimeToMaturity
    is_call = [Vector{Bool}(out_of_the_money_calls(mkt.Strikes[i], und.S0, mkt.ZeroRates[i], implied_dividend(und, T[i]), T[i])) for i in eachindex(T)]
    return FinancialMonteCarlo.EuropeanOptionSurface(T, mkt.Strikes, VectorOfVectors(is_call))
end

"""
    MarketData(surface::FinancialMonteCarlo.EuropeanOptionSurface, und, zero_rate; vols, refDate)
    MarketData(surface::FinancialMonteCarlo.EuropeanOptionSurface, und, zero_rate; prices, refDate)

The market data of the options of `surface`: its maturities and strikes, the zero rate of each maturity from
`zero_rate` (a `ZeroRate` of a number or of a curve: its integral up to the maturity over the maturity), and one quote
per option, in the order of `flatview(surface.K)`: the implied volatilities `vols`, or the `prices`, inverted with the
call flags of the surface, those rates and the flat-equivalent dividends of `und` (FinancialToolbox's `blsimpv`). A
surface has no dates: the maturity dates are `refDate` plus the maturities in days of 365 (they are informational, the
pricing reads the maturities). With `surface = EuropeanOptionSurface(mkt, und)` and `zero_rate = ZeroRate(mkt)`, the
inverse of the two, to rounding of the zero rates.
"""
function MarketData(surface::FinancialMonteCarlo.EuropeanOptionSurface, und::FinancialMonteCarlo.AbstractUnderlying, zero_rate::FinancialMonteCarlo.ZeroRate; refDate::Date, vols::Union{Nothing, AbstractVector{<:Real}} = nothing, prices::Union{Nothing, AbstractVector{<:Real}} = nothing)
    (vols === nothing) == (prices === nothing) && throw(ArgumentError("MarketData of a surface takes its quotes as either vols or prices"))
    quotes = something(vols, prices)
    length(quotes) == length(surface) || throw(DimensionMismatch("MarketData of a surface needs one quote per option: $(length(surface)) options, $(length(quotes)) quotes"))
    T = collect(surface.T)
    rates = [FinancialMonteCarlo.integral(zero_rate.r, t) / t for t in T]
    # the quotes of maturity i, on the host, from the offsets of the surface
    offsets = surface.K.elem_ptr .- first(surface.K.elem_ptr) .+ 1
    host_quotes = Array(quotes)
    smile_quotes = [host_quotes[offsets[i]:(offsets[i+1]-1)] for i in eachindex(T)]
    strikes = [Array(surface.K[i]) for i in eachindex(T)]
    if prices !== nothing
        smile_quotes = [blsimpv.(und.S0, strikes[i], rates[i], T[i], smile_quotes[i], implied_dividend(und, T[i]), Array(surface.isCall[i])) for i in eachindex(T)]
    end
    dates = [refDate + Day(round(Int, 365 * t)) for t in T]
    return MarketData(T, dates, rates, strikes, smile_quotes)
end
