# A curve given as JSON points (maturity date and value): year fractions from `refDate` and values, sorted by maturity.
function parse_curve(points, refDate::Date, basis::Integer)
    t = [yearfrac(refDate, Date(p["maturityDate"]), basis) for p in points]
    order = sortperm(t)
    return t[order], [Float64(p["value"]) for p in points][order]
end

# Linear interpolation of the nodes (x, y) (x increasing) at t, flat beyond the first and the last node.
function interpolate_linear(x::AbstractVector, y::AbstractVector, t::Real)
    t <= first(x) && return first(y)
    t >= last(x) && return last(y)
    i = searchsortedlast(x, t)
    w = (t - x[i]) / (x[i+1] - x[i])
    return muladd(w, y[i+1], (1 - w) * y[i])
end

function general_adapter_strategy(SpotString::String, RfString::String, IdString::String, VolaString::String, YfrTreshold::Tuple{Real, Real} = (0.1, 5.0), MoneynessTreshold::Tuple{Real, Real} = (0.7, 2.0), BasisConvention::Integer = 1)
    spot = JSON.parse(SpotString)[1]
    S0 = Float64(spot["value"])
    refDate = Date(spot["referenceDate"])
    rate_times, rates = parse_curve(JSON.parse(RfString), refDate, BasisConvention)
    dividend_times, dividends = parse_curve(JSON.parse(IdString), refDate, BasisConvention)

    # The surface: the smile of each maturity, its own moneyness points (#25), in a single pass over the points.
    points = JSON.parse(VolaString)
    smiles = Dict{String, Vector{Tuple{Float64, Float64}}}()
    for p in points
        push!(get!(smiles, p["maturityDate"], Tuple{Float64, Float64}[]), (Float64(p["pointValue"]), Float64(p["value"])))
    end
    maturities = sort!(collect(keys(smiles)))
    maturityDates = Date.(maturities)
    times = [yearfrac(refDate, d, BasisConvention) for d in maturityDates]

    # The maturities within the thresholds, and in each the moneyness points within them (#2); a maturity left without
    # a point is left out. The points of a maturity sorted by moneyness, each once.
    rows = Int[]
    strikes, vols = Vector{Float64}[], Vector{Float64}[]
    for (i, m) in enumerate(maturities)
        YfrTreshold[1] < times[i] < YfrTreshold[2] || continue
        smile = sort!(unique(first, filter(p -> MoneynessTreshold[1] < first(p) < MoneynessTreshold[2], smiles[m])))
        isempty(smile) && continue
        push!(rows, i)
        push!(strikes, first.(smile) .* S0)
        push!(vols, last.(smile))
    end
    TimeToMaturity = times[rows]
    # rates and dividends at the maturities of the surface: linear in the year fraction
    ZeroRates = [interpolate_linear(rate_times, rates, t) for t in TimeToMaturity]
    ImpliedDividend = [interpolate_linear(dividend_times, dividends, t) for t in TimeToMaturity]
    return (S0, TimeToMaturity, maturityDates[rows], ZeroRates, ImpliedDividend, strikes, vols)
end

"""
    adapter(raw::RawMarketData, T = Float64) -> (underlying, mkt)

Parse the raw market data. Returns the `Underlying` (spot and implied dividend curve over the maturities) and the
`MarketData` (rates, and the strikes and volatilities of each maturity), both with floating point type `T`. Every
maturity keeps the moneyness points it is quoted at: the surface does not need a quote at every maturity and moneyness
(#25). The maturities between 0.1 and 5 years are kept, and in each the moneyness points between 0.7 and 2.
"""
function adapter(jsonMktDataIN::RawMarketData, ::Type{T} = Float64) where {T <: AbstractFloat}
    ####Input Adapter
    adaptedData=general_adapter_strategy(jsonMktDataIN.SpotString, jsonMktDataIN.RfString, jsonMktDataIN.ImplDivString, jsonMktDataIN.VolatString, (0.1, 5.0), (0.7, 2.0), jsonMktDataIN.basis)
    S0, TimeToMaturity, maturityDates, ZeroRates, ImpliedDividend, Strikes, Volatility = adaptedData

    dividend_curve = FinancialMonteCarlo.ImpliedCurve(Vector{T}(ImpliedDividend), Vector{T}(TimeToMaturity))
    underlying = FinancialMonteCarlo.Underlying(T(S0), dividend_curve)
    mkt = MarketData(Vector{T}(TimeToMaturity), Vector{Date}(maturityDates), Vector{T}(ZeroRates), VectorOfVectors{T}(Strikes), VectorOfVectors{T}(Volatility))
    return underlying, mkt
end
