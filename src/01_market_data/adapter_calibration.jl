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
    adapter(raw::RawMarketData, T = Float64; min_vega = 1e-3) -> (; und, rate, surface, vols, dates)

Parse the raw market data into the arguments of [`calibrate`](@ref), in floating point type `T`:

- `und`: the `Underlying`, spot and implied dividend curve;
- `rate`: the `ZeroRate` curve;
- `surface`: the options, a `FinancialMonteCarlo.EuropeanOptionSurface`, out of the money: calls at the strikes at or above the forward, puts below;
- `vols`: their implied volatilities, flat in the order of `flatview(surface.K)`;
- `dates`: the date of each maturity.

```julia
(; und, rate, surface, vols) = adapter(retriever(CalibrationID("Dax", "22Aug2016", "EUR"), IOFileInputStrategy()))
```

Every maturity keeps the moneyness points it is quoted at. The maturities between 0.1 and 5 years are kept, in each the moneyness points between 0.7 and 2, and of these
the quotes that [`reliable_quotes`](@ref) keeps with `min_vega`; zero keeps them all.
"""
function adapter(raw::RawMarketData, ::Type{T} = Float64; min_vega::Real = 1e-3) where {T <: AbstractFloat}
    S0, times, maturity_dates, rates, dividends, strikes, vols = general_adapter_strategy(raw.SpotString, raw.RfString, raw.ImplDivString, raw.VolatString, (0.1, 5.0), (0.7, 2.0), raw.basis)
    maturities = Vector{T}(times)
    curve(values) = FinancialMonteCarlo.ImpliedCurve(Vector{T}(values), maturities)
    und, rate = FinancialMonteCarlo.Underlying(T(S0), curve(dividends)), ZeroRate(curve(rates))
    K = VectorOfVectors{T}(strikes)
    is_call = VectorOfVectors([Vector{Bool}(out_of_the_money_calls(K[i], und.S0, zero_rate_to(rate, t), implied_dividend(und, t), t)) for (i, t) in enumerate(maturities)])
    surface, kept_vols = reliable_quotes(und, rate, FinancialMonteCarlo.EuropeanOptionSurface(maturities, K, is_call), flat_values(VectorOfVectors{T}(vols)); min_vega = min_vega)
    return (und = und, rate = rate, surface = surface, vols = kept_vols, dates = maturity_dates[indexin(surface.T, maturities)])
end
# The out of the money options of a smile: calls at the strikes at or above the forward, puts below
out_of_the_money_calls(K, S0, r, d, t) = K .>= S0 * exp((r - d) * t)
