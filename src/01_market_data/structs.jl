
abstract type InputType end

struct IOFileInputStrategy <: InputType end

"""
    CalibrationID(underlying, refDate, currency)
    CalibrationID(; underlying, refDate, currency)

The market data of a calibration: the `underlying` (`"Dax"`, `"SPX"`), the reference date `refDate`, a `Date` or a
string with day, month and year as in `"22Aug2016"` (the names of the data files), and the ISO 4217 code of the
`currency` (`"EUR"`). The three are checked here (#6): a date that does not parse or a currency that is not three capital
letters throws an `ArgumentError`, so that swapped arguments fail at once rather than as a missing file later.
"""
struct CalibrationID
    underlying::String
    refDate::String
    currency::String
    function CalibrationID(underlying::AbstractString, refDate::AbstractString, currency::AbstractString)
        parse_ref_date(refDate)   # throws an ArgumentError with the expected format
        occursin(r"^[A-Z]{3}$", currency) || throw(ArgumentError("the currency of a CalibrationID is an ISO 4217 code such as \"EUR\", not \"$currency\""))
        return new(String(underlying), String(refDate), String(currency))
    end
end
CalibrationID(underlying::AbstractString, refDate::Date, currency::AbstractString) = CalibrationID(underlying, Dates.format(refDate, REF_DATE_FORMAT), currency)
CalibrationID(; underlying::AbstractString, refDate::Union{AbstractString, Date}, currency::AbstractString) = CalibrationID(underlying, refDate, currency)

# The raw data and the day count `basis` (FinancialToolbox's `yearfrac`) its times are measured in: the adapter reads the
# curves and the surface with the same basis that built them (#28). 1 (30/360 SIA) for the files of data/json, 3
# (ACT/365) for the CBOE chains.
struct RawMarketData
    refDate::Date
    SpotString::String
    RfString::String
    ImplDivString::String
    VolatString::String
    basis::Int
    RawMarketData(refDate, SpotStringIn, RfStringIn, ImplDivStringIn, VolatStringIn, basis::Integer = 1) = new(refDate, SpotStringIn, RfStringIn, ImplDivStringIn, VolatStringIn, basis)
end

"""
    MarketData(TimeToMaturity, MaturityDates, ZeroRates, Strikes::Vector{<:Vector}, Volatility::Vector{<:Vector})
    MarketData(TimeToMaturity, MaturityDates, ZeroRates, strikes::Vector, Volatility::Matrix)

Market quotes of a calibration: maturities, zero rates, and one smile per maturity, its strikes and their implied
volatilities: `Strikes[i][j]` is the `j`-th strike of maturity `i` and `Volatility[i][j]` its volatility (#25). Every
maturity has its own strikes, as listed by the market (short maturities cover a narrower range than long ones); the
second form, a strike grid and a matrix (`Volatility[i, j]` the volatility of maturity `i` and strike `j`), gives every
maturity the same strikes. Spot and dividends are not part of it: they belong to the `Underlying` that `adapter`
returns next to it, which the model to calibrate is built on.

`Strikes` and `Volatility` are stored as FinancialMonteCarlo stores the strikes of an `OptionSurface`: one flat vector
each (ArraysOfArrays' `VectorOfVectors`), `mkt.Strikes[i]` the view of maturity `i`. `flatview(mkt.Volatility)` is
every quote, maturity by maturity: the input of [`vol_errors`](@ref) and [`calibrated_parameters`](@ref), which
differentiate with respect to it. The flat vectors can live on any array type, e.g. on the GPU:
`Adapt.adapt(CuArray, mkt)` moves them to the device (the per-maturity vectors and the offsets of the maturities stay
on the host).
"""
struct MarketData{T <: AbstractFloat, K <: VectorOfVectors{T}, V <: VectorOfVectors{T}}
    TimeToMaturity::Vector{T}
    MaturityDates::Vector{Date}
    ZeroRates::Vector{T}
    Strikes::K
    Volatility::V
    function MarketData(TimeToMaturity::Vector{T}, MaturityDates::Vector{Date}, ZeroRates::Vector{T}, Strikes::K, Volatility::V) where {T <: AbstractFloat, K <: VectorOfVectors{T}, V <: VectorOfVectors{T}}
        validate_market_data(TimeToMaturity, MaturityDates, ZeroRates, Strikes, Volatility)
        return new{T, K, V}(TimeToMaturity, MaturityDates, ZeroRates, Strikes, Volatility)
    end
end

# The sizes only, read on the host (the offsets of the maturities stay there on the GPU): no quote is read.
function validate_market_data(TimeToMaturity, MaturityDates, ZeroRates, Strikes, Volatility)
    n = length(TimeToMaturity)
    (length(MaturityDates) == n && length(ZeroRates) == n && length(Strikes) == n) || throw(DimensionMismatch("MarketData needs one maturity date, zero rate and smile per maturity: $n maturities, $(length(MaturityDates)) dates, $(length(ZeroRates)) rates, $(length(Strikes)) smiles"))
    same_layout(Strikes, Volatility) || throw(DimensionMismatch("the strikes and the volatilities of MarketData must have the same number of quotes per maturity: $(quote_counts(Strikes)) and $(quote_counts(Volatility))"))
    all(>(0), quote_counts(Strikes)) || throw(ArgumentError("every maturity of MarketData must have at least one quote: $(quote_counts(Strikes))"))
    (exact_storage(Strikes) && exact_storage(Volatility)) || throw(ArgumentError("the strikes and the volatilities of MarketData must store their quotes only (a VectorOfVectors built from vectors of vectors)"))
    return nothing
end
# The layout of a VectorOfVectors by the public functions of ArraysOfArrays (1.5): the offsets of its vectors in the flat one, on the host also with the
# quotes on a device, never modified here.
maturity_offsets(v::VectorOfVectors) = ArraysOfArrays.internal_element_ptr(v)
same_layout(v::VectorOfVectors, w::VectorOfVectors) = maturity_offsets(v) == maturity_offsets(w)
quote_counts(v::VectorOfVectors) = innerlengths(v)
exact_storage(v::VectorOfVectors) = first(maturity_offsets(v)) == firstindex(fused(v)) && last(maturity_offsets(v)) == lastindex(fused(v)) + 1
# the vectors of `flat` between the offsets; the inner size that ArraysOfArrays asks for is that of the matrices, empty for vectors
vectors_between(flat::AbstractVector, offsets) = VectorOfArrays(flat, offsets, fill((), length(offsets) - 1), ArraysOfArrays.no_consistency_checks)

# The flat strikes or quotes of MarketData: the storage of the VectorOfVectors, which its constructor checks to hold the
# quotes only. ArraysOfArrays' flatview is the same vector, but typed as a Union with a view of it (its storage may be
# longer): the solver of calibrated_parameters would not be inferred, which Enzyme's rules need.
flat_values(v::VectorOfVectors) = fused(v)

# The floating point type is the promotion of the types of all the numeric inputs.
function MarketData(TimeToMaturity::AbstractVector{<:Real}, MaturityDates::AbstractVector{Date}, ZeroRates::AbstractVector{<:Real}, Strikes::AbstractVector{<:AbstractVector{<:Real}}, Volatility::AbstractVector{<:AbstractVector{<:Real}})
    T = float(promote_type(eltype(TimeToMaturity), eltype(ZeroRates), eltype(eltype(Strikes)), eltype(eltype(Volatility))))
    return MarketData(Vector{T}(TimeToMaturity), Vector{Date}(MaturityDates), Vector{T}(ZeroRates), VectorOfVectors{T}(Strikes), VectorOfVectors{T}(Volatility))
end
# One strike grid for every maturity: `Volatility[i, j]` is the volatility of maturity `i` and strike `j`.
function MarketData(TimeToMaturity::AbstractVector{<:Real}, MaturityDates::AbstractVector{Date}, ZeroRates::AbstractVector{<:Real}, Strikes::AbstractVector{<:Real}, Volatility::AbstractMatrix{<:Real})
    size(Volatility) == (length(TimeToMaturity), length(Strikes)) || throw(DimensionMismatch("a volatility matrix of MarketData is maturities × strikes, $(length(TimeToMaturity)) × $(length(Strikes)), not $(size(Volatility))"))
    return MarketData(TimeToMaturity, MaturityDates, ZeroRates, [Strikes for _ in axes(Volatility, 1)], [Volatility[i, :] for i in axes(Volatility, 1)])
end

# The positions of the quotes of maturity i in the flat vector of the quotes, flatview(mktData.Volatility).
quote_range(mktData::MarketData, i::Integer) = maturity_offsets(mktData.Volatility)[i]:(maturity_offsets(mktData.Volatility)[i+1]-1)
# The quotes, or strikes, in the layout of the surface of mktData (the offsets of its maturities, on the host) from
# their flat vector.
with_surface_layout(mktData::MarketData, flat::AbstractVector) = vectors_between(flat, maturity_offsets(mktData.Volatility))
# The same market data with the quotes `vols`, flat, converted to the array type of its quotes.
with_volatilities(mktData::MarketData, vols::AbstractVector{<:Real}) = MarketData(mktData.TimeToMaturity, mktData.MaturityDates, mktData.ZeroRates, mktData.Strikes, with_surface_layout(mktData, convert(typeof(flat_values(mktData.Volatility)), vols)))

Base.eltype(::Type{<:MarketData{T}}) where {T} = T
Base.eltype(::MarketData{T}) where {T} = T

# Dividend yield of `underlying`, flat-equivalent over the maturity `mat`: it is the one the pricers use, so that the
# prices are inverted consistently.
implied_dividend(underlying::FinancialMonteCarlo.AbstractUnderlying, mat::Real) = FinancialMonteCarlo.integral(underlying.d, mat) / mat

# The flat strikes and quotes move to the device; the maturities and the offsets stay on the host, as in
# FinancialMonteCarlo's OptionSurface: ArraysOfArrays' own adapt_structure moves the offsets too, and every Strikes[i]
# would read them back from the device.
Adapt.adapt_structure(to, m::MarketData) = MarketData(m.TimeToMaturity, m.MaturityDates, m.ZeroRates, with_surface_layout(m, Adapt.adapt(to, flat_values(m.Strikes))), with_surface_layout(m, Adapt.adapt(to, flat_values(m.Volatility))))
