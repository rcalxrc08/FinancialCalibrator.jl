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
# From the arguments of calibrate: the rate and the dividend of a maturity are the integrals of the curves up to it over the maturity
function QuotedMarket(und::FinancialMonteCarlo.AbstractUnderlying, rate::FinancialMonteCarlo.AbstractZeroRateCurve, surface::FinancialMonteCarlo.EuropeanOptionSurface, vols::AbstractVector)
    check_quotes(surface, vols)
    T = surface.T
    return QuotedMarket(und.S0, [implied_dividend(und, t) for t in T], [zero_rate_to(rate, t) for t in T], surface, flat_quotes(vols))
end
# flat-equivalent over the maturity t, as the pricers read the curves
zero_rate_to(rate, t) = FinancialMonteCarlo.integral(rate.r, t) / t
implied_dividend(und, t) = FinancialMonteCarlo.integral(und.d, t) / t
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
    curve(values) = FinancialMonteCarlo.ImpliedCurve(values, market.surface.T)
    return FinancialMonteCarlo.Underlying(spot, curve(dividends)), ZeroRate(curve(rates))
end
function plain_model(model)
    p = FinancialMonteCarlo.parameter_vector(FinancialMonteCarlo.get_parameters(model))
    return eltype(p) <: PlainNumber ? model : FinancialMonteCarlo.with_parameters(model, innermost_value.(p))
end

# The layout of a VectorOfVectors by the public functions of ArraysOfArrays (1.5): the offsets of its vectors in the flat one, on the host also with the
# quotes on a device, never modified here.
maturity_offsets(v::VectorOfVectors) = ArraysOfArrays.internal_element_ptr(v)
quote_counts(v::VectorOfVectors) = innerlengths(v)
exact_storage(v::VectorOfVectors) = first(maturity_offsets(v)) == firstindex(fused(v)) && last(maturity_offsets(v)) == lastindex(fused(v)) + 1
# the vectors of `flat` between the offsets; the inner size that ArraysOfArrays asks for is that of the matrices, empty for vectors
vectors_between(flat::AbstractVector, offsets) = VectorOfArrays(flat, offsets, fill((), length(offsets) - 1), ArraysOfArrays.no_consistency_checks)
# The flat values: the storage of the VectorOfVectors, checked to hold the quotes only (check_storage). ArraysOfArrays' flatview is the same vector, but typed as
# a Union with a view of it (its storage may be longer): the solution would not be inferred, which Enzyme's rules need.
flat_values(v::VectorOfVectors) = fused(v)
# The positions of the quotes of each maturity among all of them, flat
quote_ranges(K::VectorOfVectors) = [maturity_offsets(K)[i]:(maturity_offsets(K)[i+1]-1) for i in eachindex(K)]
