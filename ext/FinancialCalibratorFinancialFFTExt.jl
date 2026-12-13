module FinancialCalibratorFinancialFFTExt

# LewisMethod(ε) and CosMethod(ε) choose their grid for the model, the maturity and the strikes at every pricing
# (FinancialFFT#48): the grid of each maturity is chosen once, when the cache of the loss is built, and widened where the
# optimizer goes beyond it and at the optimum (#47 for Lewis, #55 for COS, D-011).

using FinancialCalibrator, FinancialFFT
using FinancialFFT: LewisMethod, QuadratureGrid, QuadratureTolerance, quadrature_grid

function FinancialCalibrator.maturity_method(method::LewisMethod{<:QuadratureTolerance}, model, und, zero_rate, smile)
    A, N = quadrature_grid(method.grid, method, model, und, zero_rate, smile)
    return LewisMethod(A, N, method.mode)
end

# A grid meets the tolerance of another one if it is as wide and its nodes as close: the truncation error falls with A
# and the aliasing error with the node spacing 2A / (N - 1).
function FinancialCalibrator.method_covers(fixed::LewisMethod{<:QuadratureGrid}, required::LewisMethod{<:QuadratureGrid})
    f, r = fixed.grid, required.grid
    return f.A >= r.A && f.A * (r.N - 1) <= r.A * (f.N - 1)
end

# The grid that covers both: the wider range at the finer spacing, with an odd number of nodes (as quadrature_grid: the
# node 0 keeps its weight), so that the grids only grow and the loss does not move back and forth between two.
function FinancialCalibrator.method_union(fixed::LewisMethod{<:QuadratureGrid}, required::LewisMethod{<:QuadratureGrid})
    f, r = fixed.grid, required.grid
    h = min(2 * f.A / (f.N - 1), 2 * r.A / (r.N - 1))
    half = ceil(Int, max(f.A, r.A) / h)
    return LewisMethod(half * h, 2 * half + 1, fixed.mode)
end

# CosMethod(ε) (#55): the terms and the tail of each maturity, as the fixed form CosMethod(N; tail) that prices as the
# tolerance does at the start, bit for bit (FinancialFFT.cos_fixed_method; with a FinancialFFT without it, CosMethod(ε)
# chooses its terms at every pricing, as before).
@static if isdefined(FinancialFFT, :cos_fixed_method)
    using FinancialFFT: CosMethod, CosTerms, CosTolerance, cos_fixed_method, scaled_tolerance

    # The tail is always a number of the float type of the strikes, the floor of 1e-14 included (scaled as FinancialFFT
    # scales it, so the prices are those of tail = nothing): the methods of the cache share one type, whatever tail a
    # maturity needs now or after resize_methods!.
    function FinancialCalibrator.maturity_method(method::CosMethod{<:CosTolerance}, model, und, zero_rate, smile)
        FT = float(eltype(smile.K))
        fixed = cos_fixed_method(method, model, und, zero_rate, smile)
        return CosMethod(fixed.grid.N; tail = convert(FT, something(fixed.grid.tail, scaled_tolerance(FT, 1e-14))), mode = fixed.mode)
    end

    # A smaller tail widens the range, and the terms needed grow with its width: scaled here by the ratio of the logs of
    # the tails, never below the ratio of the widths (that of a Gaussian tail is its square root, an exponential tail adds
    # a constant, and the spread of the strikes does not scale).
    scaled_terms(grid, tail) = ceil(Int, grid.N * max(log(tail) / log(grid.tail), one(tail)))
    # The fixed form covers the required one if its range is at least as wide (a tail as small) and its terms reach the
    # same frequency on it.
    FinancialCalibrator.method_covers(fixed::CosMethod{<:CosTerms{<:Integer, <:Real}}, required::CosMethod{<:CosTerms{<:Integer, <:Real}}) = fixed.grid.tail <= required.grid.tail && fixed.grid.N >= scaled_terms(required.grid, fixed.grid.tail)
    # The smaller tail with the terms of both on it, so that the methods only grow and the loss does not move back and
    # forth between two.
    function FinancialCalibrator.method_union(fixed::CosMethod{<:CosTerms{<:Integer, <:Real}}, required::CosMethod{<:CosTerms{<:Integer, <:Real}})
        tail = min(fixed.grid.tail, required.grid.tail)
        return CosMethod(max(scaled_terms(fixed.grid, tail), scaled_terms(required.grid, tail)); tail = tail, mode = fixed.mode)
    end
end

end
