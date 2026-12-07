module FinancialCalibratorFinancialFFTExt

# LewisMethod(ε) chooses its grid for the model, the maturity and the strikes at every pricing (FinancialFFT#48): the
# grid of each maturity is chosen once, when the cache of the loss is built, and widened where the optimizer goes
# beyond it and at the optimum (#47, D-011).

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

end
