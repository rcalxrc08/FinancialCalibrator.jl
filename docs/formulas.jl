# A theorem checked at build time with Symbolics: Dupire's formula, applied to the closed form of the lognormal mixture
# (AnalyticMethod), returns the local variance that FinancialMonteCarlo simulates (lnm_local_variance), the result of
# Brigo and Mercurio. The price is FinancialToolbox's blkprice traced with a symbolic maturity and strike, so its
# derivatives are exact, not finite differences. The same approach as the formulas of FinancialFFT.jl and
# VibratoMonteCarlo.jl (docs/formulas.jl there).
using Symbolics, Markdown, Printf, FinancialToolbox, FinancialMonteCarlo, FinancialCalibrator

function dupire_check()
    F, η, λ = 100.0, (0.15, 0.35), (0.6, 0.4)
    @variables T K
    # no rates nor dividends: the forward is the spot, and Dupire's formula has no drift terms
    C = sum(λ[j] * blkprice(F, K, 0.0, T, η[j]) for j in eachindex(η))
    dupire = 2 * expand_derivatives(Differential(T)(C)) / (K^2 * expand_derivatives(Differential(K)(Differential(K)(C))))
    local_variance = build_function(dupire, T, K; expression = Val(false))
    price = build_function(C, T, K; expression = Val(false))
    model = LogNormalMixture(η, λ[1:(end-1)])
    logw = map((l, e) -> log(l) - log(e), λ, η)
    rows = map(((0.25, 80.0), (0.25, 100.0), (0.25, 120.0), (1.0, 70.0), (1.0, 100.0), (1.0, 140.0), (3.0, 60.0), (3.0, 180.0))) do (t, k)
        # the traced price is the closed form of the package
        @assert price(t, k) ≈ pricer(model, Underlying(F), ZeroRate(0.0), AnalyticMethod(), EuropeanOption(t, k)) rtol = 1e-12
        a, b = local_variance(t, k), FinancialMonteCarlo.lnm_local_variance(log(k / F), t, η, logw)
        @assert a ≈ b rtol = 1e-10 "Dupire at T = $t, K = $k"
        @sprintf("| %g | %g | %.12f | %.12f | %.1e |", t, k, sqrt(a), sqrt(b), abs(a / b - 1))
    end
    header = "| ``T`` | ``K`` | ``\\sigma(T, K)``, Dupire on the closed form | ``\\sigma(T, K)``, simulated (`lnm_local_variance`) | relative difference of the variances |\n|:--|:--|:--|:--|:--|"
    return Markdown.parse(join([header; collect(rows)], "\n"))
end
