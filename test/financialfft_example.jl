# A calibration written by hand with FinancialFFT (a page of its documentation until 0.11): Heston on four smiles of out of the money
# options, Levenberg–Marquardt on the volatility errors, and the sensitivities of the calibrated parameters to the quoted prices by
# the implicit function theorem. calibrate, differentiated, must give the same parameters and the same sensitivities.
using Test
using FinancialCalibrator
using FinancialCalibrator: implied_vols as surface_vols
using FinancialMonteCarlo
using FinancialFFT
using FinancialToolbox
using ForwardDiff
using LinearAlgebra
using Zygote: Zygote

@testset "The calibration of the FinancialFFT documentation" begin
    # ---- the page, verbatim ----
    S0, r, d = 100.0, 0.02, 0.01
    und = Underlying(S0, d)
    zero_rate = ZeroRate(r)
    maturities = [0.25, 0.5, 1.0, 2.0]
    strikes = collect(70.0:5.0:130.0)
    forward(T) = S0 * exp((r - d) * T)
    smiles = [FinancialMonteCarlo.EuropeanOptionSmile(T, strikes, strikes .>= forward(T)) for T in maturities]
    quote_T = repeat(maturities; inner = length(strikes))
    quote_K = repeat(strikes, length(maturities))
    quote_call = quote_K .>= forward.(quote_T)

    method = CosMethod(2^9)
    heston(p) = HestonProcess(p[1], p[2], zero(p[1]), p[3], p[4], p[5])
    model_prices(p) = reduce(vcat, pricer.(heston(p), und, zero_rate, method, smiles))
    implied_vols(prices) = blsimpv.(S0, quote_K, r, quote_T, prices, d, quote_call)

    p_market = [0.5, 0.2, 1.5, -0.7, 0.04]
    market_prices = model_prices(p_market) .* (1 .+ 0.01 .* sin.(1:length(quote_K)))
    v = implied_vols(market_prices)

    to_p(x) = [exp(x[1]), exp(x[2]), exp(x[3]), tanh(x[4]), exp(x[5])]
    to_x(p) = [log(p[1]), log(p[2]), log(p[3]), atanh(p[4]), log(p[5])]
    vol_errors_page(x, v) = implied_vols(model_prices(to_p(x))) .- v
    jacobian_page(x, v) = ForwardDiff.jacobian(t -> vol_errors_page(t, v), x)
    function calibrate_page(v; x = to_x([0.3, 0.25, 1.0, -0.3, 0.06]), μ = 1e-2, iterations = 100)
        e, J = vol_errors_page(x, v), jacobian_page(x, v)
        for _ = 1:iterations
            g = Array(transpose(J) * e)
            norm(g) < 1e-12 && break
            A = Array(transpose(J) * J)
            δ = -(A + μ * Diagonal(diag(A))) \ g
            e_new, J_new = vol_errors_page(x + δ, v), jacobian_page(x + δ, v)
            S, S_new = sum(abs2, e), sum(abs2, e_new)
            if S_new < S || (S_new < (1 + sqrt(eps(S))) * S && norm(transpose(J_new) * e_new) < norm(g) / 2)
                x, e, J, μ = x + δ, e_new, J_new, μ / 3
            else
                μ *= 4
                μ > 1e12 && break
            end
        end
        return x
    end
    x = calibrate_page(v)
    p = to_p(x)
    J = ForwardDiff.jacobian(t -> vol_errors_page(t, v), x)
    H = ForwardDiff.hessian(t -> sum(abs2, vol_errors_page(t, v)) / 2, x)
    vegas = blsvega.(S0, quote_K, r, quote_T, v, d)
    ∂p_∂m = ForwardDiff.jacobian(to_p, x) * ((H \ transpose(J)) ./ transpose(vegas))

    # ---- the same with FinancialCalibrator ----
    # the page's quotes run maturity by maturity, as those of calibrate; its strikes are a grid, the same for every maturity
    nT, nK = length(maturities), length(strikes)
    surface = FinancialMonteCarlo.EuropeanOptionSurface(maturities, fill(strikes, nT), [strikes .>= forward(T) for T in maturities])
    @test flatview(surface.K) == quote_K && flatview(surface.isCall) == quote_call
    @test surface_vols(und, zero_rate, surface, market_prices) ≈ v rtol = 1e-10
    # HestonProcess(σ, σ₀, λ, κ, ρ, θ): the page's variables, with λ = 0
    variables = Parametrization(y -> [exp(y[1]), exp(y[2]), zero(y[1]), exp(y[3]), tanh(y[4]), exp(y[5])], q -> [log(q[1]), log(q[2]), log(q[4]), atanh(q[5]), log(q[6])])
    settings = CalibrationSettings(parametrization = variables)
    # every quote, as on the page
    res = calibrate(HestonProcess(0.3, 0.25, 0.0, 1.0, -0.3, 0.06), und, zero_rate, method, surface, v, settings)
    of_page(m) = [m.σ, m.σ₀, m.κ, m.ρ, m.θ]
    @test res.model.λ == 0
    # the page stops on the gradient (|Jᵀe| < 1e-12) and accepts a step within the rounding of the loss that halves the
    # gradient, as the polish does: both reach the stationary point (FinancialFFT#102)
    @test of_page(res.model) ≈ p rtol = 1e-8
    # the root mean square error of the page, about 6 basis points of volatility
    @test sqrt(2 * res.diagnostics.loss / length(v)) ≈ sqrt(sum(abs2, vol_errors_page(x, v)) / length(v)) rtol = 1e-6
    @test res.diagnostics.volatilities ≈ implied_vols(model_prices(p)) rtol = 1e-8

    # ∂p*/∂v by ForwardDiff through calibrate, nothing assembled by hand; the quoted prices move the
    # quoted volatilities by 1/vega
    calibrated(w) = calibrate(res.model, und, zero_rate, method, surface, w, settings).model
    ∂p_∂v = ForwardDiff.jacobian(w -> of_page(calibrated(w)), v)
    @test all(iszero, ForwardDiff.gradient(w -> calibrated(w).λ, v))
    @test ∂p_∂v ./ transpose(vegas) ≈ ∂p_∂m rtol = 1e-6
    # and with the quotes given as prices, in one derivative
    from_prices(w) = of_page(calibrated(surface_vols(und, zero_rate, surface, w)))
    @test ForwardDiff.jacobian(from_prices, market_prices) ≈ ∂p_∂m rtol = 1e-6

    # The calibrated model prices what the quotes do not contain, here an Asian option by Monte Carlo (FinancialMonteCarlo,
    # the same seed at every pricing), and the sensitivity of its price to every quoted volatility is one gradient through
    # the pricing and the calibration. It is the chain rule (∂p*/∂v)ᵀ ∇ₚV, and recalibrating and repricing agrees.
    @testset "Sensitivity of an exotic to the quotes" begin
        mc = MonteCarloConfiguration(20_000, 50)
        asian = AsianFixedStrikeOption(1.0, 100.0)
        price(q) = pricer(heston(q), und, zero_rate, mc, asian)
        value(w) = pricer(calibrated(w), und, zero_rate, mc, asian)
        ∂V_∂v = ForwardDiff.gradient(value, v)
        @test ∂V_∂v ≈ transpose(∂p_∂v) * ForwardDiff.gradient(price, of_page(res.model)) rtol = 1e-8
        # small bumps: at the calibrated point the Feller condition does not hold, the variance of the paths reaches its
        # floor, and the price has kinks that a larger bump crosses
        i, h = 30, 1e-6
        bump(s) = (w = copy(v); w[i] += s; w)
        @test ∂V_∂v[i] ≈ (value(bump(h)) - value(bump(-h))) / 2h rtol = 1e-3
        # the spot, the dividends and the rates enter the price directly too: the derivative of the whole, and a spot moved with a new calibration
        function whole(z, option = asian, pricing = mc)
            und_z, rate_z = Underlying(z[1], z[2]), ZeroRate(z[3])
            return pricer(calibrate(res.model, und_z, rate_z, method, surface, v, settings).model, und_z, rate_z, pricing, option)
        end
        z0 = [S0, d, r]
        direct = ForwardDiff.gradient(z -> pricer(res.model, Underlying(z[1], z[2]), ZeroRate(z[3]), mc, asian), z0)
        through_model = transpose(ForwardDiff.jacobian(z -> of_page(calibrate(res.model, Underlying(z[1], z[2]), ZeroRate(z[3]), method, surface, v, settings).model), z0)) * ForwardDiff.gradient(price, of_page(res.model))
        g = ForwardDiff.gradient(whole, z0)
        @test g ≈ direct + through_model rtol = 1e-8
        @test g[1] ≈ (whole(z0 + [1e-4, 0, 0]) - whole(z0 - [1e-4, 0, 0])) / 2e-4 rtol = 1e-3
        # another backend: a European option, whose price every backend differentiates
        european(z) = whole(z, EuropeanOption(1.0, 100.0), method)
        @test Zygote.gradient(european, z0)[1] ≈ ForwardDiff.gradient(european, z0) rtol = 1e-8
    end
end
