# Run locally only: the real option chain of the SPX on 12 November 2026, as downloaded from the CBOE (13.8 MB, in the
# untracked and git-ignored data/json/cboe/2026-11-12, see data/json/real/README.md). runtests.jl includes this file only when the chain is there.
# Normal Inverse Gaussian is calibrated to the surface, and the calibrated parameters are differentiated with respect to
# the quotes.
using Test
using Dates
using FinancialCalibrator
using FinancialMonteCarlo
using FinancialFFT
using ForwardDiff
using LinearAlgebra

const SPX_DIR = joinpath(@__DIR__, "..", "..", "data", "json", "cboe", "2026-11-12")

@testset "SPX from the CBOE (local)" begin
    (; und, rate, surface, vols) = adapter(retriever(CalibrationID("SPX", "12Nov2026", "USD"), CboeInputStrategy(rate = 0.04, dir = SPX_DIR)))
    @test und.S0 ≈ 7625.79
    # every expiry with its listed strikes between 0.8 and 1.2 of the spot (#25)
    @test length(surface.T) >= 10
    @test all(0.8 * und.S0 .<= flatview(surface.K) .<= 1.2 * und.S0)
    @test all(0.05 .< vols .< 0.6)
    # the skew of an equity index: the lowest strike above the strike nearest to the spot
    last_of = cumsum(length.(surface.K))
    @test all(first(v) > v[argmin(abs.(K .- und.S0))] for (K, v) in zip(surface.K, [vols[(last_of[i]-length(surface.K[i])+1):last_of[i]] for i in eachindex(last_of)]))

    # NIG, NormalInverseGaussianProcess(σ, θ, κ), with σ and κ positive; Lewis, whose derivatives are those of its
    # prices (not Cos for NIG, FinancialFFT#64)
    variables = Parametrization(x -> [exp(x[1]), x[2], exp(x[3])], p -> [log(p[1]), p[2], log(p[3])])
    start = NormalInverseGaussianProcess(0.15, -0.1, 0.5)
    method = LewisMethod(400.0, 40001)
    settings = CalibrationSettings(parametrization = variables)
    parameters_of(model) = FinancialMonteCarlo.parameter_vector(FinancialMonteCarlo.get_parameters(model))
    res = calibrate(start, und, rate, method, surface, vols, settings)
    rms = sqrt(2 * res.diagnostics.loss / length(vols))
    @info "NIG on the SPX surface" model = res.model rms
    @test rms < 0.02
    # the calibration ends where the gradient of the loss vanishes
    model_at(x) = FinancialMonteCarlo.with_parameters(start, variables.to_params(x))
    loss(x) = sum(abs2, implied_vols(und, rate, surface, pricer(model_at(x), und, rate, method, surface)) .- vols) / 2
    @test norm(ForwardDiff.gradient(loss, variables.from_params(FinancialMonteCarlo.get_parameters(res.model)))) < 1e-8

    # the sensitivity of the calibrated parameters to one quote, by the implicit function theorem, against recalibrating
    i = last_of[2] + 5
    bumped(h) = parameters_of(calibrate(res.model, und, rate, method, surface, [j == i ? v + h : v + zero(h) for (j, v) in enumerate(vols)], settings).model)
    ∂p = ForwardDiff.derivative(bumped, 0.0)
    # 1e-4: smaller bumps are below the stopping tolerance of the recalibrations (1e-6 is off by 2%)
    h = 1e-4
    @test ∂p ≈ (bumped(h) - bumped(-h)) / 2h rtol = 1e-3
end
