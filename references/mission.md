# Mission

_Why the package exists and how to tell whether it succeeds._ (Layer 3 reference: stable, changes only with an entry in
`decisions.md`.)

## Purpose

Calibrate option pricing models (Lévy processes, Heston, shifted lognormal mixture, ...) to an implied volatility
surface, and make the calibrated parameters a differentiable function of the market (the quotes, the spot, the dividends
and the rates), so that market-to-risk derivatives
come from automatic differentiation (implicit function theorem) instead of bumping and recalibrating.

## Goals

- Any pricing method of FinancialMonteCarlo's `pricer(model, zero_rate, method, payoff)` interface calibrates with the
  same call: FinancialFFT's Fourier methods, FinancialMonteCarlo's Monte Carlo, VibratoMonteCarlo, the closed forms of
  `AnalyticMethod`.
- `calibrate` is one function, differentiable in the quotes, the underlying and the rate with ForwardDiff, Zygote,
  Mooncake and Enzyme, on the host and on the GPU (which one to take: `docs/src/backends.md`; every combination: `benchmark/backends/results`, #41).
- The same calibration on the next market: another call, from the last model.
- Generic number types: Float32 works, on the host and on the device.
- Market data from files (`data/json/`) and from the CBOE.

## Constraints

- No package that differentiates is a hard dependency (`dependencies.md`, D-002 in `decisions.md`).
- Spot and dividends belong to the `Underlying` passed next to the model (D-001, D-007).
- Branches on the differentiated path are allowed (D-006); the ones that Zygote records without types are measured first (D-037).
- Julia ≥ 1.11 (`Project.toml`); CI on Julia 1.

## Success criteria

- `test/core.jl`: stationarity of `calibrate` on DAX, synthetic surfaces recovered by every model × method,
  derivatives of `calibrate` equal to −H⁻¹∂ₓ∇L with every backend that is marked as working.
- `benchmark/backends/results` has every backend combination with its timing, or the issue that explains its failure. The documentation shows only what decides a choice.
- The Verify tables of the stage contracts pass in a fresh Kaimon session.

## Non-goals

- Pricing: models and methods live in FinancialMonteCarlo, FinancialFFT, VibratoMonteCarlo, and the closed forms
  (`AnalyticMethod`) in FinancialClosedForms (#19, D-013).
- Black–Scholes formulas and implied volatility: FinancialToolbox (`blsprice`, `blsimpv`).
- A general-purpose optimizer: Optim, plus the Levenberg–Marquardt polish.
