# Stage 02: pricing

A model and a method price the surface of the quotes, on one plan.

## Inputs

| Load | Why |
|:--|:--|
| `pricer.jl` | `calibration_method(method, strikes)`: the method as given; the CUDA extension switches it to `CudaMode` for `CuArray` strikes. `calibration_plan`: the pricing plan of the loss (FinancialMonteCarlo's `init`), its sizes chosen at the start, for the surface, when they come from a tolerance (`widen!`, D-020) |
| `references/pricing.md` | what each file defines |
| FinancialClosedForms.jl | `AnalyticMethod` and the closed forms (a package of their own since 0.5, #19, D-013): a new closed form goes there |

## Process

- There are no calibrator structs: a model/method pair is a `pricer` method of FinancialMonteCarlo's interface, from
  FinancialClosedForms (`AnalyticMethod`, not re-exported since 0.8), FinancialFFT, FinancialMonteCarlo or VibratoMonteCarlo.

## Outputs

`pricer(model, ZeroRate(r), method, smile)` returns one price per strike, on the device of the strikes. Checked by
`test/runtests.jl` (closed form against Black–Scholes), `test/models_methods.jl` (models × methods), `test/gpu.jl`.

## Verify (Kaimon)

Run in a session of this project after a change here (`ex(q = false, ...)`; setup: `using FinancialCalibrator, FinancialMonteCarlo, FinancialToolbox, Test, Dates; const FC = FinancialCalibrator`). Observed 2026-11-21, Julia 1.13.4, FinancialMonteCarlo 0.9.0.

| Check | Expect |
|:--|:--|
| `bs = BlackScholesProcess(0.2, FinancialMonteCarlo.Underlying(100.0, 0.03))`; `smile = FinancialMonteCarlo.EuropeanOptionSmile(1.0, strikes, strikes .>= 100)` with `strikes = 40.0:10.0:250.0`; `@inferred pricer(bs, ZeroRate(0.01), AnalyticMethod(), smile)` | `Vector{Float64}`, equal to `blsprice.(...)` (max relative difference 0.0) |
| with CUDA, Mooncake and the bench environment: `calibrate` on DAX with `adapt(CuArray, surface)`, `CuArray(vols)` and `CalibrationSettings(autodiff = AutoMooncake(; config = nothing))`, `slnm = ShiftedProcess(LogNormalMixture((0.2, 0.25, 0.3), (0.2, 0.3)), -0.1)` | ForwardDiff on the host to 1e-15 (1e-14 for Black–Scholes); `Base.get_extension(FinancialClosedForms, :FinancialClosedFormsCUDAMooncakeExt)` loaded (moved there, D-013) |
