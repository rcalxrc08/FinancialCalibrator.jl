# API reference

Every exported name. The models, the payoffs and `pricer` are in [FinancialMonteCarlo.jl](https://rcalxrc08.github.io/FinancialMonteCarlo.jl/), the Fourier methods in [FinancialFFT.jl](https://rcalxrc08.github.io/FinancialFFT.jl/).

```@index
```

## Calibration

```@docs
calibrate
FinancialCalibrator.CalibrationResult
CalibrationSettings
Parametrization
default_parametrization
```

## Quotes

These functions take the quotes as a vector for each maturity, or as one vector in the order of `flatview(surface.K)`, and return the same shape.

```@docs
reliable_quotes
implied_vols
```

## Market data

[Prepare your quotes](quotes.md) shows how to use them.

```@docs
CalibrationID
retriever
adapter
CboeInputStrategy
CboeWebInputStrategy
cboe_snapshot
```
