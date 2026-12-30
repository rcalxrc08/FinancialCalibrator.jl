```@raw html
<div class="fc-page-head">
<p class="fc-kicker"><span>Reference</span> Every exported name</p>
```

# API reference

```@raw html
<p class="fc-page-lede">Three steps: <strong>read</strong> market data, <strong>calibrate</strong> a model,
<strong>price</strong> with it. The derivatives are those of the function that does the three, by any automatic differentiation package. The models and the pricing methods come from other packages, see
<a href="../backends/#Pricing-methods">Pricing methods</a>.</p>
</div>
<div class="fc-grid fc-grid-3">
<div class="fc-card"><span class="fc-card-k is-blue">Calibrate</span><p><a href="#FinancialCalibrator.calibrate"><code>calibrate</code></a> fit a model to a surface; differentiable<br><a href="#FinancialCalibrator.CalibrationResult"><code>CalibrationResult</code></a> the model and the diagnostics<br><a href="#FinancialCalibrator.CalibrationSettings"><code>CalibrationSettings</code></a> the optimizer and the backends<br><a href="#FinancialCalibrator.Parametrization"><code>Parametrization</code></a> the variables of the search<br><a href="#FinancialCalibrator.default_parametrization"><code>default_parametrization</code></a> one per model</p></div>
<div class="fc-card"><span class="fc-card-k">Quotes</span><p><a href="#FinancialCalibrator.reliable_quotes"><code>reliable_quotes</code></a> those that can be priced accurately<br><a href="#FinancialCalibrator.implied_vols"><code>implied_vols</code></a> from prices to volatilities</p></div>
<div class="fc-card"><span class="fc-card-k is-amber">Market data</span><p><a href="#FinancialCalibrator.retriever"><code>retriever</code></a>, <a href="#FinancialCalibrator.adapter"><code>adapter</code></a> read and parse<br><a href="#FinancialCalibrator.CboeInputStrategy"><code>CboeInputStrategy</code></a>, <a href="#FinancialCalibrator.CboeWebInputStrategy"><code>CboeWebInputStrategy</code></a>, <a href="#FinancialCalibrator.cboe_snapshot"><code>cboe_snapshot</code></a> CBOE quotes</p></div>
</div>
```

The names of version 0.8 and what replaces them: [From 0.8 to 0.9](migration.md).

## Calibration

```@docs
calibrate
FinancialCalibrator.CalibrationResult
CalibrationSettings
Parametrization
default_parametrization
```

## Quotes

The options are an `EuropeanOptionSurface` of FinancialMonteCarlo: the maturities, and the strikes and the call flags of each. Any function here takes and returns the quotes flat, in the order of
`flatview(surface.K)`, or as a vector per maturity.

```@docs
reliable_quotes
implied_vols
```

## Market data

[`retriever`](@ref) reads the raw data of a market and [`adapter`](@ref) turns it into the arguments of [`calibrate`](@ref). Besides the bundled DAX surface, [`CboeInputStrategy`](@ref) reads a saved CBOE
option chain, implies the forward and the dividends from put–call parity, and keeps the out of the money volatilities
of every expiry at its own listed strikes; [`CboeWebInputStrategy`](@ref) downloads the current chain and can save it:

```julia
using Dates
id = CalibrationID("SPX", today(), "USD")
(; und, rate, surface, vols) = adapter(retriever(id, CboeWebInputStrategy(dir = "market_data")))   # downloaded, and saved in market_data/
(; und, rate, surface, vols) = adapter(retriever(id, CboeInputStrategy(dir = "market_data")))      # read again from the saved chain
```

```@docs
CalibrationID
retriever
adapter
CboeInputStrategy
CboeWebInputStrategy
cboe_snapshot
```

## Index

```@index
```
