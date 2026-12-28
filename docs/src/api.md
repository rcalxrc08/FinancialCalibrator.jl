```@raw html
<div class="fc-page-head">
<p class="fc-kicker"><span>Reference</span> Every exported name</p>
```

# API reference

```@raw html
<p class="fc-page-lede">Three verbs: <strong>read</strong> market data, <strong>calibrate</strong> a model,
<strong>differentiate</strong> the calibration. The models and the pricing methods come from other packages, see
<a href="../backends/#Pricing-methods">Pricing methods</a>.</p>
</div>
<div class="fc-grid fc-grid-3">
<div class="fc-card"><span class="fc-card-k is-blue">Calibrate</span><p><a href="#FinancialCalibrator.calibrate"><code>calibrate</code></a> fit a model to a surface<br><a href="#CommonSolve.init"><code>init</code></a>, <a href="#CommonSolve.solve!"><code>solve!</code></a> the same in two steps, to differentiate or to repeat<br><a href="#FinancialCalibrator.Parametrization"><code>Parametrization</code></a> the variables of the search<br><a href="#FinancialCalibrator.default_parametrization"><code>default_parametrization</code></a> one per model<br><a href="#FinancialCalibrator.CalibratedData"><code>CalibratedData</code></a> the result</p></div>
<div class="fc-card"><span class="fc-card-k">Differentiate</span><p><a href="#FinancialCalibrator.sensitivities"><code>sensitivities</code></a> to the market, by name<br><a href="#FinancialCalibrator.calibrated_parameters"><code>calibrated_parameters</code></a> p*(x), differentiable<br><a href="#FinancialCalibrator.market_inputs"><code>market_inputs</code></a> the market as one vector x<br><a href="#FinancialCalibrator.vol_errors"><code>vol_errors</code></a> the residuals<br><a href="#FinancialCalibrator.loss"><code>loss</code></a> half their sum of squares</p></div>
<div class="fc-card"><span class="fc-card-k is-amber">Market data</span><p><a href="#FinancialCalibrator.MarketData"><code>MarketData</code></a> the surface<br><a href="#FinancialCalibrator.retriever"><code>retriever</code></a>, <a href="#FinancialCalibrator.adapter"><code>adapter</code></a> read and parse<br><a href="#FinancialCalibrator.CboeInputStrategy"><code>CboeInputStrategy</code></a>, <a href="#FinancialCalibrator.CboeWebInputStrategy"><code>CboeWebInputStrategy</code></a>, <a href="#FinancialCalibrator.cboe_snapshot"><code>cboe_snapshot</code></a> CBOE quotes</p></div>
</div>
```

## Calibration

```@docs
calibrate
Parametrization
default_parametrization
CalibratedData
```

### In two steps, to differentiate the calibration or to repeat it

```@docs
CalibrationProblem
init
solve!
with_market
```

## Derivatives of the calibration

```@docs
sensitivities
market_inputs
split_market_inputs
calibrated_parameters
vol_errors
FinancialCalibrator.loss
```

## Market data

[`retriever`](@ref) reads the raw data of a calibration and [`adapter`](@ref) turns it into the `Underlying` of the
models and the [`MarketData`](@ref). Besides the bundled DAX surface, [`CboeInputStrategy`](@ref) reads a saved CBOE
option chain, implies the forward and the dividends from put–call parity, and keeps the out of the money volatilities
of every expiry at its own listed strikes; [`CboeWebInputStrategy`](@ref) downloads the current chain and can save it:

```julia
id = CalibrationID("SPX", today(), "USD")
und, mkt = adapter(retriever(id, CboeWebInputStrategy(dir = "market_data")))   # downloaded, and saved in market_data/
und, mkt = adapter(retriever(id, CboeInputStrategy(dir = "market_data")))      # read again from the saved chain
```

```@docs
CalibrationID
MarketData
retriever
adapter
CboeInputStrategy
CboeWebInputStrategy
cboe_snapshot
```

### Option surfaces

`MarketData` has the layout of FinancialMonteCarlo's option surfaces (a smile per maturity, the quotes flat). An
`EuropeanOptionSurface` of FinancialMonteCarlo and a rate curve give market data, and market data give the surface of
its quotes and the curve of its zero rates, on which any pricing method prices the quotes as the loss does (#56): with
the calibrated model, the model prices of the quotes.

```julia
und, mkt = adapter(retriever(CalibrationID("Dax", "22Aug2016", "EUR"), IOFileInputStrategy()))
surface, zero_rate = EuropeanOptionSurface(mkt, und), ZeroRate(mkt)
model = HestonProcess(0.3, 0.2, 0.0, 1.5, -0.6, 0.04)
calibrated = calibrate(model, und, CosMethod(512), mkt).model
# one price for each quote, in the order of flatview(mkt.Volatility)
model_prices = pricer(calibrated, und, zero_rate, CosMethod(512), surface)
# mkt again
MarketData(surface, und, zero_rate; vols = flatview(mkt.Volatility), maturityDates = mkt.MaturityDates)
```

A surface has no dates: without `maturityDates`, `refDate` rebuilds them as `refDate` plus the maturities in days of
365 (data on another day count, as the DAX data on 30/360, then comes back with other dates). The surface copies the
maturities and strikes of `mkt`. `MarketData(surface, und, zero_rate; prices, refDate | maturityDates)` takes market
prices instead, and inverts them; the model
volatilities of the quotes are in `CalibratedData.ModelVolatility`, in the layout of the surface (`NaN` at the quotes the
loss leaves out, where a numerical method may not price an implied volatility).

```@docs
MarketData(::FinancialMonteCarlo.EuropeanOptionSurface, ::FinancialMonteCarlo.AbstractUnderlying, ::FinancialMonteCarlo.ZeroRate)
FinancialMonteCarlo.ZeroRate(::MarketData)
FinancialMonteCarlo.EuropeanOptionSurface(::MarketData, ::FinancialMonteCarlo.AbstractUnderlying)
```

## Index

```@index
```
