# Stage 01: market data

Quotes in, `(underlying, mkt::MarketData)` out.

## Inputs

| Load | Why |
|:--|:--|
| `structs.jl` | `CalibrationID` (checked date and currency; positional, keyword or `Date`, #6), input strategies, `RawMarketData`, `MarketData{T}` (maturities, rates, and a smile per maturity: strikes and vols as ArraysOfArrays `VectorOfVectors`, #25, D-015), `implied_dividend` |
| `retriever_calibration.jl` | reads `data/json/`; `REF_DATE_FORMAT` and `parse_ref_date` |
| `cboe.jl` | CBOE chains: `CboeInputStrategy`, `CboeWebInputStrategy`, `cboe_snapshot`; ACT/365 times (`CBOE_BASIS`, #28); the listed strikes of each expiry within a moneyness range (`moneyness_range`, #25) |
| `adapter_calibration.jl` | JSON → surface (the moneyness points of each maturity, no common grid, #25), `interpolate_linear`, the `ImpliedCurve` of the dividends |
| `option_surface.jl` | FinancialMonteCarlo's `EuropeanOptionSurface` from `MarketData` and back, `ZeroRate(mkt)`, `out_of_the_money_calls` (#56, D-018) |
| `quoted_market.jl` | `QuotedMarket`, internal: the market of a calibration as plain numbers read once (spot, a dividend and a rate per maturity, the `EuropeanOptionSurface` with its call flags, the quotes flat); `quoted_volatilities`, `quote_range`, `with_volatilities` (#129) |
| `quotes.jl` | `reliable_quotes` (the quotes with enough vega, a maturity without any dropped), `implied_vols` (quotes given as prices, `blsimpv`), `adapted_quotes`, what `adapter` will return (#129) |
| `references/market_data.md` | formats, filters, parity, the sample data, the snapshots folder |
| `references/public_api.md` | where spot and dividends live |

## Process

- A new source is a new input strategy plus a `retriever` method producing the JSON strings of the existing schema, so
  `adapter` is reused.
- The adapter keeps the maturities within the year-fraction thresholds and, in each, the moneyness points within the
  moneyness thresholds (#2); a maturity left without a point is dropped. Every maturity has its own strikes (#25).
- `MarketData` follows FinancialMonteCarlo's `OptionSurface`: flat strikes and quotes (`flatview`), `Strikes[i]` the
  view of maturity `i`, the offsets (`maturity_offsets(v)`, by ArraysOfArrays' public functions) on the host also when the flat vectors are on the device.
- No interpolation package: linear in the year fraction, flat outside the nodes.

## Outputs

`adapter(raw, T)` returns the `Underlying` (spot, implied dividend curve: a FinancialMonteCarlo `RateCurve` of `SVector`s,
isbits since FinancialMonteCarlo 0.9) and `MarketData{T}`; `option_surface.jl` the surface of the quotes and the curve of
the zero rates of a `MarketData`, and a `MarketData` from a FinancialMonteCarlo surface (#56). Checked by the core testset of `test/runtests.jl` and
`test/cboe.jl`.

## Verify (Kaimon)

Run in a session of this project after a change here (`ex(q = false, ...)`; setup: `using FinancialCalibrator, FinancialMonteCarlo, FinancialToolbox, Test, Dates; const FC = FinancialCalibrator`). Observed 2026-12-08, Julia 1.13.4, FinancialMonteCarlo 0.10.4.

| Check | Expect |
|:--|:--|
| `und, mkt = adapter(retriever(CalibrationID("Dax", "22Aug2016", "EUR"), IOFileInputStrategy()))` | `mkt isa MarketData{Float64}`, `length.(mkt.Volatility) == fill(12, 9)`, `isbits(und)` |
| `CalibrationID("22Aug2016", "Dax", "EUR")`, `CalibrationID(refDate = Date(2016, 8, 22), underlying = "Dax", currency = "EUR").refDate` | `ArgumentError`; `"22Aug2016"` |
