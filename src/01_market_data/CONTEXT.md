# Stage 01: market data

Quotes in, the arguments of `calibrate` out: `(; und, rate, surface, vols, dates)`.

## Inputs

| Load | Why |
|:--|:--|
| `structs.jl` | `CalibrationID` (checked date and currency; positional, keyword or `Date`, #6), input strategies, `RawMarketData` |
| `retriever_calibration.jl` | reads `data/json/`; `REF_DATE_FORMAT` and `parse_ref_date` |
| `cboe.jl` | CBOE chains: `CboeInputStrategy`, `CboeWebInputStrategy`, `cboe_snapshot`; ACT/365 times (`CBOE_BASIS`, #28); the listed strikes of each expiry within a moneyness range (`moneyness_range`, #25) |
| `adapter_calibration.jl` | `adapter`: JSON → surface (the moneyness points of each maturity, no common grid, #25), `interpolate_linear`, the `ImpliedCurve`s of the dividends and of the rates, `out_of_the_money_calls` |
| `quoted_market.jl` | `QuotedMarket`, internal: the market of a calibration, read once (spot, a dividend and a rate per maturity, the `EuropeanOptionSurface` with its call flags, the quotes flat), its size checks, `plain_market` (without dual numbers), the offsets of the maturities (`maturity_offsets`, `vectors_between`, `shaped_as`) (#129) |
| `quotes.jl` | `reliable_quotes` (the quotes with enough vega, a maturity without any dropped), `implied_vols` (quotes given as prices, `blsimpv`) (#129) |
| `references/market_data.md` | formats, filters, parity, the sample data, the snapshots folder |
| `references/public_api.md` | the arguments of `calibrate` |

## Process

- A new source is a new input strategy plus a `retriever` method producing the JSON strings of the existing schema, so
  `adapter` is reused.
- The adapter keeps the maturities within the year-fraction thresholds and, in each, the moneyness points within the
  moneyness thresholds (#2); a maturity left without a point is dropped. Every maturity has its own strikes (#25).
- The strikes and the call flags are those of FinancialMonteCarlo's `EuropeanOptionSurface`: flat (`flatview`), the offsets of the maturities (`maturity_offsets(v)`, by
  ArraysOfArrays' public functions) on the host also when the flat vectors are on the device. The quotes are flat in the order of `flatview(surface.K)`, or a vector per maturity.
- Which quotes are used is decided here (`reliable_quotes`, by default in `adapter`), never in the loss.
- No interpolation package: linear in the year fraction, flat outside the nodes.

## Outputs

`adapter(raw, T; min_vega)` returns `und` (spot, implied dividend curve: a FinancialMonteCarlo `RateCurve` of `SVector`s, isbits since FinancialMonteCarlo 0.9), `rate` (the
`ZeroRate` of a curve on the same maturities), `surface` (out of the money: puts below the forward, calls above), `vols` (flat) and `dates` (informational). Checked by
`test/core.jl`, `test/cboe.jl` and, on the device, `test/gpu.jl`.

## Verify (Kaimon)

Run in a session of this project after a change here (`ex(q = false, ...)`; setup: `using FinancialCalibrator, FinancialClosedForms, FinancialMonteCarlo, FinancialToolbox; const FC = FinancialCalibrator; (; und, rate, surface, vols, dates) = adapter(retriever(CalibrationID("Dax", "22Aug2016", "EUR"), IOFileInputStrategy()))`).
Observed 2026-12-30, Julia 1.13.4, FinancialMonteCarlo 0.13.2.

| Check | Expect |
|:--|:--|
| `length(vols), length(surface), length(adapter(retriever(CalibrationID("Dax", "22Aug2016", "EUR"), IOFileInputStrategy()); min_vega = 0).vols)`; `isbits(und)` | `(99, 99, 108)`: 9 quotes of low vega left out; `true` |
| `CalibrationID("22Aug2016", "Dax", "EUR")`, `CalibrationID(refDate = Date(2016, 8, 22), underlying = "Dax", currency = "EUR").refDate` | `ArgumentError`; `"22Aug2016"` |
