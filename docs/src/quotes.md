# Prepare your quotes

`calibrate` needs the spot and the dividends, the rates, the options, and one implied volatility for each option. This page builds them from your own numbers, from prices, or from the free quotes of the CBOE.

## Describe the market

Here are three maturities, each with its own strikes:

```@example quotes
using FinancialCalibrator, FinancialMonteCarlo, FinancialFFT

und = Underlying(100.0, 0.01)   # spot, dividend yield
rate = ZeroRate(0.02)
maturities = [0.25, 0.5, 1.0]   # in years
strikes = [[90.0, 95, 100, 105, 110], [80.0, 90, 100, 110, 120], [70.0, 85, 100, 115, 130]]
forwards = und.S0 .* exp.((0.02 - 0.01) .* maturities)
is_call = [K .>= F for (K, F) in zip(strikes, forwards)]
surface = EuropeanOptionSurface(maturities, strikes, is_call)
nothing # hide
```

Rates and yields are continuously compounded. For a curve, give the values and their maturities:

```@example quotes
curve = ZeroRate(ImpliedCurve([0.018, 0.02, 0.022], maturities))
nothing # hide
```

`Underlying` takes a curve of dividends in the same way.

!!! tip "Use the options out of the money"
    Take puts below the forward and calls above it, as `is_call` does here. The price of an option in the money is mostly its intrinsic value, so its implied volatility is not accurate.

## Give the volatilities

Write one volatility for each option, as a vector for each maturity or as one long vector in the same order:

```@example quotes
vols = [
    [0.24, 0.22, 0.20, 0.19, 0.19],
    [0.26, 0.23, 0.20, 0.19, 0.18],
    [0.28, 0.24, 0.21, 0.19, 0.18]]
start = NormalInverseGaussianProcess(0.2, -0.03, 0.16)
calibrate(start, und, rate, CosMethod(1e-6), surface, vols).model
```

### If you have prices

[`implied_vols`](@ref) turns prices into volatilities, in the shape of the prices. It is differentiable, so you can also have sensitivities to the quoted prices.

```@example quotes
prices = [
    [1.14, 2.15, 3.85, 1.96, 0.86],
    [0.84, 2.26, 5.35, 2.09, 0.51],
    [1.02, 3.00, 7.75, 2.94, 0.74]]
implied_vols(und, rate, surface, prices)[1]
```

## Leave out the quotes that carry no information

Far from the money the price of an option hardly depends on its volatility. A small error of the pricing method then becomes a large error in volatility, and disturbs the calibration. [`reliable_quotes`](@ref) removes these quotes:

```@example quotes
far_strikes, far_calls = [60.0, 90, 100, 110, 160], [false, false, true, true, true]
far = EuropeanOptionSurface([0.25], [far_strikes], [far_calls])
kept, kept_vols = reliable_quotes(und, rate, far, [0.30, 0.24, 0.20, 0.19, 0.25])
kept.K[1]
```

It removes `NaN` too, so you can mark a missing quote with it. `calibrate` uses every quote it gets and throws an error for a volatility that is `NaN` or not positive.

## Download quotes from the CBOE

The CBOE publishes delayed quotes of its options. This downloads the current ones, and saves them in a folder of your choice:

```julia
using Dates
id = CalibrationID("SPX", today(), "USD")
source = CboeWebInputStrategy(rate = 0.04, dir = "market_data")
(; und, rate, surface, vols) = adapter(retriever(id, source))
```

To read the saved quotes later, use the same `id` with `CboeInputStrategy(rate = 0.04, dir = "market_data")`.

- The CBOE gives no interest rate: set it with `rate`
- The dividends come from put–call parity, for each maturity
- [`adapter`](@ref) takes the options out of the money and leaves out the unreliable quotes, so the result is ready for `calibrate`

By default the strikes are between 0.8 and 1.2 times the spot. [`CboeInputStrategy`](@ref) has the other options.
