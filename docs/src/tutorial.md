# Tutorial: from option quotes to the risk of an exotic

You will fit two models to the quotes of the DAX, price an option that nobody quotes, and find which quotes move its price. It takes seven short blocks of code, and you can run them as they are after the [installation](index.md#Install).

## Read the quotes

The package contains a set of quotes: the options on the DAX of 22 August 2016.

```@example tutorial
using FinancialCalibrator, FinancialMonteCarlo, FinancialFFT, ForwardDiff

id = CalibrationID("Dax", "22Aug2016", "EUR")
raw = retriever(id, IOFileInputStrategy())
(; und, rate, surface, vols) = adapter(raw)
(spot = und.S0, quotes = length(vols), maturities = extrema(surface.T))
```

These four values describe a market:

- `und`: the spot and the dividends
- `rate`: the zero rates
- `surface`: the options, with their maturities in years, their strikes, and whether each is a call or a put
- `vols`: one implied volatility for each option

## Fit two models

A calibration starts from a model with a first guess of its parameters. It also needs a method to price the options. `CosMethod(1e-6)` is a Fourier method with an error of about `1e-6` in the price.

```@example tutorial
method = CosMethod(1e-6)
first_nig = NormalInverseGaussianProcess(0.2, -0.03, 0.16)
first_heston = HestonProcess(0.3, 0.2, 0.0, 1.0, -0.5, 0.04)
nig = calibrate(first_nig, und, rate, method, surface, vols)
heston = calibrate(first_heston, und, rate, method, surface, vols)
nig.model
```

The result has the fitted `model` and its `diagnostics`. The volatilities of the fitted model show how close it is to the quotes. This is the root mean square error in basis points, hundredths of a percent of volatility:

```@example tutorial
function error_bp(result)
    errors = result.diagnostics.volatilities .- vols
    return 1e4 * sqrt(sum(abs2, errors) / length(errors))
end
(nig = error_bp(nig), heston = error_bp(heston))
```

![Three smiles, at three months, one year and four years: the quotes as dots, and the two fitted models as lines](assets/figures/tutorial-smiles-light.svg)![Three smiles, at three months, one year and four years: the quotes as dots, and the two fitted models as lines](assets/figures/tutorial-smiles-dark.svg)

Heston has more parameters and follows the quotes better. The tutorial goes on with NIG, because its simulation is accurate with few time steps. [Compute sensitivities](exotics.md#Check-the-simulation-first) shows how to check that.

## Price an option that nobody quotes

An Asian option pays on the average of the spot, so its price is not among the quotes. Pass the fitted model to `pricer`, with a Monte Carlo configuration of 20,000 paths and 50 time steps:

```@example tutorial
asian = AsianFixedStrikeOption(1.0, 10_500.0)   # maturity, strike
mc = MonteCarloConfiguration(20_000, 50)
pricer(nig.model, und, rate, mc, asian)
```

## Find which quotes move the price

Write the price as a function of the quotes: calibrate, then price. Start each calibration from the fitted model, since the solution is close. Then differentiate that function:

```@example tutorial
function price(v)
    model = calibrate(nig.model, und, rate, method, surface, v).model
    return pricer(model, und, rate, mc, asian)
end
sensitivities = ForwardDiff.gradient(price, vols)
length(sensitivities)
```

There is one number for each quote. It is the change of the price for a change of one, that is of 100 points of volatility, so divide by 100 for one point:

![A map of the sensitivities, a cell for each quote: most are positive, those at high strikes and short maturities are negative](assets/figures/tutorial-sensitivities-light.svg)![A map of the sensitivities, a cell for each quote: most are positive, those at high strikes and short maturities are negative](assets/figures/tutorial-sensitivities-dark.svg)

If all the quotes rise by one point together, the price changes by the sum:

```@example tutorial
sum(sensitivities) / 100
```

## Calibrate again when the market moves

Tomorrow the quotes are different. Call `calibrate` again and start from today's solution:

```@example tutorial
tomorrow = vols .+ 0.002   # every quote 20 basis points higher
calibrate(nig.model, und, rate, method, surface, tomorrow).model
```

## What to read next

- [Prepare your quotes](quotes.md) replaces the DAX with your market
- [Compute sensitivities](exotics.md) hedges a position, and says when a sensitivity from a simulation is wrong
- [Choose a differentiation package](backends.md) makes the gradient faster when there are many quotes
- [The mathematics](mathematics.md) explains how a calibration has derivatives
