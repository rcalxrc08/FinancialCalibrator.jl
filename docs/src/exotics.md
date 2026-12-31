# Compute sensitivities

A price computed with a calibrated model is a function of the market. To differentiate it, write that function: build the arguments of `calibrate` from your inputs, calibrate, price. Any differentiation package then takes its gradient.

The examples use a NIG model fitted to the DAX:

```@example exotics
using FinancialCalibrator, FinancialMonteCarlo, FinancialFFT, ForwardDiff

raw = retriever(CalibrationID("Dax", "22Aug2016", "EUR"), IOFileInputStrategy())
(; und, rate, surface, vols) = adapter(raw)
method = CosMethod(1e-6)
start = NormalInverseGaussianProcess(0.2, -0.03, 0.16)
fitted = calibrate(start, und, rate, method, surface, vols).model
```

## Of a position, to every quote

Payoffs combine with `+`, `-` and `*`. This position is long an American put, short half an Asian call, and long two European calls at a strike that is not quoted:

```@example exotics
put, asian = AmericanOption(1.0, 10_000.0, false), AsianFixedStrikeOption(1.0, 10_500.0)
position = put - 0.5 * asian + 2 * EuropeanOption(1.5, 11_500.0)
mc = MonteCarloConfiguration(20_000, 50)
function value(v)
    model = calibrate(fitted, und, rate, method, surface, v).model
    return pricer(model, und, rate, mc, position)
end
sensitivities = ForwardDiff.gradient(value, vols)
(value = value(vols), parallel_move = sum(sensitivities))
```

`sensitivities` has one number for each quote, in the order of `vols`: the exposures to hedge with the quoted options. `parallel_move` is the sensitivity to a move of all of them together.

![The sensitivity of the position to each quote, by strike and maturity](assets/figures/exotics-position-light.svg)![The sensitivity of the position to each quote, by strike and maturity](assets/figures/exotics-position-dark.svg)

With many quotes, a reverse mode is much faster, and `value` stays as it is: [Choose a differentiation package](backends.md).

## To the spot, the dividends and the rates

Build the `Underlying` or the `ZeroRate` from the inputs, and pass it to both `calibrate` and `pricer`. This is a delta that includes the calibration: the quoted volatilities stay at their strikes, and the model changes with the spot.

```@example exotics
dividends = und.d
function value_at(S0)
    moved = Underlying(S0, dividends)
    model = calibrate(fitted, moved, rate, method, surface, vols).model
    return pricer(model, moved, rate, mc, position)
end
with_fixed_model(S0) = pricer(fitted, Underlying(S0, dividends), rate, mc, position)
delta(f) = ForwardDiff.derivative(f, und.S0)
(calibrated_again = delta(value_at), fixed_model = delta(with_fixed_model))
```

If you keep the model fixed, the delta is another number, as the second value shows.

The nodes of a curve are inputs like any other. This gives one sensitivity for the rate at each maturity:

```@example exotics
function value_with(rates)
    curve = ZeroRate(ImpliedCurve(rates, surface.T))
    model = calibrate(fitted, und, curve, method, surface, vols).model
    return pricer(model, und, curve, mc, position)
end
rates = [FinancialMonteCarlo.integral(rate.r, T) / T for T in surface.T]
ForwardDiff.gradient(value_with, rates)
```

## Of the parameters

Return the parameters in place of a price. The result has a row for each parameter and a column for each quote:

```@example exotics
parameters(model) = collect(get_parameters(model))
fit(v) = parameters(calibrate(fitted, und, rate, method, surface, v).model)
of_parameters = ForwardDiff.jacobian(fit, vols)
size(of_parameters)
```

If you price many contracts with the same model, compute this matrix once. For each contract you then need the derivatives in the parameters only, and a product gives the sensitivities to the quotes. The result here is the largest difference from the gradient above:

```@example exotics
price(p) = pricer(with_parameters(fitted, p), und, rate, mc, position)
in_parameters = ForwardDiff.gradient(price, parameters(fitted))
maximum(abs, of_parameters' * in_parameters .- sensitivities)
```

## Second derivatives

Use ForwardDiff twice, and a Fourier method or a closed form for the price. A simulation gives a wrong second derivative, since it does not see the kink of the payoff.

```@example exotics
function call_at(S0)
    und = Underlying(S0, dividends)
    model = calibrate(fitted, und, rate, method, surface, vols).model
    return pricer(model, und, rate, method, EuropeanOption(1.5, 11_500.0))
end
call_delta(S0) = ForwardDiff.derivative(call_at, S0)
(delta = call_delta(und.S0), gamma = ForwardDiff.derivative(call_delta, und.S0))
```

## Check the simulation first

The derivatives of the calibration are exact. Those of a simulated price are the derivatives of the simulation, with its errors. Before you trust an exotic, price a European option with the same model and the same configuration, and compare with the Fourier method:

```@example exotics
european = EuropeanOption(1.0, 10_500.0)
function in_quotes(pricing)
    refit(v) = calibrate(fitted, und, rate, method, surface, v).model
    f(v) = pricer(refit(v), und, rate, pricing, european)
    return (price = f(vols), parallel_move = sum(ForwardDiff.gradient(f, vols)))
end
(fourier = in_quotes(method), simulation = in_quotes(mc))
```

NIG passes with 50 time steps. Heston does not at the parameters of this market, where the variance often reaches zero:

```@example exotics
start = HestonProcess(0.3, 0.2, 0.0, 1.0, -0.5, 0.04)
heston = calibrate(start, und, rate, method, surface, vols).model
heston_price(pricing) = pricer(heston, und, rate, pricing, european)
more_steps = MonteCarloConfiguration(20_000, 400)
map(heston_price, (fourier = method, simulation = mc, more_steps = more_steps))
```

More time steps bring the price closer, but the derivatives much more slowly. Here the one in the volatility of the variance still has the wrong size with 800 steps ([FinancialMonteCarlo.jl#55](https://github.com/rcalxrc08/FinancialMonteCarlo.jl/issues/55)). Use such a model for the price of an exotic, not for its sensitivities.

These cases need care:

- **Barriers and binary options**: the derivative of a simulation misses the paths that cross the barrier or the strike. [VibratoMonteCarlo.jl](https://github.com/rcalxrc08/VibratoMonteCarlo.jl) has estimators for some of these payoffs.
- **Merton and Kou**: the derivative in the intensity of the jumps misses the change in their number, and is wrong by a factor of 2 to 3 on the DAX ([FinancialMonteCarlo.jl#171](https://github.com/rcalxrc08/FinancialMonteCarlo.jl/issues/171)). The sensitivities to the quotes contain it. The derivatives in the other parameters are right. For an exotic, take the sensitivities from another model.
- **A check by moving a quote**: with NIG and Variance Gamma a small move changes the random numbers, and the difference of two simulations is mostly noise. Compare with a Fourier method instead, as above.
