# Similar packages

These open source libraries also calibrate or differentiate option pricing models. The main difference is whether they differentiate the calibration itself. If they do not, a sensitivity to a quote needs one new calibration for each quote. This page describes the libraries as they were in December 2026.

FinancialCalibrator.jl differentiates a least-squares fit of any of its models, as a function of the library. It does not build curves or model interest rates: for these, look at DAL, finmath-lib and ORE.

## They differentiate a calibration

- [Derivatives Algorithms Library (DAL)](https://github.com/wegamekinglc/Derivatives-Algorithms-Lib), C++ with Python and Excel: calibrations that fit every quote exactly, such as curves and a Gaussian short rate model. Not a smile model fitted by least squares. It has a scripting language for exotic payoffs.
- [finmath-lib](https://github.com/finmath/finmath-lib), Java: exact fits, and least squares in the development version. Used for curves and a surface of caplets. It has Monte Carlo models of interest rates, on the GPU too.
- [QuantLibAAD](https://github.com/auto-differentiation/QuantLib-Risks-Cpp), C++ and Python, formerly QuantLib-Risks: a sample program for the Heston model, in the development version. It is QuantLib compiled with the differentiation tool XAD.

## They do not

- [Open Source Risk Engine (ORE)](https://github.com/OpenSourceRisk/Engine), C++ with Python: moves each quote and calibrates again. It has a scripting language for payoffs, valuation adjustments (XVA), and simulation on GPUs.
- [stochastic-rs](https://github.com/rust-dd/stochastic-rs), Rust with Python: many stochastic processes, calibration of volatility surfaces, simulation on GPUs.
- [Hedgehog.jl](https://github.com/aleCombi/Hedgehog.jl), Julia: Black–Scholes and Heston, European and American options. Its Greeks differentiate the price, not the calibration.

## Compared by time

The Heston calibration of QuantLibAAD and that of this package were timed on the same quotes and the same machine. They minimize different errors, in prices and in volatilities, so the times are not directly comparable. The [issue with the comparison](https://github.com/rcalxrc08/FinancialCalibrator.jl/issues/65) has the numbers, the versions and the scripts.
