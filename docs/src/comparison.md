```@raw html
<div class="fc-page-head">
<p class="fc-kicker"><span>Reference</span> Other libraries</p>
```

# Similar packages

```@raw html
<p class="fc-page-lede">Open source libraries that calibrate or differentiate option pricing models, what each does with the derivatives of a calibration, and one timing side by side.</p>
</div>
```

- [Open Source Risk Engine (ORE)](https://github.com/OpenSourceRisk/Engine): C++ with Python bindings, built on
  QuantLib; exotics through a payoff scripting language and American Monte Carlo, sensitivities by bump and revalue
  or adjoint AD, XVA, and an OpenCL/CUDA compute environment for the simulations.
- [Derivatives Algorithms Library (DAL)](https://github.com/wegamekinglc/Derivatives-Algorithms-Lib): C++17 with
  Python and Excel bindings; adjoint AD built in, a scripting language for exotic payoffs, curve and short-rate
  calibration with adjoint Jacobians.
- [finmath-lib](https://github.com/finmath/finmath-lib): Java; Monte Carlo models (LIBOR market model, Bermudans by
  American Monte Carlo) with stochastic adjoint AD, conditional expectations included, and CUDA and OpenCL
  extensions for the simulations.
- [QuantLibAAD](https://github.com/auto-differentiation/QuantLib-Risks-Cpp) (formerly QuantLib-Risks): QuantLib
  compiled with the XAD adjoint AD tool, for the sensitivities of QuantLib's pricing engines in C++ and Python.
- [stochastic-rs](https://github.com/rust-dd/stochastic-rs): Rust with Python bindings; stochastic processes, pricers
  with Greeks, volatility surface calibrators, simulations on CUDA and Metal.
- [Hedgehog.jl](https://github.com/aleCombi/Hedgehog.jl): Julia, on SciML; Black–Scholes and Heston, European and
  American options, Greeks with ForwardDiff, implied volatility calibration.

FinancialCalibrator.jl differentiates through the calibration itself (implicit function theorem): the sensitivity of
any contract priced with the calibrated model to every quote is one gradient, with ForwardDiff, Mooncake or
Enzyme, and with Zygote where the contract is not priced by simulation. The smiles are priced on the CPU or on CUDA arrays.

## Which of them differentiate the calibration

Checked in each repository in December 2026 (FinancialCalibrator.jl#65):

| Package | Differentiates the calibration? | How |
|:--|:--|:--|
| ORE | No | Bumps each market input and recalibrates; its AAD engine starts from the model parameters. |
| DAL | Yes, exact fits | Implicit root linearization for square systems: curves, cross-currency, Gaussian short rate. No least-squares smile model. |
| finmath-lib | Yes, on `main` (unreleased 7.0.0) | Exact fits with AAD; least squares from second-order forward AD of the whole objective. Used on curves and a caplet surface. |
| QuantLibAAD | Yes, as a sample (unreleased 1.44) | `AdjointHestonModel`: user code, with the Hessian from central differences of AD gradients. |
| stochastic-rs | No | Jacobians in the parameters for Levenberg–Marquardt only. |
| Hedgehog.jl | No | Greeks differentiate pricing only. |

## Heston on DAX against QuantLibAAD

On the DAX surface of QuantLib's Heston tests (5 July 2002, 104 quotes), one thread of the same 4-vCPU cloud machine.
QuantLibAAD ran its `AdjointHestonModel` sample; FinancialCalibrator ran `CosMethod` with Zygote:

| | QuantLibAAD | `CosMethod(1024)` | `CosMethod(256)` |
|:--|--:|--:|--:|
| Calibration | 0.12 s | 0.17 s | 0.06 s |
| Sensitivities through the calibration | 0.49 s | ≈ 0.05 s | ≈ 0.015 s |
| Both | 0.61 s | 0.25 s | 0.08 s |
| Bump and recalibrate every input | 30.6 s | 23.1 s | |

This is not a like-for-like comparison:
- QuantLib fits price errors with Levenberg–Marquardt; we fit implied volatilities with LBFGS. The optima differ.
- QuantLibAAD also differentiates the spot and the zero rates, which costs it little in reverse mode.
- Its COS engine uses 75 terms per option, fewer than these two runs. Since FinancialFFT 0.11.2 the same 75 terms are enough
  here: at our optimum `CosMethod(75; tail = 1e-5)` errs by at most 3.3e-3 index points, QuantLib's engine by 8.3e-3. On a laptop
  it calibrates this surface in 27 ms, against 279 ms with `CosMethod(1024)`. `CosMethod(1e-6)`, accurate to 2e-7, takes 55 ms
  (FinancialCalibrator.jl#66).
- Its implicit derivatives use a Hessian from finite differences, so they are approximate; ours are exact.

The versions and the scripts to reproduce both sides are in FinancialCalibrator.jl#65.
