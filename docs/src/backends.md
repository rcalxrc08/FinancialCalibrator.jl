```@raw html
<div class="fc-page-head">
<p class="fc-kicker"><span>Guide</span> Three independent choices</p>
```

# Methods, backends and arrays

```@raw html
<p class="fc-page-lede">A calibration combines three choices that the package keeps independent: how a smile is priced, how derivatives are taken, and where the arrays live. Each is an argument, and changing one does not
change the others.</p>
</div>
```

| Choice | Start from | Change it for |
|:--|:--|:--|
| [Pricing method](#Pricing-methods) | `CosMethod(1e-6)` | Variance Gamma: `CosMethod(1e-4)`. A lognormal mixture: `AnalyticMethod()`. A model without a characteristic function: `MonteCarloConfiguration` |
| [Derivatives inside the calibration](#Inside-the-calibration) | the defaults, all ForwardDiff | nothing: no other backend is faster on every model |
| [Derivatives of the calibrated parameters](#Of-the-calibrated-parameters) | any reverse backend; Zygote compiles in the shortest time | few inputs, or no compilation: ForwardDiff |
| [Derivatives of an exotic in the market](#From-the-market-to-an-exotic) | Enzyme in reverse mode, or Mooncake | few inputs, or no compilation: ForwardDiff |
| [Arrays](#Arrays) | `Float64` on the CPU | a thousand quotes or more where four digits are enough: `Float32`. A fast GPU and very large smiles: `CuArray`s |

## Pricing methods

The third argument of [`calibrate`](@ref) is any pricing method of FinancialMonteCarlo's `pricer` interface, so the kind of calibration is the choice of that argument. A method comes with its package, to load next to this one:

| Method | Package | Models |
|:--|:--|:--|
| `CosMethod`, `LewisMethod`, `CarrMadanLewisMethod`, `CarrMadanMethod` | [FinancialFFT.jl](https://github.com/rcalxrc08/FinancialFFT.jl) | every model with a characteristic exponent: Black–Scholes, Merton, Kou, Variance Gamma, NIG, Heston |
| [`AnalyticMethod`](https://rcalxrc08.github.io/FinancialClosedForms.jl/api/#FinancialClosedForms.AnalyticMethod) | [FinancialClosedForms.jl](https://github.com/rcalxrc08/FinancialClosedForms.jl) | those with a [closed form](https://rcalxrc08.github.io/FinancialClosedForms.jl/models/): `BlackScholesProcess`, `LogNormalMixture`, `ShiftedProcess` of either |
| `MonteCarloConfiguration` | [FinancialMonteCarlo.jl](https://github.com/rcalxrc08/FinancialMonteCarlo.jl) | every model that it simulates, with the same seed at every evaluation |
| `Vibrato`, `VibratoSaltando`, `PureLRM` | [VibratoMonteCarlo.jl](https://github.com/rcalxrc08/VibratoMonteCarlo.jl) | Monte Carlo with smooth estimators of the derivatives |

```julia
using FinancialCalibrator, FinancialMonteCarlo, FinancialFFT, FinancialClosedForms
calibrate(model, und, CosMethod(1e-6), mkt)                    # Fourier, sized by a tolerance
calibrate(model, und, LewisMethod(400.0, 40001), mkt)          # Fourier, a fixed quadrature
calibrate(mixture, und, AnalyticMethod(), mkt)                 # closed form
calibrate(model, und, MonteCarloConfiguration(10^5, 1), mkt)   # simulation
```

The same Heston calibration of the DAX surface with three Fourier methods (measured by `benchmark/home_page.jl`):

```@example backends
Main.DocumentationFigures.engine_table()  # hide
```

### Choosing the size

A larger method costs more, and stops being more accurate once its error is below the rounding of the implied volatilities. It must be accurate along the whole calibration, not only at its starting point. On the DAX
surface, at the starting point of each model and at the optimum its calibration reaches:

```@example backends
Main.DocumentationFigures.settings_table()  # hide
```

- **Start from `CosMethod(1e-6)`.** The number is a tolerance on the prices, in their units (the spot here is 10514), and the size of each maturity follows from it. The volatility error is below 1e-7 at both points for
  every model, and one loss costs less than with any fixed size as accurate. The sizes are chosen once, widened where the optimizer goes beyond them, and checked at the optimum.
- **`CosMethod(1e-4)` for Variance Gamma.** Its characteristic function decays only as a power of the frequency at short maturities, which then need many terms: at 1e-4 a loss costs about a quarter of one at 1e-6, and the
  volatility error is still below 1e-7.
- **Do not loosen it to go faster.** The noise of the loss costs more evaluations than the smaller size saves: on the DAX surface of 2002 a Heston calibration takes 55 ms at 1e-6 and 116 to 154 ms at 1e-4 to 1e-2.
- **The derivatives converge later than the parameters**, since they come from second derivatives of the prices. A warning says when they cannot be those of a minimum (a Hessian with a negative eigenvalue). Without a warning
  they can still be inaccurate: compare with a tighter tolerance.

!!! details "Fixed sizes, and what they cost at the optimum"
    On NIG, `CosMethod(256)` finds the parameters to 0.5%, but the derivatives of [`calibrated_parameters`](@ref) are 5% to 37% away from the converged ones (two quotes); `CosMethod(1e-4)` gives 0.03% and 0.2%,
    `CosMethod(1e-6)` 2e-6 and 6e-6.

    A fixed `CosMethod(N)` must be large enough at the optimum too, which the starting point does not show. The DAX optimum of Kou has almost no up jumps (``p \to 0``) and ``\lambda_+ \to 1``, and the truncation range of
    `CosMethod`, a [Chernoff bound](https://rcalxrc08.github.io/FinancialFFT.jl/truncation_range/), grows like ``1 / \lambda_+`` however rare the jumps are. `CosMethod(512)` is 21 bp off there, and a calibration with it stops at
    other parameters (``\lambda_+ = 1.5``).

    `LewisMethod` has no range to truncate, but its frequencies must reach far where the characteristic function decays slowly: for Variance Gamma and NIG `LewisMethod(100, ·)` stops at 1e-4 to 1e-2 in volatility whatever its
    number of nodes. `LewisMethod(800, 16001)` (Variance Gamma) and `LewisMethod(400, 8001)` (NIG) reach 4e-6 and 1e-10. `LewisMethod(ε)` chooses both from a tolerance.

    Carr–Madan evaluates the FFT at the strikes themselves (a non-uniform FFT, from FinancialFFT 0.11.13 on): it has no interpolation error, and its cost grows slowly with the number of strikes. On a smile of ordinary size
    `CosMethod` needs fewer terms.

## Automatic differentiation

### Of the calibrated parameters

[`calibrated_parameters`](@ref) is a function of the market (the quotes, the spot, the dividends, the rates) that every backend differentiates. Its rules come from the
[implicit function theorem](calibration.md#Sensitivity-of-the-calibrated-parameters-to-the-quotes), so no backend sees the optimizer:

```julia
using ForwardDiff, Zygote
calibration = init(CalibrationProblem(model, und, method, mkt))
solve!(calibration)
f(x) = calibrated_parameters(calibration, x)
x₀ = market_inputs(und, mkt)              # the quotes, the spot, the dividends and the rates
Zygote.jacobian(f, x₀)[1]                 # ∂p*/∂x, a row per parameter
Zygote.gradient(x -> w' * f(x), x₀)[1]    # wᵀ ∂p*/∂x
ForwardDiff.jacobian(f, x₀)               # the same Jacobian, a column per input
```

The time of a calibration followed by the derivatives, in every market input of the DAX surface (108 quotes, the spot, 9 dividends and 9 rates):

| Backend | Gradient: mixture | VG | Heston | Jacobian: mixture | VG | Heston |
|:--|--:|--:|--:|--:|--:|--:|
| Zygote | 4.8 ms | 0.15 s | 0.21 s | 5.0 ms | 0.16 s | 0.22 s |
| Enzyme, reverse | 4.8 ms | 0.20 s | 0.24 s | 5.9 ms | 0.18 s | 0.25 s |
| Mooncake | 5.2 ms | 0.15 s | 0.21 s | 5.8 ms | 0.15 s | 0.22 s |
| ForwardDiff | 6.0 ms | 0.16 s | 0.22 s | 5.2 ms | 0.15 s | 0.22 s |
| Enzyme, forward | 5.0 ms | 0.21 s | 0.26 s | 5.4 ms | 0.20 s | 0.25 s |

The calibration is most of it with every backend, ForwardDiff included, because the second derivatives of the loss are computed once for each solution. The parameters are few and the inputs are many, which is what reverse mode is for, and the quotes enter the optimality conditions linearly: the derivatives in the quotes
are one product with the Jacobian that the solver has already. The first call compiles: about half a minute with Zygote, up to a minute with Mooncake, 1.5 to 4 minutes with Enzyme, 10 ms with ForwardDiff.

For Mooncake and Enzyme, through [DifferentiationInterface.jl](https://github.com/JuliaDiff/DifferentiationInterface.jl):

```julia
using Mooncake, ADTypes
import DifferentiationInterface as DI
DI.gradient(x -> w' * f(x), AutoMooncake(; config = nothing), x₀)
```

ForwardDiff cannot seed a `CuArray`: on the device it gives one derivative at a time, and a reverse backend all of them.

### From the market to an exotic

The price of an exotic is a function of the market too: the quotes give the parameters, and the parameters give the price by simulation. This is the chain cut into its stages, on Heston with `CosMethod(1e-6)` (99 quotes in the
loss) and an Asian option by Monte Carlo. Each row is one gradient, except the two that are a calibration; "value" is the same computation without derivatives:

| Stage | Inputs | Value | ForwardDiff | Enzyme, reverse | Mooncake | Enzyme, forward | Zygote |
|:--|--:|--:|--:|--:|--:|--:|--:|
| Characteristic exponent, one maturity | 6 | 9 μs | 17 μs | 24 μs | 24 μs | 25 μs | 20 μs |
| Prices, one maturity | 6 | 20 μs | 43 μs | 57 μs | 69 μs | 52 μs | 120 μs |
| Prices, every maturity | 5 | 0.14 ms | 0.32 ms | 0.49 ms | 0.57 ms | 0.39 ms | 1.1 ms |
| Implied volatilities | 99 | 31 μs | 340 μs | 39 μs | 41 μs | 685 μs | 64 μs |
| The loss (prices and volatilities) | 5 | 0.17 ms | 0.36 ms | 0.53 ms | 0.56 ms | 0.44 ms | 1.2 ms |
| Calibration, with the backend as `autodiff` | 5 | | 16 ms | 21 ms | 22 ms | 18 ms | 36 ms |
| Calibration, as `polish_backend` too | 5 | | 16 ms | 125 ms | 402 ms | 18 ms | 585 ms |
| Calibrated parameters, after the calibration | 127 | | 1.1 ms | 0.28 ms | 0.28 ms | 0.97 ms | 0.29 ms |
| The exotic, in the parameters, the spot and the curves | 24 | 12 ms | 176 ms | 30 ms | 36 ms | 375 ms | no |
| **The market to the exotic**, after the calibration | 127 | 12 ms | 786 ms | **30 ms** | **35 ms** | 1.9 s | no |
| The same with [`sensitivities`](@ref) | 24 | 12 ms | 137 ms | 32 ms | 87 ms | 310 ms | no |

- **Count the inputs of the stage.** The model has 5 parameters, so forward mode wins inside the calibration; the market has 127 inputs, so reverse mode wins outside, by 20 to 60 times. The two do not exclude each other: keep the
  defaults inside and choose the backend outside.
- **The simulation is most of the chain**, not the calibration or its derivative. A gradient in reverse mode costs about 2.5 to 3 prices of the exotic, whatever the number of quotes.
- **Zygote does not differentiate the simulation**, which writes into its arrays. It does the other stages.

[Sensitivities of exotics](exotics.md) has the code.

### Inside the calibration

Four derivatives are taken inside, each by an [ADTypes.jl](https://github.com/SciML/ADTypes.jl) backend, and all default to `AutoForwardDiff()`. **Keep the defaults**: the inputs there are the 3 to 6 parameters of the model.

| Keyword | Of what |
|:--|:--|
| `autodiff` | the gradient of the loss, for an optimizer that uses it (`LBFGS()`, the default, `BFGS()`, …) |
| `polish_backend` | the Jacobian ``J`` of the volatility errors, for Levenberg–Marquardt |
| `conditions_backend` | the gradient ``g = \partial_p L`` whose zero defines the calibrated parameters |
| `implicit_backends = (x = …, y = …)` | the derivatives of ``g`` in the market (`x`) and in the parameters (`y`) |

What `autodiff` changes, on a whole calibration with `LBFGS()`:

| `autodiff` | Mixture | VG | Heston |
|:--|--:|--:|--:|
| ForwardDiff | 4.3 ms | 0.12 s | 0.19 s |
| Enzyme, forward | 4.2 ms | 0.12 s | 0.20 s |
| Enzyme, reverse | 4.2 ms | 0.12 s | 0.21 s |
| Mooncake | 5.9 ms | 0.20 s | 0.24 s |
| Zygote | 6.4 ms | 0.28 s | 0.21 s |
| none, with `NelderMead()` | 5.1 ms | 0.18 s | 0.34 s |

Leave `polish_backend` to ForwardDiff: a reverse backend builds the Jacobian one quote at a time, tens to hundreds of times slower. The one keyword that can pay is `implicit_backends.x`, on the device or with thousands of
quotes, where a reverse backend needs one pass per parameter and forward mode one per quote:

```julia
backends = (x = AutoMooncake(; config = nothing), y = AutoForwardDiff())
calibrated_parameters(calibration, x; implicit_backends = backends)
```

!!! details "Why forward mode, and the cost of one gradient"
    ForwardDiff carries all the partial derivatives in one pass: each operation of the pricer works on 4 to 6 numbers instead of one, in registers, and nothing is stored. On DAX that costs 1.3 to 3.5 values of the loss.
    Reverse mode records the pass and runs it backwards: 2 to 3 values with Enzyme, 3 to 6 with Mooncake, 3 to 11 with Zygote, whatever the number of parameters. The two cross at some tens of parameters.

    One derivative in the parameters, on the host in `Float64`:

    | Backend | `loss` gradient: mixture | VG | Heston | `vol_errors` Jacobian: mixture | VG | Heston |
    |:--|--:|--:|--:|--:|--:|--:|
    | ForwardDiff | 59 μs | 2.3 ms | 5.3 ms | 60 μs | 2.3 ms | 4.2 ms |
    | Enzyme, forward | 79 μs | 2.9 ms | 4.2 ms | 83 μs | 2.9 ms | 4.4 ms |
    | Enzyme, reverse | 77 μs | 2.8 ms | 4.9 ms | 1.3 ms | 0.31 s | 0.13 s |
    | Zygote | 0.12 ms | 10 ms | 5.9 ms | 5.4 ms | 0.82 s | 0.20 s |
    | Mooncake | 0.11 ms | 5.8 ms | 5.1 ms | 11 ms | 0.64 s | 0.57 s |

    ForwardDiff's times on Heston depend on the process, from 4 to 9.5 ms for the same code, for a reason not found yet ([#85](https://github.com/rcalxrc08/FinancialCalibrator.jl/issues/85)).

!!! details "Where a point cannot be priced"
    `FinancialCalibrator.loss` returns ``\infty`` where the parameters cannot be priced, by catching the exception, and every backend gives a zero gradient there. Zygote and Mooncake cannot differentiate a `catch`: the package gives
    them a rule for `loss` that runs the `try` around the reverse pass.

!!! details "Enzyme inside: what works"
    As `autodiff` and `polish_backend` Enzyme works on every model, in both modes, without runtime activity. When calling `Enzyme.autodiff` directly, pass the model, the market data and the cache of `loss_cache` as `Const`
    arguments: captured in a closure annotated `Const`, they make Enzyme ask for runtime activity.

    In `conditions_backend` and `implicit_backends` it differentiates through ForwardDiff's dual numbers, or the reverse. That works on Black–Scholes. On the lognormal mixture Enzyme in forward mode as `implicit_backends.y` asks for runtime activity. On Variance Gamma with `LewisMethod` and on Heston
    with `CosMethod` it does not compile, because of the derivative of `ldexp` ([EnzymeAD/Enzyme.jl#4193](https://github.com/EnzymeAD/Enzyme.jl/issues/4193)). Enzyme over Enzyme stops at an assertion
    ([EnzymeAD/Enzyme.jl#4005](https://github.com/EnzymeAD/Enzyme.jl/issues/4005)).

!!! details "How these times were measured"
    `benchmark/backends/` times every combination, each in a fresh process, on 99 quotes of the DAX surface with synthetic volatilities of a known model, so the optimum is well conditioned: the shifted lognormal mixture with
    `AnalyticMethod`, Variance Gamma with `LewisMethod(100.0, 4001)` and Heston with `CosMethod(1024)`. The times are those of the fastest process, once compiled, on a laptop (i7-8550U, Julia 1.13.4), on 2026-12-30, version 0.8.0.
    The versions are in `benchmark/backends/results/`.

## Arrays

### Floating point types

[`MarketData`](@ref) and [`CalibratedData`](@ref) are parametric in the floating point type: `adapter(raw, Float32)` reads a surface in `Float32`, and everything is computed in it. Heston with `CosMethod(1024)`, on 99 quotes and on a
large surface (4 maturities of 500 strikes, 1929 quotes in the loss):

| | CPU, `Float64` | CPU, `Float32` | GPU, `Float64` | GPU, `Float32` |
|:--|--:|--:|--:|--:|
| Gradient of the loss, 99 quotes | 4.5 ms | 3.0 ms | 3.6 ms | 3.5 ms |
| `calibrate`, `NelderMead()`, 99 quotes | 0.38 s | 0.27 s | 0.77 s | 0.86 s |
| Gradient of ``w^\top p^*``, 99 quotes | 0.23 s | 0.18 s | 0.39 s | 0.51 s |
| Gradient of the loss, 1929 quotes | 12 ms | 2.6 ms | 12 ms | 6.0 ms |
| `calibrate`, `NelderMead()`, 1929 quotes | 0.57 s | 0.24 s | 0.72 s | 0.41 s |
| Gradient of ``w^\top p^*``, 1929 quotes | 0.89 s | 0.31 s | 4.2 s | 2.8 s |
| Jacobian ``\partial p^*/\partial x``, 1929 quotes | 1.4 s | 0.54 s | 22 s | 17 s |

`Float32` is 2 to 5 times faster on the large surface, and loses digits: the calibrated parameters agree with those that generated the quotes to 1e-5 to 2e-4 (1e-13 in `Float64`), and their derivatives with `Float64` to 4e-5 (mixture) to
4e-3 (Variance Gamma). On market quotes the optimum itself is fragile in `Float32`: from some starts Kou and Variance Gamma end at another point. Calibrate in `Float64` when the optimum matters more than the time.

### GPU

The strikes and the volatilities of [`MarketData`](@ref) can live on the GPU. With CUDA.jl loaded every smile is priced on the device (the method is moved to `CudaMode`), the implied volatilities are a broadcast there, and so are the
derivatives. The small linear systems, of Levenberg–Marquardt and of the implicit function theorem, are solved on the CPU.

```julia
using CUDA, Adapt
gmkt = adapt(CuArray, mkt)                                              # strikes and volatilities on the device
calibration = init(CalibrationProblem(model, und, CosMethod(1024), gmkt))
solve!(calibration)
x₀ = market_inputs(und, gmkt)                                           # a CuVector, as the quotes
Zygote.gradient(x -> sum(calibrated_parameters(calibration, x)), x₀)[1] # a CuVector
```

On a laptop GPU (NVIDIA MX150) with the DAX surface of 108 quotes, once compiled, in `Float64` with the default first stage (version 0.7.3 or earlier):

| | CPU | GPU | Agreement |
|:--|--:|--:|:--|
| `calibrate`, Black–Scholes, `CosMethod(1024)` | 11 ms | 43 ms | 1e-14 |
| `calibrate`, Variance Gamma, `LewisMethod(100.0, 4001)` | 0.13 s | 0.14 s | 2e-13 |
| one loss, Black–Scholes, `CosMethod(1024)` | 0.45 ms | 3.2 ms | |
| one loss, Variance Gamma, `LewisMethod(100.0, 4001)` | 0.95 ms | 2.5 ms | |
| Zygote gradient, Black–Scholes | | | 4e-14 |
| Zygote gradient, Variance Gamma | | | 8e-8 |

How the cost of one loss grows with the strikes of a smile (Black–Scholes, `CosMethod(4096)`):

![Loss time against the number of strikes on CPU and GPU](assets/figures/bench-scaling-light.svg)![Loss time against the number of strikes on CPU and GPU](assets/figures/bench-scaling-dark.svg)

A smile of 12 strikes is far too small to occupy a GPU, and these numbers time the launch of its kernels: 2.5 to 4 ms per loss whatever the model and the method. One thread of this laptop stays ahead of its GPU up to 5000 strikes, and a
faster GPU changes that. Consumer GPUs compute in `Float64` at a fraction of their `Float32` rate (1/32 here), so a large smile gains from `Float32`: one loss on 2000 strikes takes 2.7 ms in place of 9.5 ms (1.0 ms on the CPU, in `Float64`).

With many quotes on the device pass a reverse backend for the market, `implicit_backends = (x = AutoZygote(), y = AutoForwardDiff())`: on the 1929 quotes the gradient of ``w^\top p^*`` then takes 0.43 s, as on the CPU, in place of 3 s.

### Reactant (XLA)

The closed-form loss (`AnalyticMethod`: Black–Scholes and the lognormal mixtures, shifted or not) compiles with [Reactant.jl](https://github.com/EnzymeAD/Reactant.jl), and so does its Enzyme gradient. The parameters are traced; the market
data and the cache are constants of the compiled program.

```julia
using Reactant, Enzyme, FinancialClosedForms
cache = FinancialCalibrator.loss_cache(model, und, AnalyticMethod(), mkt)
L(q) = FinancialCalibrator.loss(q, model, AnalyticMethod(), mkt, cache)
p = Reactant.to_rarray(get_parameters(model))
@jit L(p)
@jit Enzyme.gradient(Reverse, L, p)
```

It is correct, not fast: the values agree with plain Julia to 1e-15 and the gradient with ForwardDiff to 5e-15, but the implied volatility, traced with its branches, costs about ten times plain Julia on the CPU.

!!! details "Times with Reactant"
    On the DAX surface (108 quotes, Linux, Reactant 0.2.309, once compiled):

    | | Compile (loss, gradient) | Loss | Gradient | Plain loss | Plain ForwardDiff |
    |:--|--:|--:|--:|--:|--:|
    | Black–Scholes, CPU | 200 s, 32 s | 548 μs | 678 μs | 48 μs | 64 μs |
    | Shifted mixture, CPU | 32 s, 35 s | 634 μs | 951 μs | 62 μs | 99 μs |
    | Black–Scholes, GPU (MX150) | 283 s, 53 s | 24.5 ms | 24.5 ms | 51 μs | 132 μs |
    | Shifted mixture, GPU (MX150) | 75 s, 58 s | 24.1 ms | 24.9 ms | 64 μs | 110 μs |

    The calibration itself, the Fourier methods and the Monte Carlo methods are not traced. On Windows the XLA CPU compiler of Reactant 0.2.309 cannot link the implied volatility; the fix is merged upstream
    ([EnzymeAD/Reactant.jl#3848](https://github.com/EnzymeAD/Reactant.jl/issues/3848)) and not measured here.
