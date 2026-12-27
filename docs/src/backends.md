```@raw html
<div class="fc-page-head">
<p class="fc-kicker"><span>Guide 02</span> Three independent choices</p>
```

# Methods, backends and arrays

```@raw html
<p class="fc-page-lede">A calibration combines three choices that the package keeps independent: <strong>how a smile
is priced, how derivatives are taken, and where the arrays live</strong>. Each one is an argument, and changing one
does not change the others.</p>
<div class="fc-meta"><span>FinancialFFT</span><span>closed forms</span><span>Monte Carlo</span><span>ForwardDiff · Zygote · Mooncake · Enzyme</span><span>CUDA</span></div>
</div>
<div class="fc-grid fc-grid-3">
<a class="fc-card fc-card-link" href="#Pricing-methods"><span class="fc-card-k is-blue">01 · Pricing method</span><h3>How a smile is priced</h3><p>Fourier for Lévy models and Heston, a closed form where one exists, Monte Carlo for everything else.</p><p class="fc-pick"><b>Default pick</b> <code>CosMethod(1e-6)</code>; <code>CosMethod(1e-4)</code> for Variance Gamma.</p></a>
<a class="fc-card fc-card-link" href="#Automatic-differentiation"><span class="fc-card-k">02 · AD backend</span><h3>How derivatives are taken</h3><p>Outside the calibration any backend; inside, four keywords, each an ADTypes backend.</p><p class="fc-pick"><b>Default pick</b> ForwardDiff everywhere; a reverse backend outside with many quotes.</p></a>
<a class="fc-card fc-card-link" href="#Arrays"><span class="fc-card-k is-amber">03 · Arrays</span><h3>Where the numbers live</h3><p><code>Float64</code> or <code>Float32</code>, on the host or on a CUDA device, derivatives included.</p><p class="fc-pick"><b>Default pick</b> the CPU; <code>Float32</code> from about a thousand quotes.</p></a>
</div>
```

## Pricing methods

The second argument of [`calibrate`](@ref) is any pricing method of FinancialMonteCarlo's `pricer` interface, so the
kind of calibration is the choice of that argument:

| Method | Package | Models |
|:--|:--|:--|
| `LewisMethod`, `CosMethod`, `CarrMadanLewisMethod`, `CarrMadanMethod` | [FinancialFFT.jl](https://github.com/rcalxrc08/FinancialFFT.jl) | every model with a characteristic exponent: Black–Scholes, Merton, Kou, Variance Gamma, NIG, Heston |
| [`AnalyticMethod`](https://rcalxrc08.github.io/FinancialClosedForms.jl/api/#FinancialClosedForms.AnalyticMethod) | [FinancialClosedForms.jl](https://github.com/rcalxrc08/FinancialClosedForms.jl) | closed forms: `BlackScholesProcess`, `LogNormalMixture`, `ShiftedProcess` of either, see [Closed forms](closed_form.md) |
| `MonteCarloConfiguration` | [FinancialMonteCarlo.jl](https://github.com/rcalxrc08/FinancialMonteCarlo.jl) | every model that it simulates, with the same seed at every evaluation |
| `Vibrato`, `VibratoSaltando`, `PureLRM` | [VibratoMonteCarlo.jl](https://github.com/rcalxrc08/VibratoMonteCarlo.jl) | Monte Carlo with smooth estimators of the derivatives |

```julia
calibrate(model, und, CosMethod(1e-6), mkt)                      # Fourier, sized from a tolerance on the prices
calibrate(model, und, LewisMethod(400.0, 40001), mkt)            # Fourier, another quadrature, a fixed size
calibrate(slnm, und, AnalyticMethod(), mkt)                      # closed form
calibrate(model, und, MonteCarloConfiguration(10^5, 1), mkt)     # simulation
```

The same Heston calibration of the DAX surface with three Fourier methods (measured by `benchmark/home_page.jl`):

```@example backends
Main.DocumentationFigures.engine_table()  # hide
```

### Choosing the size

A larger method costs more and stops being more accurate once its error is below the rounding of the implied
volatilities. What it must be accurate for is the whole calibration, not only its starting point: on the DAX surface,
at the starting point of each model of the quick start and the tests, and at the optimum its calibration reaches:

```@example backends
Main.DocumentationFigures.settings_table()  # hide
```

- **Start from `CosMethod(1e-6)`.** The number is a tolerance on the prices, in their units (the spot here is 10514), and
  the size of each maturity follows from it: nothing to tune. The volatility error is below 1e-7 at both points for every
  model, and one loss costs less than with any fixed size as accurate. `calibrate` chooses the sizes once, when it builds
  the plan of the loss, widens them where the optimizer goes beyond them and checks them at the optimum (#47, #55).
- **`CosMethod(1e-4)` for Variance Gamma.** Its characteristic function decays only as a power of the frequency at short
  maturities, which then need many terms: at 1e-4 a loss costs about a quarter of one at 1e-6, and the volatility error is
  still below 1e-7.
- **The sensitivities need more terms than the parameters.** They come from second derivatives, which converge later. On NIG,
  `CosMethod(256)` finds the parameters to 0.5%, and its [`calibrated_parameters`](@ref) derivatives are 5% to 37% away from the converged ones (two quotes);
  `CosMethod(1e-4)` gives 0.03% and 0.2%, `CosMethod(1e-6)` 2e-6 and 6e-6. A warning says when the derivatives cannot be those of a minimum
  (a Hessian of the loss with a negative eigenvalue): then the method is too coarse. No warning does not say that they are accurate:
  compare with a tighter tolerance.
- **A looser tolerance is not faster otherwise.** On the DAX surface of 2002 of #66, a Heston calibration takes 55 ms at
  1e-6, and 154, 124 and 116 ms at 1e-4, 1e-3 and 1e-2.
- **A fixed `CosMethod(N)` must be large enough at the optimum too**, which the starting point does not show. The DAX optimum
  of Kou has almost no up jumps (`p → 0`) and `λ₊ → 1`, and the truncation range of `CosMethod`, a Chernoff bound, grows like
  `1 / λ₊` however rare the jumps are. `CosMethod(512)` is 21 bp off there, and a calibration with it stops at other
  parameters (`λ₊ = 1.5`). `CosMethod(1024)` gets there in 0.51 s, `CosMethod(1e-6)` in 0.34 s and `LewisMethod(200, 4001)`
  in 1.04 s.
- **`LewisMethod` has no truncation range to grow**, but its frequency range must be wide where the characteristic function
  decays slowly: for Variance Gamma and NIG `LewisMethod(100, ·)` stops at 1e-4 to 1e-2 in volatility whatever its number of
  nodes, and on DAX it moved the Variance Gamma optimum by 1.5 bp of RMS error. `LewisMethod(800, 16001)` (Variance Gamma)
  and `LewisMethod(400, 8001)` (NIG), with the spacing `2A/N` of 0.1, reach 4e-6 and 1e-10. `LewisMethod(ε)` chooses both
  from a tolerance, as `CosMethod(ε)` does, but for Variance Gamma at 1e-6 it needs more than its `N_max` nodes.
- **Carr–Madan stops near 1e-7 to 1e-5** whatever the size of its FFT, at several times the cost of a quadrature: use
  it only for very large smiles, where one FFT prices all the strikes.

## Automatic differentiation

### From outside

[`calibrated_parameters`](@ref) is a function of the market (the quotes, the spot, the dividends, the rates) that every
backend can differentiate, since its rules come from the implicit function theorem and not from tracing the optimizer:

```julia
using ForwardDiff, Zygote
res = calibrate(model, und, method, mkt)
f(x) = calibrated_parameters(res, x)
x₀ = market_inputs(und, mkt)                             # every quote, the spot, a dividend and a rate per maturity
ForwardDiff.jacobian(f, x₀)                              # ∂p*/∂x, forward mode
Zygote.gradient(x -> w' * f(x), x₀)                      # wᵀ ∂p*/∂x, reverse mode (ChainRules)
```

Mooncake has a rule of its own, in the package extension loaded with Mooncake (ImplicitDifferentiation's ChainRules
rule needs a `RuleConfig`, which `Mooncake.@from_rrule` does not pass):

```julia
using Mooncake, ADTypes
import DifferentiationInterface as DI
DI.gradient(x -> w' * f(x), AutoMooncake(; config = nothing), x₀)
```

### Support

Every derivative of the calibration runs through the implicit function theorem, so the outer backend never traces the
optimizer: it only meets the rule of the implicit function, and the inner backends meet the loss. The backends can be
mixed freely, forward over reverse or reverse over forward. The table shows a calibration and the gradient of ``w^\top p^*(x)`` in every
market input (`market_inputs`), for Variance Gamma with `LewisMethod(100.0, 4001)` on 15 quotes, relative to the ForwardDiff gradient on the host.
Every case ran in a fresh Julia process (`benchmark/backends/bench.jl vg15`; the host on 2026-12-24 with FinancialCalibrator 0.7.1, the device on 2026-12-27 with 0.7.3). The first call is timed after one
calibration in that process, so it is the compilation of the derivatives only; the device is a laptop GPU (NVIDIA MX150):

| Outer | Inner `x` / `y` | Host: first call | Host: next calls | Device: next calls | Error (host, device) |
|:--|:--|--:|--:|--:|:--|
| ForwardDiff¹ | ForwardDiff / ForwardDiff | 1.1 s | 65 ms | not measured² | 0 |
| Zygote | ForwardDiff / ForwardDiff | 15 s | 54 ms | 0.12 s | 1e-14, 6e-12 |
| Mooncake | ForwardDiff / ForwardDiff | 45 s | 61 ms | 0.13 s | 2e-14, 6e-12 |
| Zygote | Mooncake / ForwardDiff | 71 s | 57 ms | 97 ms | 1e-14, 6e-12 |
| Mooncake | Mooncake / ForwardDiff | 67 s | 63 ms | 0.11 s | 2e-14, 6e-12 |
| Enzyme, reverse³ | ForwardDiff / ForwardDiff | 169 s | 63 ms | 0.11 s | 1e-14, 6e-12 |
| Enzyme, forward³ | ForwardDiff / ForwardDiff | 231 s | 91 ms | 0.10 s | 3e-13, 6e-12 |

One run per case: on this laptop the times of two runs differ by up to a third.

![Compilation and run time of the gradient per AD backend](assets/figures/bench-ad-light.svg)![Compilation and run time of the gradient per AD backend](assets/figures/bench-ad-dark.svg)

Each timing includes one calibration, as those before 0.7, when `calibrated_parameters` calibrated inside. Since 0.7 (#75) the result of the
calibration is the argument, and a derivative at its market runs none.

¹ With the default chunk of ForwardDiff (at most 12): since ImplicitDifferentiation 0.9.5 the tangents of a chunk go through one batched pushforward,
whose cost explodes past about 30 of them (on the DAX mixture, 99 quotes in one chunk: 88 ms against 7.5 ms with the default chunk, and minutes to
compile; 2026-12-10).
² ForwardDiff cannot seed a `CuArray`: on the device it gives one derivative at a time (`ForwardDiff.derivative` along a bump of one input).
³ Enzyme works through rules of the extension of FinancialCalibrator for EnzymeCore: they build the implicit function
outside of the differentiated code, then apply ImplicitDifferentiation's Enzyme rules to it as a constant (Enzyme
cannot trace the construction, and failed on the GPU when it did, #21). Those rules need the solver to return an
inferred type, which it does. On the device the first call compiles for about 5 minutes here, and the
forward mode needs a recent Enzyme (EnzymeAD/Enzyme.jl#4048, fixed; 0.13.233 works).

What the numbers say:

- **Once compiled, a reverse backend outside costs less than the calibration.** Here the whole takes 54 to 91 ms. On the DAX surface
  ([below](#Which-backend)) the full Jacobian adds 0.1 to 0.5 of a calibration with Zygote, and 0.9 to 1.6 with ForwardDiff. The quotes enter the
  optimality conditions linearly (#49; on the device since #50): the derivatives in the quotes are one matrix-vector product with the Jacobian of the
  errors at the solution, which the solver computes once, so no pricing is differentiated with respect to the quotes. A backend that
  asks for the derivative chunk by chunk, or row by row, calibrates once (before 0.7, at every chunk).
- **The first call is compilation**: Zygote and Mooncake compile their rules for the whole pricing method.
- **A reverse backend for `x` is not reverse over forward**: the conditions are linear in the quotes, so Mooncake differentiates a matrix-vector
  product, not the pricer.

The test suite checks ForwardDiff, Zygote, Mooncake and Enzyme (reverse, and forward on Black–Scholes, outside and as
`conditions_backend`) against the formula
``\partial p^*/\partial v = -H^{-1} \partial_v \nabla_p L``, and Zygote and Mooncake on the GPU.

### Inside

Four derivatives are taken inside, each by an [ADTypes.jl](https://github.com/SciML/ADTypes.jl) backend, through
[DifferentiationInterface.jl](https://github.com/JuliaDiff/DifferentiationInterface.jl):

| Keyword | Of | Default |
|:--|:--|:--|
| `autodiff` | the gradient of the loss, for a gradient based Optim optimizer (`LBFGS()`, `BFGS()`, ...) | `AutoForwardDiff()` |
| `polish_backend` | the Jacobian ``J`` of the volatility errors, in the Levenberg–Marquardt polish | `AutoForwardDiff()` |
| `conditions_backend` | the gradient ``g = \partial_x L``, the optimality conditions | `AutoForwardDiff()` |
| `implicit_backends = (x = ..., y = ...)` | the derivatives of ``g`` with respect to the quotes (`x`) and to the variables (`y`) | `AutoForwardDiff()` for both |

The last row differentiates the gradient of the row before it: a second order derivative, nested. ForwardDiff
everywhere suits a calibration, whose parameters are few: the Jacobian ``J`` has as many columns as parameters, and
the Hessian ``\partial_x g`` is small. The one place where reverse mode can pay is `x` with a reverse outer backend and
many quotes: the reverse rule needs ``(\partial_v g)^\top w``, which forward mode gets one quote at a time.

```julia
using ADTypes, Mooncake
calibrated_parameters(res, x; implicit_backends = (x = AutoMooncake(; config = nothing), y = AutoForwardDiff()))
```

The table above times these combinations. Zygote works for `x` too, since the quotes enter the conditions linearly
(#49, on the device #50): it differentiates a matrix-vector product, not the inner ForwardDiff gradient of the
conditions (mixture on DAX, Zygote outside, 2026-12-11: 7.1 ms, against 6.5 ms with Mooncake and 6.0 ms with
ForwardDiff for `x`).

### What each backend differentiates

The inner backends differentiate two functions: `FinancialCalibrator.loss` (for `autodiff`) and [`vol_errors`](@ref)
(for `polish_backend` and the conditions). `loss` returns ``\infty`` where the parameters cannot be priced, by catching
the exception. Zygote and Mooncake cannot differentiate a `catch`, so FinancialCalibrator gives them a rule for `loss`
(a ChainRules `rrule` for Zygote, a Mooncake rule in the extension) that runs the `try` itself around the reverse pass of
the loss without it, with a zero gradient where the loss is ``\infty``, as ForwardDiff and Enzyme give
(FinancialCalibrator.jl#40). Gradients on the DAX surface, against ForwardDiff
(shifted lognormal mixture with `AnalyticMethod`, Variance Gamma with `LewisMethod(100.0, 2001)`):

| Backend | `vol_errors` | `loss` |
|:--|:--|:--|
| ForwardDiff | ✓ | ✓ |
| Zygote | ✓ | ✓ (a rule, FinancialCalibrator.jl#40) |
| Mooncake | ✓ | ✓ (a rule, FinancialCalibrator.jl#40) |
| Enzyme, reverse | ✓ | ✓ |

Enzyme needs no runtime activity: the curves of FinancialMonteCarlo are `isbits` (FinancialMonteCarlo.jl#79). When calling
`Enzyme.autodiff` directly, pass the model, the market data and the cache of `loss_cache` as `Const` arguments: captured in
a closure annotated `Const`, they make Enzyme ask for runtime activity on any underlying. Every backend works as the
`autodiff` of a gradient optimizer such as `LBFGS()` on the mixture and on Variance Gamma, whose line search on DAX
reaches parameters that cannot be priced, and so does Enzyme on Heston with `CosMethod` (FinancialCalibrator.jl#41,
tested).

**Enzyme with `Float32` Fourier pricing of Heston needs Enzyme 0.13.222 or later**, the package's lower bound. Before it,
`sqrt` and `inv` of a `ComplexF32` returned wrong values inside the code Enzyme compiles
([EnzymeAD/Enzyme.jl#4108](https://github.com/EnzymeAD/Enzyme.jl/issues/4108)). The gradients now match ForwardDiff in
`Float32`, in both modes.

Zygote is correct but the slowest of the four here (the tables [below](#Which-backend)). The inner backends have few
parameters to differentiate, which is what ForwardDiff is for; Zygote belongs outside, on `calibrated_parameters`, where
it meets only the rule of the implicit function.

Every backend differentiates the pricing code itself, which is written for it: no branches, validations outside the
derivatives, and for the closed forms a kernel whose Zygote gradient is inferred (see
[Adding a model](https://rcalxrc08.github.io/FinancialClosedForms.jl/adding_a_model/) of FinancialClosedForms).

### Which backend

`benchmark/backends/` times every combination of backends, each in a fresh Julia process, on three models with 99 quotes of the DAX
surface (synthetic volatilities of a known model, so the optimum is well conditioned): the shifted lognormal mixture
with `AnalyticMethod`, Variance Gamma with `LewisMethod(100.0, 4001)` and Heston with `CosMethod(1024)`. The
times are run times once compiled, on a laptop (i7-8550U, NVIDIA MX150; Julia 1.13.4), the fastest process of each case. Heston, the arrays and the device were
measured on 2026-12-27 (FinancialCalibrator 0.7.3, FinancialToolbox 0.8.12, FinancialFFT 0.11.10, FinancialMonteCarlo 0.13.0,
FinancialClosedForms 0.1.7, ForwardDiff 1.5.1, Enzyme 0.13.233, Zygote 0.7.25, Mooncake 0.5.81, CUDA 6.6.0,
ImplicitDifferentiation 0.9.5; `benchmark/backends/results/2026-12-27.txt`); the mixture and Variance Gamma on the host on 2026-12-24
(FinancialCalibrator 0.7.1, FinancialFFT 0.11.5; `results/2026-12-24.txt`), and the cases of theirs that ran again on 2026-12-27 agree within
12% (one with Zygote is 19% faster). The first call compiles for about half a minute with Zygote, up to a minute with
Mooncake and 1.5 to 4 minutes with Enzyme, against 10 ms with ForwardDiff. ✗ marks a combination that fails;
FinancialCalibrator.jl#41 explains each one.

**Inside: ForwardDiff or Enzyme forward.** The derivatives in the parameters (host, `Float64`):

| Backend | `loss` gradient: mixture | VG | Heston | `vol_errors` Jacobian: mixture | VG | Heston |
|:--|--:|--:|--:|--:|--:|--:|
| ForwardDiff | 77 μs | 2.6 ms | 7.3 ms⁴ | 77 μs | 2.5 ms | 7.0 ms |
| Enzyme, forward | 88 μs | 3.2 ms | 4.4 ms | 85 μs | 3.1 ms | 4.6 ms |
| Enzyme, reverse | 0.11 ms | 3.1 ms | 7.9 ms | 1.7 ms | 0.30 s | 0.38 s |
| Zygote | 1.6 ms | 10 ms | 7.8 ms | 0.10 s | 1.0 s | 0.44 s |
| Mooncake | 0.11 ms | 7.7 ms | 9.6 ms | 9.9 ms | 0.70 s | 1.1 s |

A gradient in 3 to 5 parameters is what forward mode is for. ForwardDiff carries all the partial derivatives in one
pass (the chunk is the number of parameters): each operation of the pricer does its work on 4 to 6 numbers instead of
one, in registers, and nothing is stored. On DAX that costs 1.5 to 4.5 values of the loss. Reverse mode has to record
the pass (a tape, or Mooncake's stacks) and then run it backwards. That costs 2 to 5 values with Enzyme, 2 to 8 with Mooncake, 4 to 10 with
Zygote (30 on the mixture), whatever the number of parameters, and it pays back only from some tens of parameters. The
derivative of the implied volatility is a rule in every backend (FinancialToolbox), so no backend differentiates
the volatility solver. Enzyme forward does what ForwardDiff does, on the compiled code (no dual-number structs): it
is 15 to 25% slower than ForwardDiff on the mixture and on Variance Gamma, and a third to 40% faster on Heston (⁴). Reverse mode wins where the inputs are many: outside, on
[`calibrated_parameters`](@ref), whose inputs are those of the market. Reverse mode also builds the Jacobian of `vol_errors` one
quote at a time, 20 to 400 times slower (1300 with Zygote on the mixture). In
`calibrate` (`LBFGS()`):

| `autodiff` / `polish_backend` | Mixture | VG | Heston |
|:--|--:|--:|--:|
| ForwardDiff / ForwardDiff (the default) | 4.3 ms | 0.12 s | 0.25 s |
| Enzyme forward / ForwardDiff | 4.5 ms | 0.14 s | 0.23 s |
| Enzyme forward / Enzyme forward | 5.0 ms | 0.18 s | 0.23 s |
| ForwardDiff / Enzyme forward | 5.1 ms | 0.13 s | 0.25 s |
| Enzyme reverse / ForwardDiff | 5.7 ms | 0.13 s | 0.31 s |
| Mooncake / ForwardDiff | 6.4 ms | 0.21 s | 0.39 s |
| Zygote / ForwardDiff | 58 ms | 0.35 s | 0.32 s |
| ForwardDiff / Enzyme reverse, Zygote, Mooncake | 20 ms to 1.1 s | 3.5 to 9.3 s | 2.5 to 6.5 s |
| `NelderMead()`, ForwardDiff polish | 6.7 ms | 0.18 s | 0.42 s |

Enzyme forward saves a tenth on Heston and costs more on the other two,
and the default stays ForwardDiff: it compiles in milliseconds and works on every model.

**Outside: any reverse backend, or ForwardDiff.** A calibration and the gradient of ``w^\top p^*(x)`` with the default inner backends,
or the full Jacobian ``\partial p^*/\partial x``, in every market input (108 quotes, the spot, 9 dividends and 9 rates):

| Outer backend | Gradient: mixture | VG | Heston | Jacobian: mixture | VG | Heston |
|:--|--:|--:|--:|--:|--:|--:|
| ForwardDiff | 9.2 ms | 0.33 s | 0.64 s | 8.1 ms | 0.32 s | 0.61 s |
| Zygote | 5.9 ms | 0.17 s | 0.25 s | 6.5 ms | 0.16 s | 0.27 s |
| Enzyme, reverse | 5.7 ms | 0.19 s | 0.28 s | 6.6 ms | 0.23 s | 0.30 s |
| Enzyme, forward | 8.1 ms | 0.33 s | 0.64 s | 7.8 ms | 0.41 s | 0.62 s |
| Mooncake | 6.3 ms | 0.20 s | 0.30 s | 7.4 ms | 0.21 s | 0.51 s |
| Zygote, inner `x` Mooncake | 6.0 ms | 0.17 s | 0.25 s | | | |
| Mooncake, inner `x` Mooncake | 6.5 ms | 0.19 s | 0.30 s | | | |
| Zygote, inner `x` Enzyme reverse | 5.5 ms | ✗ | ✗ | | | |
| Zygote, inner `y` Enzyme forward | 6.0 ms | ✗ | ✗ | | | |
| Enzyme reverse, inner `y` Enzyme forward | 6.0 ms | ✗ | ✗ | | | |

`benchmark/backends/bench.jl` on the DAX scenarios (99 quotes in the loss). Until 0.6 these cases differentiated in the quotes only, and Enzyme forward
and Mooncake calibrated again at every chunk and every row: their Heston Jacobians went from 2.8 and 2.6 s to 0.68 and 0.57 s.

The outer backend meets only the rule of the implicit function, so the inner derivatives set the cost: Zygote and Enzyme reverse take 0.4 to 0.65
of ForwardDiff's time on the gradient, calibration included, and Zygote is the fastest on the full Jacobian too. For Enzyme as an inner backend, see below.

Enzyme works as an inner backend of [`calibrated_parameters`](@ref) next to ForwardDiff, without runtime activity
since FinancialToolbox 0.8.7, on the closed forms and on Black–Scholes with `CosMethod` (tested): as `x` or `y` over
the default `conditions_backend`, and as `conditions_backend` under the default `x` and `y`. One of the two
differentiates through the other, so Enzyme meets ForwardDiff's dual numbers next to the constant arrays of the cache
(the strikes), and it has to tell statically which memory is active. Two places hid that from it, and asked for
runtime activity: FinancialToolbox's vectorized broadcasts of dual numbers built the tuple of their arguments through
small calls that returned the constant arrays
([rcalxrc08/FinancialToolbox.jl#108](https://github.com/rcalxrc08/FinancialToolbox.jl/issues/108)), and the conditions
kept either the stored gradient (constant) or a computed one in the same variable (#61).

On Variance Gamma with `LewisMethod` and on Heston with `CosMethod`, Enzyme over ForwardDiff fails to compile
(`IllegalTypeAnalysisException`, 2026-12-12): Base's complex arithmetic on dual numbers (`sqrt`, and the rescaling of
complex divisions) calls `ldexp`, whose derivative ForwardDiff takes as `exp2` of an integer known only at run time,
and Enzyme's type analysis rejects `exp2` of such an integer
([EnzymeAD/Enzyme.jl#4193](https://github.com/EnzymeAD/Enzyme.jl/issues/4193), a one-line reproducer there). Keep
ForwardDiff inside on the Fourier methods. Enzyme over Enzyme (an Enzyme `conditions_backend` with an Enzyme `x` or
`y`) stops at an assertion of Enzyme 0.13.219 and later,
[EnzymeAD/Enzyme.jl#4005](https://github.com/EnzymeAD/Enzyme.jl/issues/4005) (#41 group 2).

**Arrays: `Float64` on the host for a hundred quotes, `Float32` on the host from about a thousand.** Heston with
`CosMethod(1024)` on 99 DAX quotes and on a large surface (4 maturities × 500 strikes, 1929 quotes in the loss),
2026-12-27:

| | Host `Float64` | Host `Float32` | Device `Float64` | Device `Float32` |
|:--|--:|--:|--:|--:|
| `loss` gradient, ForwardDiff, 99 quotes | 5.0 ms⁴ | 3.5 ms | 4.2 ms | 4.2 ms |
| `calibrate`, `NelderMead()`, 99 quotes | 0.37 s | 0.31 s | 0.87 s | 0.89 s |
| `calibrate`, `LBFGS()`, 99 quotes | 0.24 s | 0.43 s⁵ | 0.21 s | 0.40 s⁵ |
| Gradient of ``w^\top p^*``, Zygote, 99 quotes | 0.27 s | 0.21 s | 0.39 s | 0.45 s |
| `loss` gradient, ForwardDiff, 1929 quotes | 12 ms | 3.0 ms | 13 ms | 6.1 ms |
| `calibrate`, `NelderMead()`, 1929 quotes | 0.57 s | 0.23 s | 0.78 s | 0.42 s |
| Gradient of ``w^\top p^*``, Zygote, 1929 quotes | 0.93 s | 0.39 s | 4.0 s | 3.0 s |
| Jacobian ``\partial p^*/\partial x``, Zygote, 1929 quotes | 1.4 s | 0.63 s | 22 s | 17 s |

Since FinancialFFT 0.10.4, which keeps the `Float32` prices free of subnormal numbers (FinancialFFT#96), `Float32` on
the host is 2.2 to 4 times faster than `Float64` on the large surface, and
faster than the device in either type on this laptop (NVIDIA MX150). On 99 quotes `Float32` is a little faster.

⁴ ForwardDiff's `loss` gradient of Heston with `CosMethod(1024)` depends on the process: 5.7 ms (DAX) and 6.0 ms (arrays) on 2026-12-12, 8.1 to 9.5 ms in the runs of
2026-12-19 and 2026-12-24, 7.3 and 5.0 ms on 2026-12-27. The Jacobian of `vol_errors`, the same pass, varies as much; the cause is not located
([FinancialCalibrator.jl#85](https://github.com/rcalxrc08/FinancialCalibrator.jl/issues/85)).
⁵ One draw of a wide distribution, see below.

`LBFGS()` with its own HagerZhang line search is the exception: in `Float32` its path follows the last bits of the gradient (#52), so its
time from one start says little. On this Heston calibration, from the start of the table and from 40 starts within about 1e-5 of it (relative):

| Evaluations of the loss | Start of the table | Minimum | Median | Maximum |
|:--|--:|--:|--:|--:|
| `LBFGS()`, `Float32` | 107 | 36 | 86 | 133 |
| The same, package versions of 2026-12-24 | 68 | 36 | 86 | 133 |
| Default first stage (MoreThuente), `Float32` | 36 | 23 | 34 | 100 |
| `LBFGS()`, `Float64`, versions of 2026-12-24 | 31 | 31 | 31 | 32 |

The default first stage uses the MoreThuente line search for this reason. On the market quotes, `Float32` is fragile with
any first stage: from 5 starts, Nelder–Mead misses Kou's optimum 5 times and Variance Gamma's once, LBFGS Kou once and
Variance Gamma 3 times (#52); calibrate in `Float64` when the optimum matters more than the time.

The gradient of the calibrated parameters on 1929 quotes went from 57 s to 1.9 s on the host with the conditions linear
in the quotes (#49; 1.3 s on 2026-12-10, and 161 s → 0.42 s in `Float32` with FinancialFFT 0.10.4). The device has
them since #50: J₀ᵀ stays a device matrix, and its product with the quotes is one reduction per parameter, a number on
the host like the gradient part; before, the device differentiated the gradient through the pricer once per quote.
Against master before #50 (2026-12-10, case by case in alternating fresh processes, Zygote outside), the gradient on 99
quotes went from 0.99 s to 0.36 s (`Float32` 0.90 → 0.40 s, Mooncake outside 1.9 → 0.84 s, Variance Gamma with Lewis
0.63 → 0.34 s), on 1929 quotes from 40 s to 4.8 s (`Float32` 19 → 2.9 s), the Jacobian on 99 quotes from 4.6 s to
0.98 s, and the first call compiles in 30 to 50% less time (Heston on 99 quotes: 138 → 88 s). The full Jacobian on 1929
quotes follows: 1.4 s on the host, 0.63 s in `Float32`; on the device 22 s, 17 s in `Float32` (4.1 and 1.9 min before). The
device column in `Float64` measures this card more than the code: the MX150 (Pascal GP108) runs `Float64` at 1/32 of
its `Float32` rate. In `Float32` the device is still slower than the host on 1929 quotes (gradient 3.0 s against
0.39 s) with the default inner backends, and the cause is ForwardDiff for the quotes (`implicit_backends.x`): it
builds the derivative of the conditions in the quotes by about 160 pushforwards of 12 quotes each, each a few kernels
and a synchronization per parameter. A reverse backend needs one pullback per parameter: with `x = AutoZygote()` or
`x = AutoMooncake()` the gradient takes 0.43 s on the device, as on the host (0.44 s; 0.37 s with Zygote for `x`
there). Of those 0.43 s, the calibration with J₀ and g₀ is 0.35 s, the Hessian of the loss (ForwardDiff for `y`) 55 ms,
the derivative in the quotes by Zygote 6 ms (2026-12-10). On 99 quotes Mooncake for `x` is faster too (Heston on the
device, `Float64`: 0.30 s against 0.36 s). So on the device, or with many quotes, pass a reverse backend for `x`.

Mooncake differentiates the Fourier methods on the device too (Variance Gamma and Heston, the `loss` gradient matches
ForwardDiff to 4e-15; the concatenation of the maturities differentiated by Mooncake itself since 0.5.74, chalk-lab/Mooncake.jl#1484), and the closed forms (Black–Scholes and the mixtures, 1e-14): their device broadcasts
refuse a callable with state, so a rule of the CUDA and Mooncake extension differentiates the same prices with the
numbers of the kernel passed as broadcast arguments (#41 group 3c). The Mooncake Jacobian of `vol_errors` on the device
works since Mooncake 0.5.74, which accepts a `CuArray` output (#41 group 3d, chalk-lab/Mooncake.jl#1485).

`Float32` loses digits: the calibrated parameters agree with the model that generated the quotes to 1e-5 to 2e-4
(1e-13 in `Float64`), at a final loss of about 1e-10 (3e-6 in volatility), and the derivatives of the calibrated
parameters agree with `Float64` to 4e-5 (shifted lognormal mixture) to 4e-3 (Variance Gamma, 15 quotes): enough for a
calibration, not for derivatives that need more digits. On 1929 quotes the gradient of
``w^\top p^*`` is dominated by the derivative of the conditions in the quotes (`implicit_backends.x`, forward mode:
one direction per quote); a reverse backend for `x` needs one pullback per parameter instead, see #41.

## Arrays

### Floating point types

[`MarketData`](@ref) and [`CalibratedData`](@ref) are parametric in the floating point type. `adapter(raw, Float32)`
reads a surface in `Float32`, and the losses are computed in it.

### GPU

The strikes and the volatilities of [`MarketData`](@ref) can live on the GPU. With CUDA.jl loaded, every smile is then
priced on the device (the extension moves the method to `CudaMode`), the implied volatilities are a broadcast on the
device, and so are the derivatives: the dual numbers of ForwardDiff and the cotangents of Zygote are `CuArray`s too.
The small linear systems (the Levenberg–Marquardt step, the implicit function theorem) come back to the CPU.

```julia
using CUDA, Adapt
gmkt = adapt(CuArray, mkt)                                            # strikes and volatilities on the device (flat)
res = calibrate(model, und, CosMethod(1024), gmkt)
x₀ = market_inputs(und, gmkt)                                         # a CuVector, as the quotes
Zygote.gradient(x -> sum(calibrated_parameters(res, x)), x₀)[1]       # a CuVector
```

On Julia 1.10 one combination stops with an error (`Broadcast operation resulting in Any is not GPU compatible`): the Mooncake gradient
of `loss`, or Jacobian of [`vol_errors`](@ref), on the device with a Fourier method, seen on Normal Inverse Gaussian with `LewisMethod`
([#100](https://github.com/rcalxrc08/FinancialCalibrator.jl/issues/100)). Use Julia 1.11 or later, or ForwardDiff. Prices, calibrations, the
Mooncake gradient of the closed forms and the sensitivities of [`calibrated_parameters`](@ref) work on Julia 1.10 too.

Measured on a laptop GPU (NVIDIA MX150) with the DAX surface of 108 quotes, once compiled, in `Float64` with the default first stage (2026-12-27):

| | Host | Device | Agreement |
|:--|--:|--:|:--|
| `calibrate`, Black–Scholes, `CosMethod(1024)` | 11 ms | 43 ms | 1e-14 |
| `calibrate`, Variance Gamma, `LewisMethod(100.0, 4001)` | 0.13 s | 0.14 s | 2e-13 |
| one loss, Black–Scholes, `CosMethod(1024)` | 0.45 ms | 3.2 ms | |
| one loss, Variance Gamma, `LewisMethod(100.0, 4001)` | 0.95 ms | 2.5 ms | |
| Zygote gradient, Black–Scholes | | | 4e-14 |
| Zygote gradient, Variance Gamma | | | 8e-8 |

How the cost of one loss grows with the strikes of a smile, on the same laptop (Black–Scholes, `CosMethod(4096)`,
measured by `benchmark/home_page.jl`):

![Loss time against the number of strikes on CPU and GPU](assets/figures/bench-scaling-light.svg)![Loss time against the number of strikes on CPU and GPU](assets/figures/bench-scaling-dark.svg)

A smile of 12 strikes is far too small to occupy a GPU, and these numbers time kernel launches: a loss costs 2.5 to 4 ms
on the device whatever the model and the method. On large smiles the CPU stays ahead too: FinancialFFT sums several strikes
per loop there, and one thread of this laptop is faster than its GPU up to 5000 strikes. A faster GPU changes that. The
point here is that nothing in the calibration, nor in its derivatives, needs to leave the device.

#### Float32

Consumer GPUs compute in `Float64` at a fraction of their `Float32` rate (1/32 on the MX150), and `adapter(raw, Float32)`
gives a surface in `Float32`. On the DAX surface this changes nothing on the device, since the launches dominate: a loss
costs 3.8 ms (Black–Scholes, Cos) and 2.6 ms (Variance Gamma, Lewis). A calibration takes longer than in `Float64`, 0.32 s and
0.46 s, because the first stage evaluates the loss more often at the rounding floor (67 and 41 times, against 4 and 33); the parameters agree with those of the host in
`Float32` to 2e-6 and 2e-3. On a smile large
enough to occupy the device, `Float32` pays: one Black–Scholes loss on 2000 strikes with `CosMethod(4096)`, 2026-12-23:

| | Host | Device |
|:--|--:|--:|
| `Float64` | 1.3 ms | 15.6 ms |
| `Float32` | 0.6 ms | 3.2 ms |

### Reactant (XLA)

The closed-form loss of `AnalyticMethod` (Black–Scholes, the lognormal mixtures, shifted or not) compiles
with [Reactant.jl](https://github.com/EnzymeAD/Reactant.jl), and so does its Enzyme gradient. The parameters are
traced; the market data and the cache are constants of the compiled program. The implied volatilities go through
FinancialToolbox's traced Let's Be Rational, with one traced call/put flag per quote (out of the money).

```julia
using Reactant, Enzyme
cache = FinancialCalibrator.loss_cache(model, und, AnalyticMethod(), mkt)
L(q) = FinancialCalibrator.loss(q, model, AnalyticMethod(), mkt, cache)
p = Reactant.to_rarray(get_parameters(model))
@jit L(p)
@jit Enzyme.gradient(Reverse, L, p)
```

The values agree with plain Julia to 1e-15 (the errors per quote), the gradient with ForwardDiff to 5e-15
(`test/reactant`, Linux CPU and CUDA). It is correct, not fast: on the DAX surface (108 quotes, Linux, Reactant
0.2.309, once compiled)

| | Compile (loss, gradient) | Loss | Gradient | Host loss | Host ForwardDiff |
|:--|--:|--:|--:|--:|--:|
| Black–Scholes, CPU | 200 s, 32 s | 548 μs | 678 μs | 48 μs | 64 μs |
| Shifted mixture, CPU | 32 s, 35 s | 634 μs | 951 μs | 62 μs | 99 μs |
| Black–Scholes, CUDA (MX150) | 283 s, 53 s | 24.5 ms | 24.5 ms | 51 μs | 132 μs |
| Shifted mixture, CUDA (MX150) | 75 s, 58 s | 24.1 ms | 24.9 ms | 64 μs | 110 μs |

The cost is the traced implied volatility: about 0.4 ms per compiled call on the CPU whatever the size, and the
branches of the solver are XLA conditionals, which the MX150 runs at about 0.3 ms per quote (FinancialToolbox's
`gpu.md`, decision D-010 there, measures the alternatives). The calibration itself, the Fourier methods and the
Monte Carlo methods are not traced. On Windows the XLA CPU compiler of Reactant 0.2.309 cannot link the implied
volatility; the fix is merged upstream
([EnzymeAD/Reactant.jl#3848](https://github.com/EnzymeAD/Reactant.jl/issues/3848)) and not measured here.
