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
<a class="fc-card fc-card-link" href="#Pricing-methods"><span class="fc-card-k is-blue">01 · Pricing method</span><h3>How a smile is priced</h3><p>Fourier for Lévy models and Heston, a closed form where one exists, Monte Carlo for everything else.</p><p class="fc-pick"><b>Default pick</b> <code>CosMethod</code> for Black–Scholes, Merton and Heston; <code>LewisMethod</code> with a wide range for Kou, Variance Gamma and NIG.</p></a>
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
| [`AnalyticMethod`](@ref) | [FinancialClosedForms.jl](https://github.com/rcalxrc08/FinancialClosedForms.jl) | closed forms: `BlackScholesProcess`, `LogNormalMixture`, `ShiftedProcess` of either, see [Closed forms](closed_form.md) |
| `MonteCarloConfiguration` | [FinancialMonteCarlo.jl](https://github.com/rcalxrc08/FinancialMonteCarlo.jl) | every model that it simulates, with the same seed at every evaluation |
| `Vibrato`, `VibratoSaltando`, `PureLRM` | [VibratoMonteCarlo.jl](https://github.com/rcalxrc08/VibratoMonteCarlo.jl) | Monte Carlo with smooth estimators of the derivatives |

```julia
calibrate(model, und, CosMethod(2^10), mkt)                                   # Fourier
calibrate(model, und, LewisMethod(400.0, 40001), mkt)                         # Fourier, another quadrature
calibrate(slnm, und, AnalyticMethod(), mkt)                                 # closed form
calibrate(model, und, MonteCarloConfiguration(10^5, 1), mkt)                  # simulation
```

The same Heston calibration of the DAX surface with three Fourier methods (measured by `docs/benchmarks.jl`):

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

- **`CosMethod` for Black–Scholes, Merton and Heston**: `CosMethod(256)` is exact to the rounding for the first two, at
  a fraction of a millisecond per loss; Heston needs `CosMethod(512)` at its optimum (a volatility of variance above 1).
- **`LewisMethod` for Kou.** The DAX optimum of Kou has almost no up jumps (`p → 0`) and `λ₊ → 1`. The truncation
  range of `CosMethod` comes from a Chernoff bound, `L / λ₊` for the upper tail however rare the jumps are, and grows
  to `[-4, 32]`: `CosMethod(512)` is 43 bp off there, and its derivatives (range held constant, FinancialFFT.jl#64) are
  not those of its prices. LBFGS then takes its 1000 iterations and 50000 evaluations of the loss, 128 s, against 1 s
  with `CosMethod(1024)` or 1.5 s with `LewisMethod(100, 4001)`. Lewis has no truncation range to grow:
  `LewisMethod(200, 4001)` is accurate to 1e-10 at both points.
- **Variance Gamma and NIG need a wide Lewis range.** Their characteristic functions decay slowly at short maturities
  (as a power of the frequency for Variance Gamma), so `LewisMethod(100, ·)` stops at 1e-4 to 1e-2 in volatility
  whatever its number of nodes: on DAX it moved the Variance Gamma optimum by 1.5 bp of RMS error.
  `LewisMethod(800, 16001)` (VG) and `LewisMethod(400, 8001)` (NIG), with the spacing `2A/N` of 0.1, reach 4e-6 and
  1e-10. `CosMethod` converges for them too, but up to FinancialFFT 0.10.5 its derivatives are not those of its prices
  there, its truncation range a constant for differentiation: a derivative error of 4e-5 for Variance Gamma with
  `CosMethod(1024)`, which the polish and [`calibrated_parameters`](@ref) would inherit (the gradient of the loss at the
  point of rcalxrc08/FinancialFFT.jl#64, 20% off central differences). With the range differentiated
  (rcalxrc08/FinancialFFT.jl#115) that gradient matches them to 9e-7 (#66).
- **From a tolerance, no tuning.** `CosMethod(ε)` and `LewisMethod(ε)` (FinancialFFT 0.9, 0.10) choose the size of
  each maturity from a tolerance `ε` on the prices, in their units: on DAX (spot 10514) `ε = 1e-6` gives at most 4e-8 in
  volatility at both points for every model, `ε = 1e-4` at most 4e-6 (the volatility error is about `ε` / vega).
  `LewisMethod(ε)` is sized once per maturity, when `calibrate` builds the cache of the loss, widened where the
  optimizer goes beyond its grids and checked at the optimum (#47): its loss is then that of the fixed grids, 3.5 to 7
  times faster than choosing them at every loss (at `ε = 1e-6`: Black–Scholes 1.6 → 0.30 ms, Kou 2.6 → 0.38 ms, NIG
  2.2 → 0.65 ms, Heston 5.8 → 1.7 ms), and a calibration 2 to 3 times faster. `CosMethod(ε)` is sized the same way with a FinancialFFT that has
  `cos_fixed_method` (#55; measured 2026-12-13 on another machine, one thread): at `ε = 1e-6` its loss is 12 to 21
  times faster (Black–Scholes 0.95 → 0.045 ms, Kou 1.76 → 0.11 ms, Heston 2.50 → 0.21 ms; Variance Gamma 6.3 → 4.6 ms,
  its shortest maturity needing 42617 terms) and a calibration 3 to 10 times faster (Black–Scholes 40 → 4 ms, Kou
  1.27 → 0.38 s, Heston 0.86 → 0.34 s). Without it `CosMethod(ε)` chooses its size at every loss, 2 to 7 ms on this
  surface, more than the whole loss of a fixed `CosMethod(256)`: the fixed settings above stay the fast choice there. The exception is Variance Gamma, whose characteristic function decays as a
  power: at its optimum `CosMethod(1e-4)` errs by 9e-8, 40 times less than `LewisMethod(800, 16001)`, at about the same
  cost (15 ms per loss there, 4 ms at the start), with derivatives within 6e-7 of those of the reference;
  `CosMethod(1e-6)` takes 90 ms there and `LewisMethod(1e-6)` more than its `N_max` nodes.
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
mixed freely, forward over reverse or reverse over forward. The table shows the gradient of ``w^\top p^*(v)`` for
Variance Gamma with `LewisMethod(100.0, 4001)` on 15 quotes, relative to the ForwardDiff gradient on the host. Every
case ran in a fresh Julia process (`bench/bench.jl vg15`, 2026-12-01, FinancialCalibrator 0.4.6). The first call is timed after one calibration in that process, so it is the
compilation of the derivatives only; the device is a laptop GPU (NVIDIA MX150):

| Outer | Inner `x` / `y` | Host: first call | Host: next calls | Device: next calls | Error |
|:--|:--|--:|--:|--:|:--|
| ForwardDiff¹ | ForwardDiff / ForwardDiff | 0.95 s | 0.15 s | 0.32 s² | 0 (host), 5e-13 (device) |
| Zygote | ForwardDiff / ForwardDiff | 26 s | 0.14 s | 0.20 s | 1e-14, 2e-12 |
| Mooncake | ForwardDiff / ForwardDiff | 41 s | 0.19 s | 0.80 s | 1e-14, 2e-12 |
| Zygote | Mooncake / ForwardDiff | 92 s | 0.11 s | 79 ms³ | 1e-14, 1e-12 |
| Mooncake | Mooncake / ForwardDiff | 76 s | 0.21 s | not measured³ | 1e-14 |
| Enzyme, reverse⁴ | ForwardDiff / ForwardDiff | 127 s | 0.11 s | 0.22 s | 1e-14, 2e-12 |
| Enzyme, forward⁴ | ForwardDiff / ForwardDiff | 120 s | 0.10 s | ✗⁵ | 1e-15 |

One run per case: on this laptop the times of two runs differ by up to a third. The device column is 2026-12-01 too,
but for ForwardDiff (² measured 2026-11-21), and predates #50, which makes the conditions linear in the quotes on the
device too (below).

![Compilation and run time of the gradient per AD backend](assets/figures/bench-ad-light.svg)![Compilation and run time of the gradient per AD backend](assets/figures/bench-ad-dark.svg)

These timings were taken before 0.7, when `calibrated_parameters` was a function of the quotes alone and calibrated inside:
each includes one calibration. Since 0.7 (#75) the result of the calibration is the argument, and a derivative at its
market runs none.

¹ With one chunk for all the 15 quotes, `ForwardDiff.gradient(f, v, ForwardDiff.GradientConfig(f, v, ForwardDiff.Chunk{length(v)}()))`.
Since 0.7 the result remembers its solution, whatever the chunks (before, each chunk calibrated again without
[`calibrated_parameters_function`](@ref), #48). Keep the default chunk (at most 12) for more than a few tens of quotes:
since ImplicitDifferentiation 0.9.5 the tangents of a chunk go through one batched pushforward, whose cost explodes past
about 30 of them (on the DAX mixture, 99 quotes in one chunk: 88 ms against 7.5 ms with the default chunk, and minutes to
compile; 2026-12-10).
² One direction: ForwardDiff cannot seed a `CuArray`, so on the device it gives one derivative at a time
(`ForwardDiff.derivative` along a bump of one quote).
³ Since #50 (2026-12-10): before, the device conditions kept the gradient at the current quotes, and Mooncake
differentiating that inner ForwardDiff gradient met a broadcast of dual numbers over a `CuArray`, which it does not
support. Now Mooncake for `x` differentiates the term linear in the quotes only. With Mooncake outside it was not
measured again.
⁴ Enzyme works through rules of the extension of FinancialCalibrator for EnzymeCore: they build the implicit function
outside of the differentiated code, then apply ImplicitDifferentiation's Enzyme rules to it as a constant (Enzyme
cannot trace the construction, and failed on the GPU when it did, #21). Those rules need the solver to return an
inferred type, which it does. On the device the first call compiles for 4 to 7 minutes here, 18 on Black–Scholes with
`CosMethod(1024)`.
⁵ Enzyme's forward mode seeds the gradient with one-hot arrays that it fills by scalar indexing, which a `CuArray`
refuses (EnzymeAD/Enzyme.jl#4048); the reverse mode works on the device.

What the numbers say:

- **Once compiled, a gradient costs about one calibration**, whatever the backend: here the solve takes about 0.1 s
  (NelderMead, then the Levenberg–Marquardt polish). The quotes enter the optimality conditions linearly (#49; on
  the device since #50): the derivatives in the quotes are one matrix-vector product with the Jacobian of the errors
  at the solution, which the solver computes once, so no pricing is differentiated with respect to the quotes. On
  these 15 quotes that precomputation costs about what it saves (Zygote outside: 0.14 s against 0.12-0.14 s with
  0.4.5); from about a hundred quotes it is 2 to 30 times faster (below).
- **The first call is compilation**: Zygote and Mooncake compile their rules for the whole pricing method.
- **A reverse backend for `x` is no longer reverse over forward on the host**: the conditions are linear in the quotes,
  so Mooncake differentiates a matrix-vector product, not the pricer (twice as fast as 0.4.5 here, and it compiles in
  half the time), on the device too since #50 (³).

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

Enzyme needs no runtime activity with FinancialMonteCarlo 0.9 or later, whose curves are `isbits`
(FinancialMonteCarlo.jl#79); with 0.8, a model rebuilt from active parameters on the dividend curve that
[`adapter`](@ref) returns needs `AutoEnzyme(; mode = Enzyme.set_runtime_activity(Enzyme.Reverse))`. When calling
`Enzyme.autodiff` directly, pass the model, the market data and the cache of `loss_cache` as `Const` arguments: captured in
a closure annotated `Const`, they make Enzyme ask for runtime activity on any underlying. Every backend works as the
`autodiff` of a gradient optimizer such as `LBFGS()` on the mixture and on Variance Gamma, whose line search on DAX
reaches parameters that cannot be priced, and so does Enzyme on Heston with `CosMethod` since FinancialFFT 0.6.3
(FinancialCalibrator.jl#41, tested).

**Enzyme with `Float32` Fourier pricing of Heston needs Enzyme 0.13.222 or later**, the package's lower bound. Before it,
`sqrt` and `inv` of a `ComplexF32` returned wrong values inside the code Enzyme compiles
([EnzymeAD/Enzyme.jl#4108](https://github.com/EnzymeAD/Enzyme.jl/issues/4108)). The gradients now match ForwardDiff in
`Float32`, in both modes.

Zygote and Mooncake were slower here than they need be, for reasons of the package (FinancialCalibrator.jl#41,
2026-12-08). Zygote differentiated the keyword call of `vol_errors`, and a keyword typed `AbstractMatrix{<:Number}`
made it generate a pullback again at every call; on the closed form it also differentiated a scalar loop
(FinancialCalibrator.jl#54). Mooncake built the rule of the loss at every call. The loss gradient on DAX (99 quotes, a
loaded 4-core container, before → after):

| | Mixture | VG | Heston |
|:--|--:|--:|--:|
| Mooncake | 101 → 57 μs | 37 → 18 ms | 32 → 10 ms |
| Zygote | 1.66 → 0.93 ms | 8.9 → 9.1 ms | 12.4 → 9.9 ms |
| ForwardDiff, for scale | 46 μs | 2.9 ms | 4.7 ms |

FinancialFFT can make Mooncake faster still, by importing its rules for the Clenshaw sums (VG 10 → 5.7 ms in an
isolated process, FinancialFFT.jl#111).

Zygote is correct but slow here: a gradient of `vol_errors` costs 1.6 ms on the mixture (ForwardDiff 0.11 ms) and 16 ms
with Lewis (ForwardDiff 2.7 ms), with FinancialMonteCarlo 0.9 (laptop, i7-8550U). With 0.8 the mixture took 7.7 ms, most
of it Zygote tracing the model setup (rebuilding the model and integrating the dividend curve element by element):
FinancialMonteCarlo 0.9 gives `set_parameters!` and the `integral` of a curve reverse rules (FinancialMonteCarlo.jl#80).
The
inner backends have few parameters to differentiate, which is what ForwardDiff is for; Zygote belongs outside, on
`calibrated_parameters`, where it meets only the rule of the implicit function.

Every backend differentiates the pricing code itself, which is written for it: no branches, validations outside the
derivatives, and for the closed forms a kernel whose Zygote gradient is inferred (see
[Other closed forms](closed_form.md#Other-closed-forms)).

### Which backend

`bench/` times every combination of backends, each in a fresh Julia process, on three models with 99 quotes of the DAX
surface (synthetic volatilities of a known model, so the optimum is well conditioned): the shifted lognormal mixture
with [`AnalyticMethod`](@ref), Variance Gamma with `LewisMethod(100.0, 4001)` and Heston with `CosMethod(1024)`. The
times are run times once compiled (laptop: i7-8550U, NVIDIA MX150; Julia 1.13.4, FinancialCalibrator 0.6.2,
FinancialToolbox 0.8.9, FinancialFFT 0.11.0, FinancialMonteCarlo 0.12.0, FinancialClosedForms 0.1.5, ForwardDiff 1.5.1,
Enzyme 0.13.225, Zygote 0.7.22, Mooncake 0.5.75, CUDA 6.6.0, ImplicitDifferentiation 0.9.5; one run of
`bench/run_all.sh`, 2026-12-19, with 15 cases that were slower than on 2026-12-12 run again in fresh processes,
`bench/results_2026-12-19.txt`); the first call compiles for about half a minute with Zygote, up to a minute with
Mooncake and 2 to 2.5 minutes with Enzyme, against 10 ms with ForwardDiff. ✗ marks a combination that fails;
FinancialCalibrator.jl#41 explains each one.

**Inside: ForwardDiff or Enzyme forward.** The derivatives in the parameters (host, `Float64`):

| Backend | `loss` gradient: mixture | VG | Heston | `vol_errors` Jacobian: mixture | VG | Heston |
|:--|--:|--:|--:|--:|--:|--:|
| ForwardDiff | 72 μs | 3.8 ms | 8.4 ms⁷ | 72 μs | 3.8 ms | 6.1 ms |
| Enzyme, forward | 82 μs | 4.4 ms | 5.7 ms | 84 μs | 4.5 ms | 5.8 ms |
| Enzyme, reverse | 0.10 ms | 6.9 ms | 9.1 ms | 1.6 ms | 0.63 s | 0.40 s |
| Zygote | 1.6 ms | 13 ms | 15 ms | 98 ms | 1.1 s | 1.0 s |
| Mooncake | 0.11 ms | 7.8 ms | 14 ms | 10 ms | 0.90 s | 1.4 s |

A gradient in 3 to 5 parameters is what forward mode is for. ForwardDiff carries all the partial derivatives in one
pass (the chunk is the number of parameters): each operation of the pricer does its work on 4 to 6 numbers instead of
one, in registers, and nothing is stored. On DAX that costs 2 to 2.5 values of the loss. Reverse mode has to record
the pass (a tape, or Mooncake's stacks) and then run it backwards. That costs 2 to 3.5 values with Enzyme, up to 8 with
Zygote and Mooncake, whatever the number of parameters, and it pays back only from some tens of parameters. The
derivative of the implied volatility is a rule in every backend (FinancialToolbox), so no backend differentiates
the volatility solver. Enzyme forward does what ForwardDiff does, on the compiled code (no dual-number structs): it
is about 15% slower than ForwardDiff on the mixture and on Variance Gamma, and a third faster on the Heston loss gradient,
whose ForwardDiff time grew since 2026-12-12 (⁷). Reverse mode wins where the inputs are many: outside, on
[`calibrated_parameters`](@ref), whose inputs are the quotes. Reverse mode also builds the Jacobian of `vol_errors` one
quote at a time, 20 to 240 times slower (1400 with Zygote on the mixture). In
`calibrate` (`LBFGS()`):

| `autodiff` / `polish_backend` | Mixture | VG | Heston |
|:--|--:|--:|--:|
| ForwardDiff / ForwardDiff (the default) | 4.1 ms | 0.20 s | 0.33 s |
| Enzyme forward / ForwardDiff | 4.4 ms | 0.20 s | 0.31 s |
| Enzyme forward / Enzyme forward | 4.6 ms | 0.20 s | 0.29 s |
| ForwardDiff / Enzyme forward | 4.2 ms | 0.20 s | 0.31 s |
| Enzyme reverse / ForwardDiff | 5.2 ms | 0.27 s | 0.38 s |
| Mooncake / ForwardDiff | 5.4 ms | 0.29 s | 0.53 s |
| Zygote / ForwardDiff | 56 ms | 0.46 s | 0.75 s |
| ForwardDiff / Enzyme reverse, Zygote, Mooncake | 22 ms to 1.0 s | 6.6 to 9.9 s | 3.1 to 8.9 s |
| `NelderMead()`, ForwardDiff polish | 6.2 ms | 0.32 s | 0.49 s |

Enzyme forward ties with ForwardDiff in `calibrate` (on 2026-12-10 it saved up to an eighth on the Fourier methods),
and the default stays ForwardDiff: it compiles in milliseconds and works on every model.

**Outside: any reverse backend, or ForwardDiff.** The gradient of ``w^\top p^*(v)`` with the default inner backends,
and the full Jacobian ``\partial p^*/\partial v``:

| Outer backend | Gradient: mixture | VG | Heston | Jacobian: mixture | VG | Heston |
|:--|--:|--:|--:|--:|--:|--:|
| ForwardDiff⁶ | 7.0 ms | 0.36 s | 0.69 s | 6.8 ms | 0.35 s | 0.66 s |
| Zygote | 5.4 ms | 0.21 s | 0.30 s | 6.1 ms | 0.22 s | 0.29 s |
| Enzyme, reverse | 4.8 ms | 0.25 s | 0.32 s | 14 ms | 0.73 s | 0.89 s |
| Enzyme, forward | 33 ms | 1.9 s | 2.4 s | 40 ms | 2.3 s | 2.8 s |
| Mooncake | 11 ms | 0.43 s | 0.59 s | 40 ms | 1.3 s | 2.6 s |
| Zygote, inner `x` Mooncake | 5.8 ms | 0.22 s | 0.29 s | | | |
| Zygote, inner `x` Enzyme reverse | 5.8 ms | ✗ | ✗ | | | |
| Zygote, inner `y` Enzyme forward | 6.0 ms | ✗ | ✗ | | | |
| Enzyme reverse, inner `y` Enzyme forward | 5.2 ms | ✗ | ✗ | | | |

`bench/bench.jl` on the DAX scenarios (99 quotes in the loss). Against 0.4.5 (2026-12-01, case by case in alternating
fresh processes), the quotes entering the conditions linearly (#49) made the gradients 2 to 3 times faster (VG with
ForwardDiff outside 1.06 → 0.42 s, Heston 1.74 → 0.60 s) and the Jacobians 2.5 to 8.5 times faster (Heston with Zygote
outside 6.31 → 0.74 s).
⁶ Through [`calibrated_parameters_function`](@ref), built for each gradient (one calibration), with ForwardDiff's default
chunk; with one chunk for all the quotes it took 88 ms, 2.8 s and 2.8 s (see footnote ¹ above).

The outer backend meets only the rule of the implicit function, so the inner derivatives set the cost: on 99 quotes
Zygote and Enzyme reverse take 0.45 to 0.8 of ForwardDiff's time on the gradient, and Zygote is the fastest on the
full Jacobian too (on Heston 0.29 s, against 1.1 s on 2026-12-10). For Enzyme as an inner backend, see below.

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
`CosMethod(1024)` on 99 DAX quotes and on a large surface (4 maturities × 500 strikes, 1929 quotes in the loss), the
same run of 2026-12-12:

| | Host `Float64` | Host `Float32` | Device `Float64` | Device `Float32` |
|:--|--:|--:|--:|--:|
| `loss` gradient, ForwardDiff, 99 quotes | 9.5 ms⁷ | 5.1 ms | 4.4 ms | 3.9 ms |
| `calibrate`, `NelderMead()`, 99 quotes | 0.52 s | 0.40 s | 0.99 s | 1.1 s |
| `calibrate`, `LBFGS()`, 99 quotes | 0.30 s | 0.51 s | 0.24 s | 0.63 s |
| Gradient of ``w^\top p^*``, Zygote, 99 quotes | 0.29 s | 0.26 s | 0.32 s | 0.39 s |
| `loss` gradient, ForwardDiff, 1929 quotes | 13 ms | 3.6 ms | 15 ms | 6.9 ms |
| `calibrate`, `NelderMead()`, 1929 quotes | 0.61 s | 0.34 s | 1.1 s | 0.60 s |
| Gradient of ``w^\top p^*``, Zygote, 1929 quotes | 0.77 s | 0.33 s | 3.5 s | 2.8 s |
| Jacobian ``\partial p^*/\partial v``, Zygote, 1929 quotes | 1.2 s | 0.55 s | 19 s | 16 s |

Since FinancialFFT 0.10.4, which keeps the `Float32` prices free of subnormal numbers (FinancialFFT#96), `Float32` on
the host is 1.8 to 3.6 times faster than `Float64` on the large surface (on 2026-12-01 it was 2 to 4 times slower), and
faster than the device in either type on this laptop (NVIDIA MX150). On 99 quotes `Float32` is a little faster.

⁷ ForwardDiff's `loss` gradient of Heston with `CosMethod(1024)` took 5.7 ms (DAX) and 6.0 ms (arrays) on 2026-12-12;
it reproduced slower in reruns. FinancialFFT 0.10.6 made it 26% slower and 0.10.8 and 0.10.10 took most of that back
(BenchmarkTools minima: 6.55 ms with 0.10.5, 6.76 ms with 0.11.0); the rest is being located
([FinancialCalibrator.jl#85](https://github.com/rcalxrc08/FinancialCalibrator.jl/issues/85)).
`LBFGS()` with its own HagerZhang line search is the exception: on Heston in `Float32` it takes 154 evaluations of the
loss in 39 iterations, so it is slower than in `Float64` (#52). Its path follows the last bits of the gradient: 77
evaluations with FinancialToolbox 0.8.3 and 98 with 0.8.4, at the same cost each. The default first stage uses the
MoreThuente line search instead (40 evaluations in `Float32`). On the market quotes, `Float32` is fragile with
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
quotes follows: 1.7 s on the host, 0.65 s in `Float32`; on the device 17 s, 16 s in `Float32` (4.1 and 1.9 min before). The
device column in `Float64` measures this card more than the code: the MX150 (Pascal GP108) runs `Float64` at 1/32 of
its `Float32` rate. In `Float32` the device is still slower than the host on 1929 quotes (gradient 2.9 s against
0.44 s, 2026-12-12) with the default inner backends, and the cause is ForwardDiff for the quotes (`implicit_backends.x`): it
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

Measured on a laptop GPU (NVIDIA MX150) with the DAX surface of 108 quotes, once compiled:

| | Host | Device | Agreement |
|:--|--:|--:|:--|
| `calibrate`, Black–Scholes, `CosMethod(1024)` | 0.06 s | 0.41 s | 4e-15 |
| `calibrate`, Variance Gamma, `LewisMethod(100.0, 4001)` | 0.36 s | 0.71 s | 3e-8 |
| one loss, Black–Scholes, `CosMethod(1024)` | 1.1 ms | 8.5 ms | |
| one loss, Variance Gamma, `LewisMethod(100.0, 4001)` | 2.7 ms | 7.2 ms | |
| Zygote gradient, Black–Scholes | | | 4e-14 |
| Zygote gradient, Variance Gamma | | | 8e-8 |

How the cost of one loss grows with the strikes of a smile, on the same laptop (Black–Scholes, `CosMethod(4096)`,
measured by `docs/benchmarks.jl`):

![Loss time against the number of strikes on CPU and GPU](assets/figures/bench-scaling-light.svg)![Loss time against the number of strikes on CPU and GPU](assets/figures/bench-scaling-dark.svg)

A smile of 12 strikes is far too small to occupy a GPU, and these numbers time kernel launches: a loss costs 7 to 9 ms
on the device whatever the model and the method. The device pays off with many strikes per smile, or many quotes. The
point here is that nothing in the calibration, nor in its derivatives, needs to leave the device.

#### Float32

Consumer GPUs compute in `Float64` at a fraction of their `Float32` rate (1/32 on the MX150), and `adapter(raw, Float32)`
gives a surface in `Float32`. On the DAX surface this changes nothing on the device, since the launches dominate: a loss
costs 9.1 ms (Black–Scholes, Cos) and 7.6 ms (Variance Gamma, Lewis), and a calibration takes about as long (Black–Scholes
0.46 s, Variance Gamma 0.75 s, parameters within 2e-4 of the host in `Float32`). On a smile large
enough to occupy the device, `Float32` pays: 2000 strikes with `CosMethod(4096)`:

| | Host | Device |
|:--|--:|--:|
| `Float64` | 17.7 ms | 14.3 ms |
| `Float32` | 17.6 ms | 6.7 ms |

### Reactant (XLA)

The closed-form loss of [`AnalyticMethod`](@ref) (Black–Scholes, the lognormal mixtures, shifted or not) compiles
with [Reactant.jl](https://github.com/EnzymeAD/Reactant.jl), and so does its Enzyme gradient. The parameters are
traced; the market data and the cache are constants of the compiled program. The implied volatilities go through
FinancialToolbox's traced Let's Be Rational, with one traced call/put flag per quote (out of the money).

```julia
using Reactant, Enzyme
cache = FinancialCalibrator.loss_cache(model, und, AnalyticMethod(), mkt)
L(q) = FinancialCalibrator.loss(q, model, AnalyticMethod(), mkt, cache)
p = Reactant.to_rarray(FinancialMonteCarlo.get_parameters(model))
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
Monte Carlo methods are not traced. On Windows the XLA CPU compiler cannot link the implied volatility
([EnzymeAD/Reactant.jl#3848](https://github.com/EnzymeAD/Reactant.jl/issues/3848)).
