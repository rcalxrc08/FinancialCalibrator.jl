# Chebyshev proxy prototype (FinancialCalibrator.jl#71, future FinancialChebyshev.jl)

Feasibility measurement, not the package. Script: `bench/chebyshev_prototype.jl` (branch `claude/chebyshev-prototype`), run on 2026-12-17, CPU only, 1 thread.
Setting: T = 1, S0 = 100, r = 0.02, d = 0.01, call prices, box σ ∈ [0.1, 0.5] (VG: [0.1, 0.4]) × k = log(K/F) ∈ [-0.5, 0.3].
2-D tensor interpolant with FastChebInterp (`chebpoints`/`chebinterp`, `tol = 0` so no coefficient is dropped), degree (n, n).
One inner call per σ node prices all n+1 log-moneyness nodes as one `EuropeanOptionSmile` on the same paths, so **calls = n+1**, nodes = (n+1)².
Monte Carlo: FinancialMonteCarlo 0.11.2, `MonteCarloConfiguration(100_000, 1; seed = 0)` (plain MC, 1 step: exact for GBM and for VG increments; `reseed = true` resets the generator at every call = common random numbers). The "no seed" case uses `reseed = false`, so the stream continues and every node gets new numbers.

Test set: 50 random σ × 50 random k inside the box (2500 points, fixed RNG). Errors are maxima over that set. Vol errors: `blsimpv` of the proxy price against the reference vol (closed form: the true σ; MC: `blsimpv` of the same-seed MC price). "vega ≥ 1" restricts to points whose Black-Scholes vega is ≥ 1 (1 bp of vol ≥ 1e-4 in price): it removes the deep in-the-money, low-σ corner where the vol is ill-conditioned. Trailing = max |c| over the last two degrees of each dimension. Times: BenchmarkTools minimum; the smile is 12 strikes at σ = 0.25. The fit time of the first degree in each table includes compilation.

## 1. Black-Scholes closed form (`blsprice`): the interpolation alone

Inner 12-strike smile: 0.52 µs.

| n | calls | nodes | fit time | max abs price err | max vol err (bp), all / vega ≥ 1 | trailing coef (σ / k) | 1 eval | 12-strike smile (proxy vs inner) |
|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| 4 | 5 | 25 | (compile) | 8.6e-1 | 1687 / 1687 (14 points with no implied vol) | 1.0e-1 / 6.6e-1 | 19 ns | 0.23 µs vs 0.52 µs |
| 8 | 9 | 81 | 0.3 ms | 5.2e-2 | 1405 / 102 | 1.3e-3 / 3.1e-2 | 43 ns | 0.51 µs |
| 12 | 13 | 169 | 0.9 ms | 1.4e-3 | 1071 / 3.2 | 3.0e-5 / 9.9e-4 | 73 ns | 0.89 µs |
| 16 | 17 | 289 | 0.7 ms | 2.4e-5 | 54 / **0.14** | 5.7e-7 / 2.3e-5 | 136 ns | 1.63 µs |
| 24 | 25 | 625 | 1.2 ms | 1.8e-8 | **0.03** / 0.00 | 9.5e-10 / 2.1e-8 | 307 ns | 3.69 µs |
| 32 | 33 | 1089 | 0.8 ms | 2.1e-12 | 0.00 / 0.00 | 1.1e-12 / 5.8e-12 | 609 ns | 7.32 µs |
| 48 | 49 | 2401 | 1.7 ms | 5.7e-14 | 0.00 / 0.00 | 6.3e-16 / 3.2e-15 | 1.67 µs | 20.2 µs |
| 64 | 65 | 4225 | 1.2 ms | 3.9e-14 | 0.00 / 0.00 | 5.6e-16 / 1.8e-15 | 3.43 µs | 39.8 µs |

Exponential convergence as the paper predicts; the trailing coefficient tracks the max price error within a factor ~1-3 (a usable error estimate). At equal degree the k coefficients are 20-40 times the σ ones: k needs about 4 more degrees (1.3-1.5×) for the same coefficient size.

## 2. Black-Scholes by Monte Carlo, same seed at every node

Inner 12-strike smile (`pricer` on an `EuropeanOptionSmile`, 1e5 paths): 1.96 ms.

| n | calls | fit time | vs same-seed MC: price / vol bp all / vega ≥ 1 | vs closed form: price / vol bp all / vega ≥ 1 | trailing coef (σ / k) | 12-strike smile proxy (speed-up) |
|--:|--:|--:|--:|--:|--:|--:|
| 4 | 5 | 0.09 s | 9.2e-1 / 2492 / 1691 | 9.0e-1 / 1699 / 1699 | 9.9e-2 / 6.7e-1 | 0.23 µs (×8500) |
| 8 | 9 | 0.04 s | 5.9e-2 / 1299 / 89 | 1.1e-1 / 1452 / 72 | 1.2e-3 / 3.1e-2 | 0.51 µs (×3800) |
| 12 | 13 | 0.10 s | 3.9e-3 / 1287 / 6.6 | 1.1e-1 / 1620 / 74 | 9.2e-5 / 1.2e-3 | 0.89 µs (×2200) |
| 16 | 17 | 0.16 s | 2.3e-3 / 28 / 4.4 | 1.1e-1 / 1452 / 71 | 4.3e-5 / 1.4e-4 | 1.63 µs (×1200) |
| 24 | 25 | 0.20 s | 1.4e-3 / 9.8 / 1.2 | 1.1e-1 / 1452 / 72 | 1.6e-5 / 6.3e-5 | 3.69 µs (×530) |
| 32 | 33 | 0.39 s | 6.7e-4 / 13.1 / **0.43** | 1.1e-1 / 1452 / 71 | 4.5e-6 / 4.0e-5 | 7.33 µs (×270) |

The column "vs closed form" is flat from n = 8: it is the error of the Monte Carlo pricer itself (1e5 plain paths: 0.106 in price, ~71 bp in vol on the well-conditioned points), not of the interpolation. The interpolation error (against the same-seed MC) falls to 0.4 bp at n = 32 on the vega ≥ 1 points but stalls at 10-13 bp over the whole box.

## 3. Black-Scholes by Monte Carlo, no fixed seed (new random numbers at every node)

| n | calls | vs closed form: price / vol bp all / vega ≥ 1 | trailing coef (σ / k) |
|--:|--:|--:|--:|
| 4 | 5 | 9.4e-1 / 1694 / 1694 | 9.8e-2 / 6.6e-1 |
| 8 | 9 | 1.3e-1 / 2179 / 2179 | 7.5e-3 / 3.1e-2 |
| 12 | 13 | 1.3e-1 / 2138 / 2138 | 1.6e-2 / 9.1e-4 |
| 16 | 17 | 2.3e-1 / 2179 / 2179 | 3.7e-2 / 1.2e-4 |
| 24 | 25 | 2.6e-1 / 2306 / 2306 | 4.8e-3 / 5.1e-5 |
| 32 | 33 | 3.1e-1 / 1481 / 349 | 3.6e-3 / 2.8e-5 |

Coefficient decay at n = 32 (max |c| at degrees 0, 4, 8, ..., 32):

| | degree 0 | 4 | 8 | 12 | 16 | 20 | 24 | 28 | 32 |
|:--|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| closed form, σ | 19 | 2.8e-2 | 4.6e-4 | 1.1e-5 | 2.8e-7 | 1.1e-8 | 4.0e-10 | 1.0e-11 | 4.3e-13 |
| closed form, k | 19 | 2.1e-1 | 4.2e-3 | 5.7e-4 | 2.3e-5 | 4.9e-7 | 5.5e-9 | 7.9e-12 | 8.1e-13 |
| MC same seed, σ | 19 | 2.8e-2 | 4.9e-4 | 5.5e-5 | 3.4e-5 | 1.6e-5 | 1.1e-5 | 1.5e-5 | 4.0e-6 |
| MC same seed, k | 19 | 2.1e-1 | 4.6e-3 | 1.0e-3 | 1.3e-4 | 5.3e-5 | 5.5e-5 | 3.7e-5 | 4.0e-5 |
| MC no seed, σ | 19 | 3.1e-2 | 3.0e-2 | 8.5e-3 | 2.2e-2 | 6.5e-3 | 2.3e-2 | 8.5e-3 | 2.5e-3 |
| MC no seed, k | 19 | 2.1e-1 | 4.3e-3 | 5.6e-4 | 1.3e-4 | 6.0e-5 | 4.7e-5 | 3.4e-5 | 2.5e-5 |

Without a fixed seed the σ coefficients stop decaying at ~1e-2 from degree 8 (the noise between nodes is white in σ; the k direction still decays because all k nodes of one σ share the paths), and the proxy is 2-3 times *worse* than a single MC price (0.2-0.3 against 0.106). With the seed, both directions decay until a floor of ~1e-5 (σ) and ~4e-5 (k): the same-seed MC price is piecewise smooth, with a kink wherever a path crosses a strike, so its coefficients decay only algebraically below the noise level. The unseeded numbers change from run to run (they depend on where the stream is).

## 4. Variance Gamma by Monte Carlo over σ ∈ [0.1, 0.4] (θ = -0.1, κ = 0.2), same seed

Inner 12-strike smile: 2.98 ms. Reference: the same-seed MC (no independent VG reference was run). The vega mask uses the Black-Scholes vega at σ, a rough proxy.

| n | calls | fit time | price err | vol err bp all / vega ≥ 1 | trailing coef (σ / k) | 12-strike smile (speed-up) |
|--:|--:|--:|--:|--:|--:|--:|
| 4 | 5 | (compile) | 1.1 | 2427 / 1794 (51 points with no implied vol) | 5.7e-2 / 8.2e-1 | 0.23 µs (×13000) |
| 8 | 9 | 0.04 s | 4.9e-2 | 1401 / 133 | 3.6e-4 / 3.6e-2 | 0.51 µs (×5800) |
| 12 | 13 | 0.08 s | 6.3e-3 | 29.6 / 8.4 | 4.0e-5 / 1.1e-3 | 0.88 µs (×3400) |
| 16 | 17 | 0.14 s | 1.8e-3 | 7.2 / 1.3 | 1.8e-5 / 2.3e-4 | 1.63 µs (×1800) |
| 24 | 25 | 0.22 s | 1.0e-3 | 7.7 / **0.74** | 7.9e-6 / 5.7e-5 | 3.67 µs (×810) |
| 32 | 33 | 0.35 s | 5.3e-4 | 3.6 / 0.38 | 5.0e-6 / 2.3e-5 | 7.33 µs (×410) |

## 5. AD through FastChebInterp

Loss `sum((proxy(σ, k_i) - target_i)^2)` over 12 strikes, targets = `blsprice` at σ = 0.23, gradient at σ = 0.3, compared with the analytic derivative from `chebgradient`.

| proxy | loss | ForwardDiff.derivative | Zygote.gradient |
|:--|--:|--:|--:|
| closed form, n = 32 | 7.3 µs | works, exact (rel. diff 0), 16 µs | works, rel. diff 1.5e-16, 19.6 µs |
| same-seed MC, n = 16 | 1.65 µs | works, rel. diff 1.5e-16, 3.5 µs | works, exact, 5.5 µs |

Both work out of the box: ForwardDiff through the generic Clenshaw code (Duals pass through `@fastmath` evaluation), Zygote through FastChebInterp's own `ChainRulesCore.rrule` (it calls `chebjacobian`). No own rules are needed for the first version. A `Float32` interpolant (Float32 nodes, values and box) stays `Float32`, also under ForwardDiff.

## 6. Smallest degree reaching 1 bp of implied vol

| inner pricer | over the whole box | on the vega ≥ 1 points |
|:--|:--|:--|
| BS closed form | **n = 24** (0.03 bp; n = 16 gives 54 bp) | **n = 16** (0.14 bp; n = 12 gives 3.2 bp) |
| BS MC same seed, vs the same-seed MC | not reached (13 bp at n = 32) | **n = 32** (0.43 bp; n = 24 gives 1.23 bp) |
| BS MC same seed, vs the closed form | not reached: the MC itself is ~71 bp off | not reached |
| BS MC no seed | not reached (≥ 349 bp) | not reached |
| VG MC same seed, vs the same-seed MC | not reached (3.6 bp at n = 32) | **n = 24** (0.74 bp) |

The issue's target, 1e-4 in implied vol = 1 bp, is met by the interpolation where the quotes have vega; the deep in-the-money / low-σ corner of the box (vega ≪ 1) is where all the large vol errors are, while the price error there is as small as elsewhere.

## 7. Smile evaluation: full 2-D Clenshaw per strike against contracting σ first

FastChebInterp evaluates each point with a full tensor Clenshaw, O(n²): 1 evaluation goes from 19 ns (n = 4) to 609 ns (n = 32). For a smile at one parameter point, contracting the parameter dimension once (O(n²)) and then one 1-D Clenshaw per strike (O(n)) gives the same numbers (max diff 7e-15):

| n | 8 | 16 | 24 | 32 | 48 |
|:--|--:|--:|--:|--:|--:|
| full, 12 strikes | 0.51 µs | 1.63 µs | 3.69 µs | 7.31 µs | 20.3 µs |
| σ contracted first | 0.14 µs | 0.35 µs | 0.72 µs | 1.23 µs | 2.92 µs |
| speed-up | ×3.6 | ×4.7 | ×5.2 | ×6.0 | ×6.9 |

## Judgement

**Worth a package, for Monte Carlo inner pricers only.** Evidence:

- Speed: a 12-strike smile costs 1.6-7.3 µs from the proxy (0.35-1.2 µs with σ contracted first) against 2-3 ms for the 1e5-path MC smile: ×270 to ×1800 per loss evaluation at the degrees that reach 1 bp, and the gradient comes for free with ForwardDiff/Zygote at ~2-3× the loss. For the closed form the proxy is *slower* than `blsprice` (1.6 µs against 0.52 µs at n = 16), so proxying fast pricers (closed forms, short Fourier sums) is pointless unless the parameter box is tiny; the issue already says so.
- Offline cost: n+1 smile calls per maturity in one parameter (0.4 s at n = 32). In d free parameters it is (n_σ+1)^d smile calls, since k is free; extrapolated (not measured) to 3 parameters at n = 16, 4913 calls × 2-3 ms ≈ 10-15 s per maturity at 1e5 paths. Affordable for a daily recalibration on a fixed box; at n = 32 in 3 parameters it is ~36 000 calls (~1.5-2 min).
- Accuracy: the proxy reproduces its inner pricer, not the true price. With plain 1e5-path MC the inner pricer is ~70 bp off, so the proxy's interpolation error (0.4 bp) is irrelevant next to it. The proxy's value is that it amortizes an expensive, *accurate* inner pricer (more paths, variance reduction) over many calibrations; that is where the package pays.

**What I would change in the design choices:**

1. **Adaptive degree: stop on a plateau, not only on `tol`.** With the seed, the MC coefficients floor at ~1e-5 (σ) and ~4e-5 (k), so a `tol` below that doubles forever. Use a plateau/chop rule (Chebfun's `standardChop` style) plus a maximum degree, report the floor, and default `tol` from the inner MC's standard error (FinancialMonteCarlo has `variance`/`confinter`): asking for less than a few standard errors buys nothing.
2. **Seeded MC is a requirement, not a recommendation.** Without it the σ coefficients never decay (1e-2 at degree 32) and the proxy is 2-3× worse than one MC price. `fit` should refuse a `MonteCarloConfiguration` with `reseed = false` (DomainError/ArgumentError), and the same Monte Carlo configuration should be used for all nodes.
3. **Degrees per dimension, with log-moneyness treated as free.** k needs 1.3-1.5× the degree of σ for the same coefficient size (k trailing coefficients 20-40× the σ ones at equal n), and k nodes cost nothing (one smile call prices all of them on the same paths); σ nodes are the expensive ones. Double the degree per dimension independently, as decided, and let the k degree grow without counting it in the call budget.
4. **Error target in vol, not price.** All large vol errors sit where the Black-Scholes vega is < 1 (deep ITM, low σ): n = 16 has 2.4e-5 price error yet 54 bp over the box (0.14 bp where vega ≥ 1). Either let `tol` be a vol tolerance checked on the quoted region (price tol × vega), or have the fit report the error on the quotes' region; otherwise the box corner drives the degree. (Rescaling the output, e.g. by vega, was not tried.)
5. **Own smile evaluation.** Contract the parameter dimensions once per parameter point, then a 1-D Clenshaw per strike: ×3.6 to ×7 on a 12-strike smile. FastChebInterp has no partial evaluation, so the `pricer(::FittedChebyshevProxy, ...)` for a smile needs its own (small) kernel, with its own `rrule` for Zygote; FinancialFFT's batched `clenshaw_cos_sums` could be reused for the 1-D strike pass.
6. **DomainError needs a wrapper.** FastChebInterp throws `ArgumentError` outside the box; the box check must be done by the package (a named function marked `@non_differentiable`, per the repo rules).
7. **Keep FastChebInterp for the fit and the generic point evaluation**: it builds the tensor by FFT, works with ForwardDiff, Zygote and `Float32` out of the box, so AD needs no custom rules for the first version.

## CPU and versions

```
Julia Version 1.13.5 (Commit f7631d18750, 2026-12-10), official release
OS: Linux (x86_64-linux-gnu); CPU: 4 × Intel(R) Xeon(R) Processor (cloud VM, LLVM target graniterapids)
Threads: 1 default, 1 interactive; NSIM = 100000
BenchmarkTools 1.8.0, FastChebInterp 1.3.1, FinancialMonteCarlo 0.11.2, FinancialToolbox 0.8.7, ForwardDiff 1.5.1,
MuladdMacro 0.2.7, StaticArrays 1.9.26, Zygote 0.7.22
```

Julia was installed from the official julialang-s3 tarball: `install.julialang.org` (juliaup) is blocked by this session's network policy.

## What I did not verify

- The maxima are over a 2500-point random test set, not the true sup norm over the box.
- VG was checked only against its own same-seed MC: no Fourier/closed-form VG reference, so the VG MC bias is not measured; its vega mask uses the Black-Scholes vega.
- No calibration was run with the proxy (no Optim loop, no DAX data), one maturity only, one free parameter only; the 3-parameter cost is extrapolated.
- No variance reduction (antithetic, control variates, Sobol) and no larger path counts: how the noise floor of the coefficients scales with Nsim was not measured.
- Mooncake and Enzyme were not tried; Zygote/ForwardDiff were tried on σ only (no gradient in k). No AD rule for the partial evaluation was written.
- Timings are BenchmarkTools minima on a shared 4-vCPU cloud VM with one thread; fit times are wall times of single runs, and the first degree of each table includes compilation. The unseeded MC numbers change from run to run.
- The adaptive doubling itself was not implemented, only the fixed degree list.
- `bench/CONTEXT.md` and `state/STATUS.md` were not updated: the routine asked for exactly two files on this branch.

<details><summary>Raw output of the run</summary>

```
# Chebyshev proxy prototype, 2026-12-17 15:36 UTC
Julia Version 1.13.5
Commit f7631d18750 (2026-12-10 07:42 UTC)
Build Info:
  Official https://julialang.org release
Platform Info:
  OS: Linux (x86_64-linux-gnu)
  CPU: 4 × Intel(R) Xeon(R) Processor
  WORD_SIZE: 64
  LLVM: libLLVM-20.1.8 (ORCJIT, graniterapids)
  GC: Built with stock GC
Threads: 1 default, 1 interactive, 1 GC (on 4 virtual cores)
Threads: 1; NSIM = 100000

## Black-Scholes closed form (blsprice)
inner pricer, 12-strike smile: 5.2e-07 s
n=  4 calls=   5 nodes=   25 fit=0.038 s trail=6.62e-01 (σ 9.97e-02, k 6.62e-01) eval1=18.7 ns smile12=0.23 µs (×2.26 vs inner)
    vs closed form            max|Δprice|=8.62e-01  max|Δvol|= 1687.30 bp (vega≥1:  1687.30 bp)  no-impvol: 14 (vega≥1: 14)
n=  8 calls=   9 nodes=   81 fit=0.000287 s trail=3.08e-02 (σ 1.34e-03, k 3.08e-02) eval1=42.8 ns smile12=0.51 µs (×1.02 vs inner)
    vs closed form            max|Δprice|=5.20e-02  max|Δvol|= 1404.80 bp (vega≥1:   102.28 bp)  no-impvol: 0 (vega≥1: 0)
n= 12 calls=  13 nodes=  169 fit=0.000931 s trail=9.89e-04 (σ 3.00e-05, k 9.89e-04) eval1=73 ns smile12=0.886 µs (×0.587 vs inner)
    vs closed form            max|Δprice|=1.36e-03  max|Δvol|= 1070.56 bp (vega≥1:     3.19 bp)  no-impvol: 0 (vega≥1: 0)
n= 16 calls=  17 nodes=  289 fit=0.000652 s trail=2.29e-05 (σ 5.68e-07, k 2.29e-05) eval1=136 ns smile12=1.63 µs (×0.318 vs inner)
    vs closed form            max|Δprice|=2.35e-05  max|Δvol|=   54.31 bp (vega≥1:     0.14 bp)  no-impvol: 0 (vega≥1: 0)
n= 24 calls=  25 nodes=  625 fit=0.00115 s trail=2.14e-08 (σ 9.53e-10, k 2.14e-08) eval1=307 ns smile12=3.69 µs (×0.141 vs inner)
    vs closed form            max|Δprice|=1.82e-08  max|Δvol|=    0.03 bp (vega≥1:     0.00 bp)  no-impvol: 0 (vega≥1: 0)
n= 32 calls=  33 nodes= 1089 fit=0.000776 s trail=5.78e-12 (σ 1.10e-12, k 5.78e-12) eval1=609 ns smile12=7.32 µs (×0.071 vs inner)
    vs closed form            max|Δprice|=2.13e-12  max|Δvol|=    0.00 bp (vega≥1:     0.00 bp)  no-impvol: 0 (vega≥1: 0)
n= 48 calls=  49 nodes= 2401 fit=0.00165 s trail=3.16e-15 (σ 6.25e-16, k 3.16e-15) eval1=1.67e+03 ns smile12=20.2 µs (×0.0257 vs inner)
    vs closed form            max|Δprice|=5.68e-14  max|Δvol|=    0.00 bp (vega≥1:     0.00 bp)  no-impvol: 0 (vega≥1: 0)
n= 64 calls=  65 nodes= 4225 fit=0.00115 s trail=1.78e-15 (σ 5.63e-16, k 1.78e-15) eval1=3.43e+03 ns smile12=39.8 µs (×0.0131 vs inner)
    vs closed form            max|Δprice|=3.91e-14  max|Δvol|=    0.00 bp (vega≥1:     0.00 bp)  no-impvol: 0 (vega≥1: 0)

## Black-Scholes MC, same seed at every node
inner pricer, 12-strike smile: 0.00196 s
n=  4 calls=   5 nodes=   25 fit=0.0852 s trail=6.65e-01 (σ 9.85e-02, k 6.65e-01) eval1=18.7 ns smile12=0.23 µs (×8.54e+03 vs inner)
    vs same-seed MC           max|Δprice|=9.23e-01  max|Δvol|= 2492.37 bp (vega≥1:  1690.90 bp)  no-impvol: 10 (vega≥1: 9)
    vs closed form            max|Δprice|=9.04e-01  max|Δvol|= 1698.55 bp (vega≥1:  1698.55 bp)  no-impvol: 10 (vega≥1: 9)
n=  8 calls=   9 nodes=   81 fit=0.0394 s trail=3.13e-02 (σ 1.24e-03, k 3.13e-02) eval1=42.8 ns smile12=0.512 µs (×3.83e+03 vs inner)
    vs same-seed MC           max|Δprice|=5.91e-02  max|Δvol|= 1299.47 bp (vega≥1:    88.94 bp)  no-impvol: 0 (vega≥1: 0)
    vs closed form            max|Δprice|=1.06e-01  max|Δvol|= 1452.09 bp (vega≥1:    72.49 bp)  no-impvol: 0 (vega≥1: 0)
n= 12 calls=  13 nodes=  169 fit=0.0966 s trail=1.16e-03 (σ 9.17e-05, k 1.16e-03) eval1=73 ns smile12=0.887 µs (×2.21e+03 vs inner)
    vs same-seed MC           max|Δprice|=3.93e-03  max|Δvol|= 1287.43 bp (vega≥1:     6.59 bp)  no-impvol: 0 (vega≥1: 0)
    vs closed form            max|Δprice|=1.06e-01  max|Δvol|= 1619.60 bp (vega≥1:    73.94 bp)  no-impvol: 0 (vega≥1: 0)
n= 16 calls=  17 nodes=  289 fit=0.155 s trail=1.38e-04 (σ 4.26e-05, k 1.38e-04) eval1=136 ns smile12=1.63 µs (×1.2e+03 vs inner)
    vs same-seed MC           max|Δprice|=2.31e-03  max|Δvol|=   28.00 bp (vega≥1:     4.38 bp)  no-impvol: 0 (vega≥1: 0)
    vs closed form            max|Δprice|=1.06e-01  max|Δvol|= 1452.09 bp (vega≥1:    70.97 bp)  no-impvol: 0 (vega≥1: 0)
n= 24 calls=  25 nodes=  625 fit=0.196 s trail=6.32e-05 (σ 1.59e-05, k 6.32e-05) eval1=308 ns smile12=3.69 µs (×531 vs inner)
    vs same-seed MC           max|Δprice|=1.36e-03  max|Δvol|=    9.80 bp (vega≥1:     1.23 bp)  no-impvol: 0 (vega≥1: 0)
    vs closed form            max|Δprice|=1.06e-01  max|Δvol|= 1452.09 bp (vega≥1:    72.24 bp)  no-impvol: 0 (vega≥1: 0)
n= 32 calls=  33 nodes= 1089 fit=0.392 s trail=4.00e-05 (σ 4.54e-06, k 4.00e-05) eval1=609 ns smile12=7.33 µs (×268 vs inner)
    vs same-seed MC           max|Δprice|=6.66e-04  max|Δvol|=   13.09 bp (vega≥1:     0.43 bp)  no-impvol: 0 (vega≥1: 0)
    vs closed form            max|Δprice|=1.06e-01  max|Δvol|= 1452.09 bp (vega≥1:    70.87 bp)  no-impvol: 0 (vega≥1: 0)

## Black-Scholes MC, no fixed seed (new numbers at every node)
inner pricer, 12-strike smile: 0.00196 s
n=  4 calls=   5 nodes=   25 fit=0.00854 s trail=6.64e-01 (σ 9.75e-02, k 6.64e-01) eval1=18.7 ns smile12=0.23 µs (×8.56e+03 vs inner)
    vs closed form            max|Δprice|=9.41e-01  max|Δvol|= 1693.69 bp (vega≥1:  1693.69 bp)  no-impvol: 47 (vega≥1: 43)
n=  8 calls=   9 nodes=   81 fit=0.043 s trail=3.12e-02 (σ 7.47e-03, k 3.12e-02) eval1=42.8 ns smile12=0.512 µs (×3.83e+03 vs inner)
    vs closed form            max|Δprice|=1.28e-01  max|Δvol|= 2179.15 bp (vega≥1:  2179.15 bp)  no-impvol: 2 (vega≥1: 0)
n= 12 calls=  13 nodes=  169 fit=0.078 s trail=1.57e-02 (σ 1.57e-02, k 9.06e-04) eval1=73 ns smile12=0.886 µs (×2.22e+03 vs inner)
    vs closed form            max|Δprice|=1.27e-01  max|Δvol|= 2138.38 bp (vega≥1:  2138.38 bp)  no-impvol: 0 (vega≥1: 0)
n= 16 calls=  17 nodes=  289 fit=0.11 s trail=3.71e-02 (σ 3.71e-02, k 1.21e-04) eval1=136 ns smile12=1.63 µs (×1.2e+03 vs inner)
    vs closed form            max|Δprice|=2.26e-01  max|Δvol|= 2179.15 bp (vega≥1:  2179.15 bp)  no-impvol: 0 (vega≥1: 0)
n= 24 calls=  25 nodes=  625 fit=0.188 s trail=4.82e-03 (σ 4.82e-03, k 5.11e-05) eval1=324 ns smile12=3.69 µs (×533 vs inner)
    vs closed form            max|Δprice|=2.59e-01  max|Δvol|= 2305.60 bp (vega≥1:  2305.60 bp)  no-impvol: 0 (vega≥1: 0)
n= 32 calls=  33 nodes= 1089 fit=0.326 s trail=3.63e-03 (σ 3.63e-03, k 2.83e-05) eval1=609 ns smile12=7.44 µs (×264 vs inner)
    vs closed form            max|Δprice|=3.09e-01  max|Δvol|= 1480.69 bp (vega≥1:   349.01 bp)  no-impvol: 0 (vega≥1: 0)

## Variance Gamma MC over σ ∈ [0.1, 0.4] (θ = -0.1, κ = 0.2), same seed
inner pricer, 12-strike smile: 0.00298 s
n=  4 calls=   5 nodes=   25 fit=0.0133 s trail=8.20e-01 (σ 5.71e-02, k 8.20e-01) eval1=18.7 ns smile12=0.23 µs (×1.3e+04 vs inner)
    vs same-seed MC           max|Δprice|=1.10e+00  max|Δvol|= 2427.00 bp (vega≥1:  1793.50 bp)  no-impvol: 51 (vega≥1: 47)
n=  8 calls=   9 nodes=   81 fit=0.0438 s trail=3.57e-02 (σ 3.59e-04, k 3.57e-02) eval1=42.8 ns smile12=0.511 µs (×5.83e+03 vs inner)
    vs same-seed MC           max|Δprice|=4.85e-02  max|Δvol|= 1400.83 bp (vega≥1:   133.19 bp)  no-impvol: 4 (vega≥1: 0)
n= 12 calls=  13 nodes=  169 fit=0.0844 s trail=1.06e-03 (σ 3.96e-05, k 1.06e-03) eval1=73 ns smile12=0.884 µs (×3.38e+03 vs inner)
    vs same-seed MC           max|Δprice|=6.32e-03  max|Δvol|=   29.60 bp (vega≥1:     8.36 bp)  no-impvol: 0 (vega≥1: 0)
n= 16 calls=  17 nodes=  289 fit=0.144 s trail=2.29e-04 (σ 1.81e-05, k 2.29e-04) eval1=136 ns smile12=1.63 µs (×1.83e+03 vs inner)
    vs same-seed MC           max|Δprice|=1.78e-03  max|Δvol|=    7.16 bp (vega≥1:     1.29 bp)  no-impvol: 0 (vega≥1: 0)
n= 24 calls=  25 nodes=  625 fit=0.215 s trail=5.65e-05 (σ 7.87e-06, k 5.65e-05) eval1=308 ns smile12=3.67 µs (×813 vs inner)
    vs same-seed MC           max|Δprice|=1.03e-03  max|Δvol|=    7.66 bp (vega≥1:     0.74 bp)  no-impvol: 0 (vega≥1: 0)
n= 32 calls=  33 nodes= 1089 fit=0.348 s trail=2.25e-05 (σ 5.04e-06, k 2.25e-05) eval1=608 ns smile12=7.33 µs (×407 vs inner)
    vs same-seed MC           max|Δprice|=5.27e-04  max|Δvol|=    3.56 bp (vega≥1:     0.38 bp)  no-impvol: 0 (vega≥1: 0)

## AD through FastChebInterp (closed-form proxy, n = 32)
loss: 7.32 µs; analytic gradient (chebgradient): 1.5092588667e+03
ForwardDiff  works: 1.5092588667e+03 (rel. diff 0.0e+00), 16 µs
Zygote       works: 1.5092588667e+03 (rel. diff 1.5e-16), 19.6 µs

## AD through FastChebInterp (same-seed MC proxy, n = 16)
loss: 1.65 µs; analytic gradient (chebgradient): 1.4695292482e+03
ForwardDiff  works: 1.4695292482e+03 (rel. diff 1.5e-16), 3.45 µs
Zygote       works: 1.4695292482e+03 (rel. diff 0.0e+00), 5.53 µs

## Smile by partial evaluation (contract σ first), closed-form proxy
n=  8 full 2-D Clenshaw per strike 0.512 µs, partial 0.141 µs (×3.64), max diff 7.1e-15
n= 16 full 2-D Clenshaw per strike 1.63 µs, partial 0.35 µs (×4.67), max diff 7.1e-15
n= 24 full 2-D Clenshaw per strike 3.69 µs, partial 0.715 µs (×5.16), max diff 7.1e-15
n= 32 full 2-D Clenshaw per strike 7.31 µs, partial 1.23 µs (×5.96), max diff 7.1e-15
n= 48 full 2-D Clenshaw per strike 20.3 µs, partial 2.92 µs (×6.93), max diff 7.1e-15

## Outside the box, Float32
σ = 0.6 outside the box: ArgumentError (the design asks for DomainError: needs a wrapper)
Float32 proxy: eltype(coefs) = Float32, value type = Float32, |Δ| vs Float64 proxy = 4.764213505481507e-6
ForwardDiff on the Float32 proxy: Float32

## Coefficient decay, n = 32: max_j |c[i, j]| (σ degree i) and max_i |c[i, j]| (k degree j)
closed form σ: 1.9e+01 2.8e-02 4.6e-04 1.1e-05 2.8e-07 1.1e-08 4.0e-10 1.0e-11 4.3e-13
closed form k: 1.9e+01 2.1e-01 4.2e-03 5.7e-04 2.3e-05 4.9e-07 5.5e-09 7.9e-12 8.1e-13
MC same seed σ: 1.9e+01 2.8e-02 4.9e-04 5.5e-05 3.4e-05 1.6e-05 1.1e-05 1.5e-05 4.0e-06
MC same seed k: 1.9e+01 2.1e-01 4.6e-03 1.0e-03 1.3e-04 5.3e-05 5.5e-05 3.7e-05 4.0e-05
MC no seed σ: 1.9e+01 3.1e-02 3.0e-02 8.5e-03 2.2e-02 6.5e-03 2.3e-02 8.5e-03 2.5e-03
MC no seed k: 1.9e+01 2.1e-01 4.3e-03 5.6e-04 1.3e-04 6.0e-05 4.7e-05 3.4e-05 2.5e-05
```

</details>
