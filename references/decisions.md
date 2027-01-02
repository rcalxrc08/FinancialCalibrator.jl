# Decisions

_Architecture decisions, oldest first. Append; a reversed decision gets a new entry that says "supersedes D-NNN"._
(Layer 3 reference.) Read before a refactor: a structure that looks accidental may be an entry here. The evidence and
the details stay in the reference each entry points to.

## D-001 (2026-11-02, 7d788d0) Spot and dividends come from the model's `Underlying`

- **Decision:** `MarketData` holds maturities, rates, strikes and volatilities only; spot and the dividend curve are in
  the `Underlying` the model is built on, never passed as arguments.
- **Why:** one source of truth for the forward; a pricing method of FinancialMonteCarlo's interface already reads them
  from the model.
- **Consequences:** `adapter` returns `(underlying, mkt)`; rule in `CLAUDE.md`.
- **Status:** replaced in part by D-007 (the underlying is an argument next to the model) and D-038 (no `MarketData`: the rate is an argument too)

## D-002 (date not recorded; ChainRulesCore made hard in #39) No package that differentiates is a hard dependency

- **Decision:** ForwardDiff, Zygote, Enzyme, Mooncake are weak dependencies or not dependencies at all;
  DifferentiationInterface/ADTypes (interfaces), ImplicitDifferentiation (author's choice) and ChainRulesCore (#39) are
  hard. `default_backend()` is ForwardDiff when loaded, FiniteDiff otherwise.
- **Why:** users choose the AD backend; loading a heavy AD package must not be the price of calibrating.
- **Consequences:** backend-specific rules live in `ext/`; details in `dependencies.md`.
- **Status:** active

## D-003 (2026-11-19, 966e245; #39) No branches on the differentiated path

- **Decision:** no `if`/ternary on a flag or a value in pricing and loss code: `ifelse`, `Bool * x`, `call_put_sign`
  weights, `max`/`min`; validations in `@non_differentiable` functions called directly (#43, which superseded the
  `ChainRulesCore.@ignore_derivatives` blocks of #39: their closures cost Zygote ~11 μs each). Branch-free part
  superseded by D-006.
- **Why:** Zygote is about 20x slower through branches, and cannot differentiate some of them at all. Zygote 0.7.19
  (2026-11-22) fixed the branch stacks (FluxML/Zygote.jl#1754): re-measured, a branch costs Zygote no more than a select
  (`autodiff.md`), so this reason holds only for older Zygote; the rule is relaxed in D-006.
- **Consequences:** rule in `CLAUDE.md`; details in `autodiff.md`.
- **Status:** active

## D-004 (2026-11-20, 872e4e1; #40) The `try` of `loss` stays outside what Zygote and Mooncake differentiate

- **Decision:** `loss_value` is the loss without the `try`; `loss` has a ChainRules `rrule` (Zygote) and a Mooncake
  `rrule!!` (extension) that run the `try` around the reverse pass, giving `Inf` and a zero gradient on a numerical
  failure.
- **Why:** neither Zygote nor Mooncake can differentiate a `catch`.
- **Consequences:** `loss`, its rrule and the Mooncake rule change together (`src/03_loss/CONTEXT.md`); #42 tracks that
  the zero gradient can hide a failing derivative.
- **Status:** active

## D-005 (2026-11-20, 633bba0 → 0aa5eff) Layered context (Interpretable Context Methodology)

- **Decision:** the context follows arXiv:2603.16021: `CLAUDE.md` (L0), `CONTEXT.md` routing (L1), stage contracts
  (L2), `references/` (L3), `state/` (L4, added 2026-11-21); `test/context.jl` keeps the map in sync with the code.
- **Why:** the previous single CLAUDE.md had grown to ~4700 words, loaded whole for every task.
- **Consequences:** a change updates the contracts, references and `state/STATUS.md` it touches in the same commit.
- **Status:** active

## D-006 (2026-11-22) Branches allowed on the differentiated path (supersedes the branch-free part of D-003)

- **Decision:** `if` and ternaries on flags or values are allowed in pricing and loss code; where a select is used,
  `Bool *` or weights rather than `ifelse` on a scalar flag; validations stay `@non_differentiable` functions (#43).
- **Why:** Zygote 0.7.19 fixed the branch stacks (FluxML/Zygote.jl#1754): on the toy kernel of #39 a ternary 18-21 →
  2.8-2.9 μs against 3.2-3.4 μs for `Bool *`, nested branches as fast as nested `ifelse` (`autodiff.md`); `ifelse` on a
  scalar flag stays ~4x `Bool *`. Mooncake and Enzyme never cared.
- **Consequences:** the test extras require Zygote 0.7.19; rule in `CLAUDE.md`; `autodiff.md`.
- **Status:** active

## D-007 (2026-11-25; FinancialMonteCarlo#72, 0.3.0) The underlying is an argument next to the model

- **Decision:** with FinancialMonteCarlo 0.10 the models hold only their parameters. `calibrate(model, und, method,
  mkt)`, `calibrated_parameters(model, und, method, mkt, vols)`, `loss_cache(model, und, method, mkt)`, and the public
  `vol_errors`/`loss` take the `Underlying` after the model; with a cache, the internal 5-argument forms read the spot
  and one `Underlying(S0, d_i)` per maturity (flat-equivalent dividend) from the cache.
- **Why:** one `set_parameters!` per evaluation and scalar dividends per maturity: the pricers integrate a number instead
  of the dividend curve at every loss and gradient (FinancialMonteCarlo#72, #44); the AD rules of the internal loss keep
  their arity.
- **Consequences:** breaking (0.3.0); `adapter` still returns `(underlying, mkt)`, now passed as is.
- **Status:** active

## D-008 (2026-11-29) The closed-form loss compiles with Reactant

- **Decision:** `loss` and `vol_errors` take `params::AbstractVector{<:Number}` (a traced number is a `Number`, not a
  `Real`); the flag of the analytic kernels is untyped (FinancialToolbox's `call_put_sign` checks it, its D-011);
  `FinancialCalibratorReactantExt` skips `check_prices`/`check_shift` on traced values. The cache and the market data
  are constants of the program, the parameters are traced. Compat FinancialToolbox 0.8.3, FinancialMonteCarlo 0.10.1.
- **Why:** first step towards XLA for the calibration (the analytic pricers; FinancialFFT later). Values to 1e-15,
  Enzyme gradient to 5e-15 against ForwardDiff, Linux CPU and CUDA.
- **Consequences:** slower than the host (0.55 ms CPU, 24 ms on an MX150, host ~50 μs; docs/src/backends.md): the
  traced implied volatility (FinancialToolbox D-010). `test/reactant` is local only. Windows: EnzymeAD/Reactant.jl#3848.
- **Status:** active

## D-009 (2026-11-30, #48) The solver of the implicit function remembers its last solution

- **Decision:** `CalibrationSolver` keeps its last quotes and solution (a `Ref{Any}`, compared with `==`), and
  `calibrated_parameters_function` builds the implicit function once and returns `vols -> parameters`.
- **Why:** ForwardDiff differentiates in chunks, one call per chunk on the same values, and each call calibrated again:
  (calls - 1) × one calibration extra, 2.9x at 45 quotes (#48). The memo is the ImplicitDifferentiation FAQ's advice
  ("Memoization"), and needs the implicit function to outlive one call: `calibrated_parameters` builds a new one per
  call, so it keeps the one-chunk advice of the docs.
- **Consequences:** the solver is mutable state inside the implicit function, a constant for every back-end (Enzyme
  `Const`, Mooncake zero derivative of `implicit_calibration`, Zygote inside the rrule).
- **Status:** replaced by D-038: a calibration is differentiated at its own inputs, there is nothing to remember

## D-010 (2026-11-30, #49) Conditions linear in the quotes: B = -J₀ᵀ S without differentiating the pricing

- **Decision:** the solver returns the byproduct `LinearQuotes` (v₀, y₀, J₀ᵀ, g₀, positions) and the
  conditions are c(v, x) = ∇ₓL(x, v₀) - J₀ᵀ (S v - S v₀); g₀ stands for ∇ₓL(y₀, v₀) when the variables are the plain
  solution and either the quotes visibly move (another element type, or other values) or the variables are
  differentiated by ForwardDiff (`dual_variables`, the default): only then is x not differentiated.
  On the device (#50, 2026-12-10) J₀ᵀ is an array of the device like the quotes, and J₀ᵀ (S v - S v₀) is one reduction
  per variable (`quotes_term`), a number on the host like the gradient part, so the conditions stay a host vector.
- **Why:** the errors are σ_model(x) - vols[positions], linear in the quotes, so ∂ᵥ∇ₓL = -Jₓᵀ S exactly. ImplicitDifferentiation
  evaluates the conditions and their derivatives at the solution only, where c, ∂ₓc and ∂ᵥc are exactly those of
  ∇ₓL. Bw and Bᵀz were one pushforward through the pricing each, unbatched (#34: 1.5 s of a 2.9 s VJP, 108 × 16 ms of
  the full Jacobian), now one matrix-vector product.
- **Consequences:** the gradient part is still evaluated when the quotes are differentiated; reusing g₀ there is decided
  from the arguments and the backend of y: every backend of x gets the saving with ForwardDiff for y (the default);
  with Enzyme or Mooncake for both, the plain-array calls recompute it (exact). J₀ and g₀ cost one Jacobian and one
  gradient of the errors
  per calibration: on 15 quotes about what they save (Zygote outside 0.14 s against 0.12-0.14 s), from 99 quotes the
  gradients 2-3x and the Jacobians 2.5-8.5x faster than 0.4.5, the Zygote gradient on 1929 quotes 30x (57 → 1.9 s);
  `benchmark/backends/results/2026-12-01.txt`. On the device (#50, against master in alternating fresh processes, Zygote outside):
  Heston/Cos gradients 2-3x on 99 quotes (0.99 → 0.36 s), 8.5x on 1929 (40 → 4.8 s), the Jacobian 4.7x on 99 quotes,
  the first call 30-50% less compilation; the conditions on the device were the gradient at the current quotes,
  differentiated through the pricer. On the device ForwardDiff for x (the default) builds ∂c/∂v by n/12 pushforwards with
  a synchronization per parameter: 2.6 s of a 1929-quote `Float32` gradient, 0.43 s with x = Zygote or Mooncake (as on
  the host), which now work there (#50).
- **Status:** active

## D-011 (2026-12-07, #47) A method sized from a tolerance is sized once per maturity in the cache

- **Decision:** `loss_cache` keeps one method per maturity with quotes (`cache.methods`, from `maturity_method`): the
  method as given, except `LewisMethod(ε)`, whose grid the FinancialFFT extension chooses there once, at the start
  parameters (`quadrature_grid`), as `LewisMethod(A, N)`. After the optimizer and the polish, `resize_methods!` chooses
  them again at the optimum where `method_covers` says the start grid is narrower or coarser than the one required
  there, and the polish runs again with them; since #55 (2026-12-13) the first stage too, from that optimum, at most three
  times (`MAX_RESIZES`).
- **Why:** `LewisMethod(ε)` chose its grid at every pricing, about one and a half prices per maturity per loss (#47):
  with fixed grids the loss is 4-7x faster on DAX (Black–Scholes, Kou, Heston; Variance Gamma 1.2x, dominated by its
  170000-node short maturity), with the same values at the start.
- **Consequences:** the grids are constants for every AD backend, as a fixed `LewisMethod(A, N)`. The cache is no
  longer immutable after it is built: `resize_methods!` runs in `optimal_variables_and_errors`, so in the solver of
  `calibrated_parameters` too, before the conditions and the byproduct of D-010 are evaluated on the same cache (never
  inside differentiated code). `CosMethod(ε)` too since #55 (2026-12-13), with a FinancialFFT that has
  `cos_fixed_method`: the fixed form `CosMethod(N; tail)` carries the tail a small tolerance chooses, bit for bit the
  prices of the tolerance. Its tail is a number of the float type of the strikes, the default floor included, so the
  methods of the cache share one type; one covers another where its tail is as small and its terms as many once scaled
  by the ratio of the logs of the tails (never below the ratio of the widths). Without `cos_fixed_method` the
  extension leaves `CosMethod(ε)` choosing at every pricing.
- **Status:** active; since D-020 the sizes live in the plan, and since 0.7.0 they are checked at the optimum before the polish
  too: Heston on DAX with `CosMethod(1e-6)` needs 14 Jacobians in the polish, 27 when it ran on sizes about to change

## D-012 (2026-12-08, #33, #52) The default first stage is LBFGS with MoreThuente when autodiff differentiates

- **Decision:** the default `opt_method` of `calibrate`, `calibrated_parameters` and `calibrated_parameters_function`
  is `DEFAULT_OPTIMIZER = DefaultOptimizer()`, which `first_stage(opt_method, autodiff)` turns into
  `LBFGS(linesearch = MoreThuente())`, or `NelderMead()` when `autodiff` is `AutoFiniteDiff()` (the default without
  ForwardDiff loaded, where a gradient costs a loss per variable). An optimizer passed is used as is. `g_tol = 1e-6`
  stays for every float type.
- **Why:** on DAX (recommended method of each model, ForwardDiff, the default start and 4 starts scaled by U(0.5, 1.5),
  2026-12-08, Float64): LBFGS reaches the best optimum from all 30 starts of the six smooth models, 1.5–3x faster
  than Nelder–Mead (Merton 0.14 → 0.07 s, Variance Gamma 2.0 → 1.0, NIG 0.88 → 0.49, Heston 0.62 → 0.23; Kou 1.06 →
  1.38 s), while Nelder–Mead misses 3 of 5 Kou starts (+10%) and ends the mixture of three lognormals 2.7% above.
  HagerZhang, LBFGS's own line search, is as fast in Float64 but took 1216 losses from one mixture start (MoreThuente
  at most 131) and 2.5x the losses in Float32 (#52). A `g_tol` scaled by `sqrt(eps(T))` in Float32 (#52 proposal 2)
  was 3.4x faster on synthetic Heston quotes but, on the market quotes, missed Kou from 4 of 5 starts and ended the
  mixture 60% above: rejected.
- **Consequences:** a default calibration from a far start lands in the same basin more often (Kou), and the end point
  of a default calibration differs from 0.4 where Nelder–Mead stopped in another basin. `NelderMead()` stays available
  as the fourth argument. In Float32 on market quotes no first stage is robust (Nelder–Mead misses Kou 5/5, LBFGS
  Variance Gamma 3/5).
- **Status:** active

## Search visibility (2026-12-02)

The docs set `canonical` to https://rcalxrc08.github.io/FinancialCalibrator.jl/, so the versioned and unversioned copies of a page count as one for search
engines, and `CITATION.cff` gives GitHub and Zenodo the citation metadata; the GitHub description, homepage and topics
were set at the same time.

## D-013 (2026-12-08, #19) The closed forms are a package of their own: FinancialClosedForms.jl

- **Decision:** `AnalyticMethod`, its generic `pricer`, the kernels and models, `FinancialCalibratorCUDAMooncakeExt` (the
  Mooncake rule on the device) and `check_shift` of the Reactant extension move to FinancialClosedForms.jl (LocalRegistry,
  rcalxrc08/FinancialClosedForms.jl, #19 is its #1). FinancialCalibrator depends on it. It re-exported `AnalyticMethod` until 0.7; since 0.8 (#112) the user
  loads FinancialClosedForms, as FinancialFFT for its methods, and each name has one home and one page of documentation.
- **Why:** the closed forms are a method of FinancialMonteCarlo's `pricer` interface, not specific to calibration, and
  the numerical packages need them as references.
- **Consequences:** a new closed form is a PR there; the kernel's own tests (Zygote pullback, gradients) moved with it,
  the calibration tests with `AnalyticMethod` stay here. Black and Scholes calls `blsprice` there (its D-003).
  Since D-037 it is no dependency of the package, only of its tests, benchmarks and docs.
- **Status:** active

## D-014 (2026-12-08, #44) The closed-form loss on the host is one scalar loop over the quotes

- **Decision:** `loss_value` and the conditions of `calibrated_parameters` go through `half_squared_errors`: for
  `AnalyticMethod` in `SerialMode` it is one loop over the quotes (`analytic_half_squares`), with the kernel of each
  maturity built once (`FinancialClosedForms.strike_pricer`, the prices of `pricer` bit for bit), then per quote the
  price, `blsimpv` and the squared error accumulated by `muladd`. Any other method, the device and traced numbers
  (`scalar_loop`, false in the Reactant extension) keep `sum(abs2, vol_errors(...)) / 2`. `vol_errors` is unchanged.
- **Why:** no array allocated (35 → 7 allocations per loss); measured on SLNM/DAX (99 quotes) one process per backend:
  value 64.0 → 61.5 μs, ForwardDiff 93.9 → 90.6, Enzyme forward 109.5 → 105.1, Enzyme reverse 134.2 → 128.7,
  Mooncake 125.2 → 105.9 μs. `blsimpv` is 2/3 of the value, so the loop saves the plumbing only.
- **Consequences:** Zygote differentiates the loop at about twice the cost (1.73 → 3.61 ms): #54. The sum is sequential,
  so the loss differs from the broadcast form in the last bits.
- **Status:** superseded by D-017 (2026-12-11, #61)


## D-015 (2026-12-08, #25) A smile per maturity: MarketData in the layout of FinancialMonteCarlo's OptionSurface

- **Decision:** `MarketData` holds the strikes and the volatilities of each maturity as ArraysOfArrays `VectorOfVectors`
  (one flat vector each, `Strikes[i]` the view of maturity `i`, the offsets checked equal), as FinancialMonteCarlo
  stores the strikes of an `OptionSurface` (FinancialMonteCarlo#83). The quotes enter the loss and the derivatives flat,
  `flatview(mkt.Volatility)`, maturity by maturity: `vols` of `vol_errors`, `calibrated_parameters` and its function is
  that vector (a surface is flattened), `CalibratedData.ModelVolatility` has the layout of `mkt.Volatility`.
  `MarketData(T, dates, rates, strikes::Vector, vols::Matrix)` still builds a grid. The adapter keeps the moneyness
  points of each maturity, and the CBOE strategies the listed strikes of each expiry within a moneyness range.
- **Why:** a market lists its own strikes for each expiry, and short expiries cover a narrower range than long ones:
  the grid made the CBOE strategies interpolate onto a common moneyness grid and drop the expiries that did not cover
  it, and the adapter reject a surface with a missing point. A flat vector is the natural input for AD (no reshape, no
  NaN padding) and one array on the GPU (the offsets stay on the host, Adapt moves the flat vectors only); the layout is
  FinancialMonteCarlo's, so that the loss can later price the whole surface in one call (FinancialMonteCarlo#83).
- **Consequences:** breaking (0.5.0): a Jacobian with respect to the quotes has a column per quote, maturity by
  maturity, instead of the column-major order of a matrix; `mkt.Volatility[i][j]` replaces `mkt.Volatility[i, j]`;
  the `moneyness` of the CBOE strategies is a range, `(0.8, 1.2)` by default, and a CBOE surface has every listed strike
  in it (many more quotes than the 9-point grid). ArraysOfArrays is a direct dependency (it already was one of
  FinancialMonteCarlo). On DAX, a grid, the loss and the calibration are unchanged bit for bit.
- **Status:** replaced by D-038 for the type; the layout stays, that of FinancialMonteCarlo's surface

## D-016 (2026-12-08, #41, #54) What a backend sees of the loss: positional calls, reused Mooncake rules, priceable outside Enzyme, no identity on the quotes

- **Decision:** (1) the package differentiates `quote_errors(params, model, method, mktData, cache, vols)`, positional;
  `vol_errors` is its keyword front end, and no keyword is typed by a `UnionAll`. (2) The Mooncake rule of `loss` takes
  the derived rule of `loss_value` from a pool per signature and gives it back after its pullback, instead of calling
  `build_rrule` at every call. (3) Under Zygote the closed-form loss takes the broadcast form (a ChainRules `rrule` of
  `half_squared_errors` for `AnalyticMethod{SerialMode}`); Enzyme, Mooncake and ForwardDiff keep the scalar loop (D-014;
  since D-017 every backend takes the broadcast form and the rule is gone).
  (4) Under Enzyme `priceable` runs through `Base.invokelatest` in forward and reverse rules, not as `inactive`.
  (5) No function on the differentiated path returns the quotes unchanged: the layout of the surface is dispatched on
  (`quote_errors` and `half_squared_errors` have a method for `VectorOfVectors` that flattens and calls the flat one).
- **Why:** (1) Zygote regenerated a pullback at every call for the `UnionAll` keyword (60% of its mixture gradient); a
  plain keyword still costs it 5x a positional argument (toy). (2) `build_rrule` returns a copy with unbuilt inner rules:
  Mooncake compiled them again at every call (Heston/Cos gradient 64 → 10 ms on master). (3) #54: Zygote is 2x slower on
  the loop. (4) Enzyme compiles inactive calls and rule bodies into its module, where EnzymeAD/Enzyme.jl#4108 corrupts
  `ComplexF32` values: `priceable` was wrong there and the Float32 Heston gradient a silent zero (#41 group 7).
  (5) Enzyme keeps such an identity (`flat_quotes`, #25) as a call that returns the constant quotes of the market, which
  it cannot prove inactive: the Enzyme Jacobian of `vol_errors` on the Fourier methods needed runtime activity (`@inline`
  did not help).
- **Consequences:** a new function on the differentiated path takes its data positionally; a new reverse rule that
  wraps a derived Mooncake rule reuses it the same way (not reentrant while its pullback is pending, so one per pending
  call). With Enzyme, Float32 Fourier pricing of Heston raised a `DomainError` until #4108 was fixed (Enzyme 0.13.222,
  now the compat floor; `priceable` is `inactive` again, 2026-12-18). Measurements in `references/autodiff.md`.
- **Status:** active

## D-017 (2026-12-11, #61) The loss is the broadcast form for every method and backend; the host prices of the maturities by a loop of vcats

- **Decision:** `half_squared_errors(params, model, method, mktData, cache, vols) = sum(abs2, quote_errors(...)) / 2`
  for every method, backend and array type: the scalar loop of the closed form on the host (D-014), its Zygote `rrule`
  (D-016 (3)) and `scalar_loop` (and its Reactant methods) are gone. `maturity_errors` collects the prices of the
  maturities with `all_active_prices`: on host arrays a loop of `vcat`s, elsewhere (device, traced arrays) the
  comprehension and one `reduce(vcat)` as before. Compat FinancialToolbox 0.8.7 (#106, #108), FinancialClosedForms 0.1.4.
- **Why:** FinancialToolbox 0.8.4 vectorizes the broadcasts of `blsimpv`, 0.8.5 brings ForwardDiff's duals to them and
  fixes Enzyme's batched reverse mode, and FinancialClosedForms 0.1.4 prices small smiles with the kernel again; none of
  it reaches a loop of scalar calls. SLNM on DAX (99 quotes), one fresh process per case, loop / broadcast: ForwardDiff
  gradient 89.1 / 68.9 μs (Float64), 74.5 / 50.0 μs (Float32); Mooncake 124 / 99 μs, 85.7 / 67.1 μs; Enzyme reverse
  110.6 / 99.5 μs (Float64); Zygote 1.78 / 1.78 ms (it already took the broadcast); the value 56.8 / 47.8 μs; a
  ForwardDiff calibration 4.80 / 4.88 ms (Float64), 4.57 / 2.84 ms (Float32). The comprehension's closure stored a field
  of the constant cache next to the active model, which Enzyme rejected in Float32 (EnzymeRuntimeActivityError, #41
  item 9; the loop had hidden it from the loss): a loop of `vcat`s has no closure, and no mutation (Zygote).
- **Consequences:** Enzyme reverse differentiates `vol_errors` and the loss of the closed forms in Float32 on the host
  (tested). The device keeps the comprehension, whose `reduce(vcat)` Mooncake differentiates through its rule (#41 group
  3b). FinancialClosedForms' `strike_pricer` is no longer used here. Enzyme next to ForwardDiff in the implicit backends (`x`,
  `y`, `conditions_backend`) needs no runtime activity on the closed forms and Black–Scholes/Cos, with FinancialToolbox
  0.8.7 (rcalxrc08/FinancialToolbox.jl#108: its vectorized broadcasts of duals returned the constant strikes into the
  tuple of their arguments through small calls) and the conditions returning an array of their own from each branch (a
  variable held either g₀, constant, or a computed gradient); before, the broadcast loss had made `y` need it too (#41
  group 2). On Lewis and Cos for VG and Heston it fails to compile: EnzymeAD/Enzyme.jl#4193 (`exp2` of a run-time
  integer, through ForwardDiff's `ldexp` in Base's complex arithmetic on duals). Enzyme forward was slower on the broadcast (131 μs against 77 on the loop, SLNM/DAX loss gradient):
  its batched lanes did not vectorize in FinancialToolbox's whole-broadcast rule, fixed in
  rcalxrc08/FinancialToolbox.jl#106 (loop / broadcast with the fix, fresh processes: 79.4 / 81.3 μs, `Float32` 66.1 /
  54.1 μs). `loss_gradient` converts the gradient to the
  asserted `Vector`: DifferentiationInterface returns Enzyme forward's `TupleArray` by design
  (JuliaDiff/DifferentiationInterface.jl#754), which made Enzyme forward as `conditions_backend` fail on master too.
- **Status:** active

## D-018 (2026-12-14, #56) Market data as an option surface of FinancialMonteCarlo; the loss still per maturity

- **Decision:** market data convert both ways with FinancialMonteCarlo's `EuropeanOptionSurface` (0.10.2, its #83):
  `ZeroRate(mkt)` (an `ImpliedCurve` through the zero rates of the maturities), `EuropeanOptionSurface(mkt, und)` (the
  out of the money options of the loss: `out_of_the_money_calls`, shared with `loss_cache`) and
  `MarketData(surface, und, zero_rate; vols | prices, refDate | maturityDates)` (the rate of each maturity from the integral of the
  curve; prices inverted with the flags of the surface). The loss keeps pricing each maturity with its scalar rate and
  the flat-equivalent dividend (option 1 of #56); pricing the surface in one call (option 2) waits for a method that
  specializes the surface pricer (rcalxrc08/FinancialFFT.jl#92).
- **Why:** an interface with the rest of the ecosystem (a FinancialMonteCarlo surface in; the surface of the quotes and
  the model prices on it out) that leaves the loss as it is. On DAX the surface priced on `ZeroRate(mkt)` and the
  underlying has the prices of the loss: Black–Scholes closed form within 1.4e-13 relative, Heston/COS and Variance
  Gamma/Lewis bit for bit; the round trip of the quotes is exact.
- **Consequences:** compat FinancialMonteCarlo 0.10.2, 0.11. The methods are constructors of FinancialMonteCarlo's types on
  FinancialCalibrator's `MarketData` (no type piracy). A surface has no dates: they are `maturityDates` when given (an exact
  round trip), otherwise `refDate` plus the maturities in days of 365 (informational; the DAX dates on 30/360 come back
  shifted). The surface copies the maturities and strikes of `mkt` (FinancialMonteCarlo keeps the arrays it is given). Prices that cannot be inverted (a numerical price below the intrinsic
  value) throw, as `blsimpv` does: the model volatilities of a calibration are `CalibratedData.ModelVolatility`.
- **Status:** replaced by D-038: the surface is an argument of `calibrate`, the conversions are gone

## D-019 (2026-12-17, rcalxrc08/FinancialMonteCarlo.jl#117) `from_params` reads the parameters by name

- **Decision:** with FinancialMonteCarlo 0.12, `get_parameters(model)` is a `NamedTuple`. `Parametrization.from_params`
  takes it as it is and gives the search variables; the default parametrizations read the parameters by name
  (`p -> [log(p.σ), log(p.σ₀), log(p.κ), atanh(p.ρ), log(p.θ)]` for Heston; a mixture's `p.η` and `p.λ`; a shifted
  model's `p.α`, the inner model's parameters being `Base.structdiff(p, NamedTuple{(:α,)})`). `Parametrization()` flattens
  with `FinancialMonteCarlo.parameter_vector`. `to_params` still gives the flat vector that `set_parameters!` and the
  optimizers take.
- **Why:** the flat vector is the optimizer's concern, so it is built where the optimizer needs it; reading by name does
  not depend on the order of the fields.
- **Consequences:** breaking (0.6.0): a user's `from_params` receives a `NamedTuple` (positional `p[i]` still works on
  scalar fields; `log.(p)` does not). Compat FinancialMonteCarlo 0.12.
- **Status:** active

## D-020 (2026-12-22, rcalxrc08/FinancialMonteCarlo.jl#94) The loss prices on one plan

- **Decision:** `loss_cache` keeps one pricing plan (`calibration_plan`, FinancialMonteCarlo's `init(method, model, und,
  zero_rate)`) instead of a method per maturity. A loss moves it to its parameters once (`with_model`), to the underlying
  and the rate of each maturity (`with_market`) and solves it on the smile. The sizes of a method from a tolerance live in
  the plan, sized at the start and widened by FinancialMonteCarlo's `widen!`. `maturity_method`, `method_covers`,
  `method_union` and the FinancialFFT extension (D-011) are gone.
- **Why:** the maturities of a Lévy model share the characteristic exponent, evaluated nine times on DAX; and the hooks
  of D-011 were the calibrator's knowledge of FinancialFFT's grids, which the plan keeps on their own side. Any package
  that gives its method a plan is faster here with no code of the calibrator.
- **Consequences:** FinancialMonteCarlo 0.12.2, FinancialFFT 0.11.4. The same prices, bit for bit. A method without a plan of
  its own (Monte Carlo, Vibrato, the closed forms) goes through the generic one, `pricer` at every solve. A trial point whose
  tolerance needs more nodes than the method allows is an `Inf` loss, no longer the end of the calibration (Variance
  Gamma on DAX with `CosMethod(1e-4)`); at the start and at the optimum the error is thrown.
- **Status:** active, supersedes the hooks of D-011

## D-021 (2026-12-22, rcalxrc08/FinancialMonteCarlo.jl#94) A calibration is init and solve!, moved by with_market

- **Decision:** `CalibrationProblem` says what to calibrate, `init(problem, optimizer, options; ...)` sets it up,
  `solve!(cache)` runs it, `with_market(cache, [und,] mkt)` moves it to another market and starts from the last solution.
  `calibrate(...)` is `solve!(init(CalibrationProblem(...), ...))`. The functions are CommonSolve's.
- **Why:** the same surface is calibrated again as the market moves, and `calibrate` started from the model every time. The
  names are those of the SciML packages, and the plans of FinancialMonteCarlo use them too. CommonSolve brings the names and
  the contract, not speed: what is faster is what the cache keeps.
- **Consequences:** `with_market` returns a new calibration (the quotes in the loss depend on the market) and leaves the
  first one, whose result keeps its derivatives; only the start is updated by `solve!`. No `reinit!`: it is SciMLBase's, and a
  mutation that dual numbers and Zygote do not go through.
- **Status:** replaced by D-038: the next market is another call of `calibrate`, from `res.model`

## D-022 (2026-12-22, #75) The sensitivities come from the result, in every market input

- **Decision:** `calibrated_parameters(res, x)` differentiates the calibration `res`, which keeps its cache, its solution and
  the memo of D-009. `x = market_inputs(und, mkt)` is one flat vector: the quotes, the spot, a dividend and a zero rate per
  maturity. The conditions stay linear in the inputs (D-010): B = ∂ₓ∇ᵧL at the solution, -Jᵀ for the quotes and
  `market_columns` for the rest. The forms of the quotes alone are deprecated for one release.
- **Why:** the old form took the arguments of `calibrate` again, calibrated again, and nothing checked that they were
  the same; the spot, the dividends and the rates had no derivative. A flat vector is what every AD package takes. A
  dividend per maturity even for a flat yield: the underlying may have a curve, and the layout then depends on nothing
  but the surface (sum the columns for a flat yield).
- **Consequences:** breaking (0.7.0). A result holds its market data and plan (a compact `show`). Every maturity depends on its
  own dividend and rate only, so three directions, the spot, all the dividends, all the rates, give the 1 + 2m
  columns. The strikes are fixed: the spot column is at fixed strikes and fixed quoted volatilities. An `ArgumentError`
  without `polish = true` or with an `Inf` loss: the theorem needs the optimum.
- **Status:** replaced by D-038; the inputs of the implicit function are still the quotes, the spot, a dividend and a rate per maturity

## D-023 (2026-12-22, #75) At the rounding floor the polish takes undamped steps

- **Decision:** where the decrease a step promises is below `sqrt(eps)` of the loss and the step is rejected, the next one
  has `μ = sqrt(eps)`; the polish ends if it is rejected too. In the gradient phase the steps stay undamped, and it ends when
  the promised decrease has not halved.
- **Why:** a calibration started next to its solution reaches the floor after two steps, with `μ` hardly reduced from
  1e-2. The curvatures of Variance Gamma on DAX go from 0.006 to 248, so `μ = 1e-3` left 91% of the gradient in the flattest
  direction, and the polish raised `μ` and stopped: a bump of 1e-5 of a quote moved the parameters 20% more than their
  derivative. A calibration from afar hid it: two of them stop at the same distance from their optima, and the
  difference is right. The promised decrease and not |∇L|: Gauss–Newton steps shrink the error in the norm of JᵀJ, and
  |∇L| may rise on the way.
  The phase also ends at a relative step of `sqrt(eps) / 256` (6e-11): Heston's Gauss–Newton steps shrink by a third only, and
  the last digits cost four Jacobians. `sqrt(eps) / 16` was too early: bumps of 1e-6 were then 5e-3 off.
- **Consequences:** central differences of recalibrated parameters agree with the derivatives to 6e-6 for bumps of 1e-4,
  4e-5 for 1e-5 and 3e-4 for 1e-6 (Heston `CosMethod(1024)` and Variance Gamma `LewisMethod(400, 8001)` on DAX, the worst of
  seven inputs). With a method too coarse for the model they do not agree at any bump (#88). It cannot walk: every step of
  the phase halves the promise.
- **Status:** active, replaces the three rejections of #37

## D-024 (2026-12-23, #75) The polish learns the curvature of the residuals

- **Decision:** the Hessian of a polish step is `JᵀJ + S`, with `S ≈ Σ eᵢ ∇²eᵢ` a symmetric rank one update from the change of
  the Jacobian over the last step, `(J_new - J)ᵀ e_new ≈ S δ` (`residual_curvature`, after Dennis, Gay and Welsch 1981),
  which prices nothing. `S` is left out where `JᵀJ + S` is not positive definite, forgotten where it exceeds `JᵀJ` along the step,
  and reset after a rejected step. Where the undamped step is short (`eps^(1/4)`) and promises less than the rounding floor, the
  steps are undamped from the start instead of after a rejection (D-023). Where it is long and promises less than 1/128 of the
  floor, the polish ends: a flat valley.
- **Why:** the undamped steps of D-023 reach the optimum but converge linearly, with a ratio of 0.18 for Variance Gamma and
  0.37 for Heston on DAX, 7 and 13 Jacobians where 0.6.2 stopped early: whole calibrations 14% slower for Variance Gamma with
  `CosMethod(1e-4)`, 4% for Heston `CosMethod(256)`. The jumps up of Kou vanish on DAX (condition number 1e15): without the rule for
  the valley its polish walked up to 82 Jacobians for 1e-9 of the loss, until a singular solve happened to be rejected.
- **Consequences:** 3 to 5 Jacobians instead of 5 to 14 for Variance Gamma, NIG, Heston and Merton, 17 instead of 22 for Kou,
  and a Newton step at the end of 1e-13 to 2e-11 instead of 2e-12 to 1e-10. The losses are the same to 1e-9. The largest component
  of the gradient at the end is 1e-14 to 1e-12 for the first four models (0.6.2: 1e-13 to 4e-8; one case of Merton rose, 1e-12 to
  3e-11), and 1e-12 to 1e-8 for Kou, larger than that of 0.6.2 from one start of three with `CosMethod(1e-6)` (1e-9 to 1.5e-8).
- **Alternatives:** the exact second derivatives (a Hessian of the residuals costs more than the Jacobians it saves); a frozen
  Jacobian (it converges to another point); polishing before the size check as 0.6.2 (no faster).
- **Status:** active, extends D-023

## D-025 (2026-12-23, #88) A warning when the Hessian of the loss is not that of a minimum

- **Decision:** ImplicitDifferentiation factorizes the Hessian through `CheckedHessianSolver`: its direct solver, after a look at the eigenvalues. One
  below `-sqrt(eps)` times the largest gives a warning, once per calibration, that names the pricing method.
- **Why:** at a calibrated solution such a Hessian is not that of the loss, so the sensitivities are wrong by any factor. #88: NIG with
  `CosMethod(256)`, eigenvalues -0.53, 0.64 and 27.7, the derivatives off by about 100% in silence. The cause was in FinancialFFT (0.11.5 has
  exact second derivatives), but another method, or two reverse modes on floats, can do the same.
- **Consequences:** no cost (p × p, a few parameters). It does not say that the derivatives are accurate: a coarse method with exact derivatives of its
  own prices passes. The docs say how to check that.
- **Alternatives:** an error (a flat direction next to rounding would stop calibrations that work); a comparison with a finer method at every
  call (a second pricing method to choose, left to the user).
- **Status:** active

## D-026 (2026-12-24) The benchmarks run with AirspeedVelocity.jl

- **Decision:** `benchmark/benchmarks.jl` defines `SUITE`, and AirspeedVelocity.jl's GitHub action compares it with the default branch on every
  pull request, in one comment. The same layout and the same workflow file in every package of the author. The scripts whose numbers are in the
  docs or in the references stay in `benchmark/`, run by hand.
- **Why:** the packages had five runners of their own, and this one timed nothing on a pull request. An established library replaces them (the author's choice, 2026-12-24).
- **Consequences:** `bench/` and `docs/benchmarks.jl` are now `benchmark/`, with the comparison of the backends in `benchmark/backends/`, whose environment has CUDA and Enzyme; each version is measured once, in one process, on a shared runner, so a ratio beyond 20% is measured again in
  alternating processes before it is believed (rcalxrc08/FinancialFFT.jl#162). No timings on the pushes to the default branch.
- **Alternatives:** a package of the author with alternating processes (one more repository); identical scripts copied in every package.
- **Status:** active

## D-027 (2026-12-24, #98) The loss decides what cannot be priced in the arithmetic that failed

- **Decision:** `priceable` evaluates the errors of dual numbers again on dual numbers with zero partials. A numerical failure on plain floats (a plain loss,
  Enzyme, the forward pass of the `rrule` and of the Mooncake rule) is `Inf` without a second evaluation. On a `NaN` the plain values decide, as
  in #42: the arithmetic of a number type broke down.
- **Why:** #42 repeated the evaluation in plain floats, which round differently from dual numbers. The lowest price of a deep out-of-the-money quote is at the
  rounding of the spot: there it could be zero with dual numbers (and pass `> 0`, since ForwardDiff 1 orders ties by the partials) and positive in floats, and the
  failure was thrown as one of the derivatives. `calibrate` stopped with a `DomainError` (Heston, `Float32`, 1929 quotes, in the benchmark of 2026-12-24); 27 of
  4000 random points in `Float32`, and a few with Zygote and Mooncake, whose forward passes round in their own way too.
- **Consequences:** a failure of the derivatives alone still propagates (#42). A price that is not positive because a backend computes wrong values, and not
  a `NaN`, is `Inf`: the comparison with ForwardDiff in the tests has to catch it.
- **Alternatives:** a margin of a few `eps(S0)` on the plain prices (one failing point had a lowest plain price of 5610 `eps(S0)`); prices clamped above
  zero (a volatility of a price that is noise); zero partials for a `NaN` too (a number type that breaks down would pass as `Inf`, the case of #42).
- **Status:** active, refines the check of #42

## D-028 (2026-12-27, rcalxrc08/FinancialFFT.jl#185) The plan of the search does not keep the sizes of discarded points, and a search is repeated only where the loss changed

- **Decision:** two changes to the methods sized from a tolerance (D-011, #55). (1) An optimizer without derivatives (`Optim.ZerothOrderOptimizer`) prices a point that the
  sizes chosen so far give an `Inf` loss with a plan of its own; the plan of the search grows only where the point beats the best one so far. (2) Where the sizes grow at the
  optimum, the first stage runs again only if the loss there changed by more than its own `g_abstol`; else only the polish follows, up to `MAX_POLISHES` times.
- **Why:** Nelder–Mead tries extreme points and discards them, but a plan only grows: NIG on DAX with `CosMethod(1e-6)` carried 10529 terms to the end, where its optimum needs 1340. Its first stage
  then ran again from an optimum whose loss had not moved (1.8e-11). It took 118 losses with FinancialFFT 0.11.5, and 260 with 0.11.10, whose shorter ranges cannot price a vertex that the longer ones did.
- **Measured** (2026-12-27, DAX, FinancialFFT 0.11.10, `Float64`, 5 or 8 starts, counts and no timings): six models with `CosMethod(ε)`, `LewisMethod(ε)`, `CarrMadanMethod(ε)` and
  `ControlVariate(LewisMethod(ε))` where run, `NelderMead()`, `LBFGS()` and the default. Fewer losses in total in all 55 combinations, fewer terms in 54. NIG with `NelderMead()` and `CosMethod(1e-6)`: 260 to 111 losses
  and 2.54 to 0.14 million terms from the default start.
- **The exception:** Kou with `CarrMadanMethod(1e-4)` and `NelderMead()` takes 12 times the nodes. Its FFTs grow without end towards the optimum of Kou, where few exponential moments are left. The calibration used to
  stop on the way, 0.24% above the best loss, and stops now at 0.04%. Use `CosMethod(ε)` for Kou.
- **Not with derivatives:** the points of a line search are compared with each other. Priced with sizes of their own, LBFGS took up to 3 times the losses on Kou (1192 to 3402 over 8 starts).
- **The restart of Kou stays** (FinancialFFT#101): there the loss changes. Its optimum is in a flat valley, along which every polish moves to parameters that need more terms: with the polishes counted in `MAX_RESIZES`, three of 8 starts ended
  up to 4e-6 (relative) above the best loss, with sizes that nobody had checked. Hence a bound of their own.
- **Alternatives:** no growth where the sizes of the point itself give `Inf` too (Variance Gamma from 123 to 269 losses); the sizes of the optimum alone at a restart (the same).
- **Status:** active, refines D-011.

## D-029 (2026-12-27) The polish tries the undamped step once from a point

- **Decision:** `levenberg_marquardt_and_errors` remembers (`refused`) that the undamped Gauss–Newton step was rejected at the current point, and ends where a rejected step promises less than the
  rounding floor of the loss after that. D-028 is that of #108.
- **Why:** D-023 ended the polish only if the undamped step was the *last* one rejected, with a promise below the floor. In a flat valley the undamped step promises more than the floor, so `μ` grew by 4 until the
  promise was below it, the rule set `μ` back to undamped, and the same three or four steps were priced in turn until the 100 iterations were over. Nothing changed between the turns: `x`, `J` and `S = 0` are the same.
- **Measured** (2026-12-27, DAX, seven models, 40 starts each and 80 for Kou, `CosMethod(1e-4)`, the closed form for the mixture, FinancialFFT 0.11.10, default first stage; counts, no timings): losses at plain
  numbers 18234 to 10192 in `Float32` and 9071 to 6431 in `Float64`; the same dual evaluations and the same loss at the end in all 640 calibrations. The polish went round in the mixture (36 of 40 starts in `Float32`, 32 in `Float64`),
  Kou (43 and 1 of 80) and NIG (2 and 0 of 40); the other models do not change.
- **Rejected:** a limit on the rejections in a row (#37 had one, and D-023 shows why the undamped step is needed after damped ones).
- **Status:** active, refines D-023

## D-030 (2026-12-27) The default first stage stops at the rounding of the loss in the type of the variables

- **Decision:** `first_stage_options` adds to the default options what the type `T` of the variables resolves: `f_reltol = 2048 eps(T)`, and for Nelder–Mead a stop where the simplex is below `sqrt(eps(T))`
  (relative). The line search of the default optimizer ends at an interval of `sqrt(eps(T))`, or after `-log2(eps(T)) / 2` evaluations, the halvings that take it there (12 in `Float32`, 26 in `Float64`). Options and
  optimizers that are passed are used as they are; `LBFGS()` or `NelderMead()` without options get the default ones, so this too.
- **Why:** a `Float32` loss costs less than a `Float64` one, and a calibration took more of them. The rounding of the loss on DAX is 250 to 2000 `eps` (relative) with the Fourier methods, and that of its gradient is above 1e-6: the
  only tolerance of the first stage was out of reach. Black–Scholes had its optimum after 3 losses and took 59; the simplex of the mixture was a few ulps wide after 700 losses and went on to 5200, the iteration limit.
- **Measured** (2026-12-27, DAX, seven models, 40 starts each and 80 for Kou, `CosMethod(1e-4)`, the closed form for the mixture; counts over the whole calibration, no timings, with D-029): `Float32`, evaluations with dual numbers 33648 to 23206, plain ones
  18234 to 10457 (10192 with D-029 alone); more than 1% above the best loss end 26 of 320 calibrations, 30 before. `Float64`: the same loss to 7 digits in all 320; dual evaluations 27954 to 27436 (only the mixture changes), plain ones 9071 to 6431 (the cycles of D-029).
  `NelderMead()` in `Float32`, 8 starts: Kou 36822 to 4235 losses, the mixture 28487 to 5257, no more bad ends; the same counts in `Float64`.
- **Not with it:** Kou in `Float32` still ends more than 1% above the best loss from 19 of 80 starts (3 in `Float64`): the valley is not resolved there. Six of 320 calibrations in `Float32` end at once or later with an `Inf` loss, where a
  deep out-of-the-money price of a Fourier method is zero or below by rounding. A floor of the prices at 16 `eps(S0)` had none, but D-027 rejected such a clamp: left open.
- **With D-028 and rcalxrc08/FinancialFFT.jl#186, #188 too** (the 320 calibrations above): dual evaluations 33648 to 17665 in `Float32` and 27954 to 24881 in `Float64`, where every loss ends within 0.07% of the one before, or below it.
  In `Float32` 35 end more than 1% above the best loss, 30 before. Over 160 starts each of Variance Gamma and NIG 9 of 320 do, 5 before: too few to tell from chance (p = 0.4). Where the last 1% matters, calibrate in `Float64`.
- **Rejected:** `g_tol` scaled by the type (D-012); 10 evaluations of the line search for every type (1% fewer in `Float32`, and up to 2% more in `Float64` for Merton and Kou, with the same end points).
- **Status:** active, refines D-012

## D-031 (2026-12-27) On the device both bounds of the prices are checked before the implied volatilities (#113)

- **Decision:** `maturity_errors` calls `check_prices(prices, S0, flat)`. Its method for `CuArray` prices reduces the distance of every price from the nearer of its bounds, zero and the discounted forward (call) or strike
  (put), and throws a `DomainError` where the smallest is not positive. The host keeps the check of the sign.
- **Why:** `blsimpv` throws a `DomainError` for a price at or above its upper bound, which the loss turns into `Inf`. In a GPU kernel the same throw reaches the host as a `KernelException` without the cause, and `calibrate`
  stopped with it. Kou on DAX, `CosMethod(1e-4)` in `Float32` and `CosMethod(1e-6)` in `Float64`, on an MX150: 5 of 24 calibrations stopped (4 of 24 before D-028 to D-030), none with the check, and the other 19 take the same losses to the same value.
- **Rejected:** `KernelException` as a numerical failure (any bug in a kernel would be one too, #3, and CUDA prints a report for each); a second reduction for the upper bound (a second synchronization per loss).
- **Status:** active

## D-032 (2026-12-28) One list of the constants for differentiation (#114)

- **Decision:** `CONSTANTS` (`src/03_loss/constants.jl`) lists every function without a derivative. Each one is marked `@non_differentiable` next to its definition, for Zygote; the extensions of Enzyme and Mooncake define their rules in a
  loop over the list, and what a backend leaves out is named there with the reason. The errors read the cache through functions of the list (`loss_spot`, `loss_plan`, `loss_quotes`, `active_count`, `active_market`), so the whole market is a
  constant for Zygote and Mooncake. Enzyme keeps the three rules it had (`priceable`, `widen_plan!`, `market_at`): it finds the rest constant by itself. As in FinancialFFT (rcalxrc08/FinancialFFT.jl#166).
- **Why:** the three rule systems do not read each other's marks, and seven functions were constants for one or two of them only. Zygote gave every field of the cache a cotangent, one of the size of the market at every maturity, dropped at the end: three
  quarters of the gradient of the mixture's loss.
- **Measured** (DAX, 108 quotes, i7-8550U, Julia 1.13.4, one process per backend, the minimum): the Zygote gradient of the loss from 1103 to 248 μs for the shifted mixture, 990 to 100 for Black-Scholes, 2984 to 1028 for Variance Gamma and 3959 to
  1461 for Heston (`CosMethod`); its Jacobian of `vol_errors` from 121 to 9 ms for the mixture and 351 to 76 for Variance Gamma. Mooncake and Enzyme as before, within the noise.
- **Consequences:** a derivative of `loss` or `vol_errors` with respect to a number of the market is zero or `nothing` with Zygote and Mooncake; it was partial before, since the flat quotes were constants already. ForwardDiff and FiniteDiff
  read no mark and give it. Nothing in the package differentiates them there: `calibrated_parameters` takes the market columns from `market_columns`, on ForwardDiff's numbers.
- **Rejected:** `inactive` rules of Enzyme for the whole list: with rules for the five reads of the cache the gradients of the loss, reverse and forward, take the same time (mixture 126 μs, Black-Scholes 57, Variance Gamma 1055 in reverse mode) and 64 bytes more;
  `ChainRulesCore.@ignore_derivatives` around the reads (a closure that Zygote traces, and nothing for the other two); a cache of values without the market (the quotes are needed for the implied volatilities).
- **Status:** active

## D-033 (2026-12-28) A closed form prices the quotes of all the maturities in one broadcast

- **Decision:** with an `AnalyticMethod` the errors take their prices from `FinancialClosedForms.quote_prices` (`prices_in_loss`): one broadcast over the flat quotes of the cache, each with the zero rate, the dividend yield and the
  maturity of its smile. The other methods price a maturity at a time on the plan (`all_active_prices`), whose grid is of one maturity.
- **Why:** a broadcast per maturity and their concatenation cost more than the prices themselves on nine smiles of eleven quotes: on the device a kernel, its launch and an allocation for each, and for Zygote a pullback each. The rates and the dividends
  were in the cache already, flat, for the implied volatilities.
- **Measured** on the DAX surface (99 quotes in the loss, 9 maturities; i7-8550U and MX150, Julia 1.13.4), before → after: on the device the loss of the mixture takes 576 → 311 μs, its gradient 885 → 349 μs with
  ForwardDiff, 5.3 → 1.1 ms with Zygote, 11.2 → 2.1 ms with Mooncake; on the host 57 → 46 μs, 95 → 65, 227 → 111 and 113 → 123 (Mooncake, slower), Enzyme reverse 126 → 77. Black-Scholes gains on the device as the
  mixture and little on the host. The gradient of the calibrated mixture on the device takes 155 → 173 ms (not explained yet).
- **Consequences:** the prices differ from those of `pricer` by a few ulps. `cache.plan` is not used by the loss of a closed form, but for its method.
- **Rejected:** the same in `pricer` for a surface of FinancialClosedForms (it would integrate the curves and spread them over the quotes at every call); one broadcast for the Fourier methods (their nodes depend on the maturity).
- **Status:** replaced by D-037

## D-034 (2026-12-28) The sensitivities by name, and of any price of the calibrated model

- **Decision:** `sensitivities(res)` gives the derivatives of every calibrated parameter under its name (`s.κ.vols[3]`, `s.κ.spot`), and `sensitivities(f, res)` those of `f(model, und, rate)`, a number such as the price of an exotic, with its `value`
  (#94, the author's choice among three forms). Both have the shape of `split_market_inputs`: `vols` as the surface, `spot`, `dividends`, `rates`.
- **Why:** the same took a flat vector in the right order, a closure, a backend and a position per parameter. The exotic also needs the spot, the dividends and the rates twice, in its own price and through the calibration, which is easy to
  forget: the delta was then that of fixed parameters.
- **How:** `f` is differentiated in the variables of the calibration, the spot and the two curves, `k + 1 + 2m` numbers whatever the quotes, and multiplied by the Jacobian of the variables (`calibrated_variables`). In the variables and not in the
  parameters, so that a parameter fixed by the parametrization is not differentiated.
- **Rejected:** a matrix with labelled axes (a dependency, and the tuples of the mixture have no name of their own); the gradient of the composition (same numbers, one direction per market input through the price: with 61 inputs and an Asian option by Monte Carlo
  0.53 against 0.23 s).
- **Consequences:** `calibrated_parameters`, `market_inputs` and `split_market_inputs` stay for compositions and for the reverse backends. The curves reach `f` as implied curves, also where the market has a flat dividend.
- **Status:** replaced by D-038: a derivative of any function of `calibrate`, by the package of the user

## D-035 (2026-12-28, #97) The result is numbers, and the calibration keeps its own solution

- **Decision:** `CalibratedData` holds the calibrated `model`, its parameters, the loss, the model volatilities and the diagnostics, nothing else. The last solution, its market inputs and the memo of the implicit function are in the calibration that `init` returns
  (`CalibrationCache`; `CalibrationState` is gone), and `sensitivities` and `calibrated_parameters` take that calibration, after its `solve!`. The forms of the quotes alone (deprecated in 0.7, D-022) are removed. The layout of the surfaces is read by the public
  functions of ArraysOfArrays 1.5 (`fused`, `internal_element_ptr`, `innerlengths`), no longer by its fields.
- **Why:** a result kept its market, the plan of the pricing method, the optimizer and a lock: who saved a calibration a day saved all of that, a file of a result held closures, and stage 05 read through five fields. `res.model` is what most code wants next.
- **How:** `solve!` writes the solution into the calibration under its lock and empties the memo, so a second `solve!` is what the next derivatives see. `check_differentiable` tells a calibration that has not run from one that stopped where nothing can be priced
  by the loss it keeps, `NaN` or `Inf`.
- **Rejected:** a type of our own for the ragged vectors, or asking for accessors upstream: ArraysOfArrays 1.5, already the compat floor, has them.
- **Consequences:** breaking (0.8): `res = calibrate(...); sensitivities(res)` becomes `calibration = init(CalibrationProblem(...)); res = solve!(calibration); sensitivities(calibration)`. `calibrate` is for who needs the numbers only.
- **Status:** replaced by D-038; the result is still numbers, `model` and `diagnostics`

## D-036 (2026-12-29, #125) The conditions are linear in the variables too: one Hessian for each solution

- **Decision:** the solver of the implicit function returns H = ∇²ᵧL next to B and g₀ (D-010), and the conditions are g₀ + H (y - y₀) + B (x - x₀) (`linear_conditions`). The memo of the calibration keeps them, with the two backends
  that computed them: `conditions_backend` for the gradient, `implicit_backends.y` for its Jacobian. `sensitivities` solves H J = -B itself (`variables_jacobian`), without ImplicitDifferentiation.
- **Why:** ImplicitDifferentiation takes the derivative of the conditions in y at each call: a Hessian of the loss for each chunk of ForwardDiff's inputs (11 for the 127 inputs of a DAX calibration) and for each gradient of a reverse
  backend. It is the same matrix, at the solution.
- **Time** (idle i7-8550U, Julia 1.13.4, Heston with `CosMethod(1e-6)` on a DAX surface of 99 quotes, the calibration already done, with the partials of rcalxrc08/FinancialFFT.jl#205 too): the gradient of `calibrated_parameters` in the
  market takes 44 to 1.1 ms with ForwardDiff, 3.9 to 0.28 with Mooncake, Zygote and Enzyme in reverse mode, 32 to 0.97 with Enzyme in forward mode. `sensitivities(f, calibration)` of an Asian option by Monte Carlo: 181 to 137 ms with
  ForwardDiff, 151 to 87 with Mooncake, 73 to 32 with Enzyme in reverse mode: what is left is the simulation.
- **Consequences:** no backend of the caller differentiates a pricing in `calibrated_parameters`, so they all cost about the same, compile less, and a second derivative of the same calibration costs a linear system. A value at other inputs
  computes H and B whether they are used or not: a few percent of its calibration. The conditions no longer choose between g₀ and a new gradient (`reuse_gradient`, `dual_variables`: gone).
- **Rejected:** `sensitivities` through the ChainRules rule of the implicit function, one Hessian for each call: right, but the same matrix again for each exotic, and nothing for who differentiates `calibrated_parameters` with ForwardDiff.
- **Status:** one Hessian for each solution: active; the conditions and ImplicitDifferentiation: replaced by D-039

## D-037 (2026-12-30, #129) One pricing path for every method: the surface on the plan

- **Decision:** the errors take their prices from `solve(with_model(plan, new_model), surface)`, whatever the method. The plan is `init(method, model, und, ZeroRate(mktData))`, with the curves of the market; `cache.surface` holds the options of
  the quotes in the loss as a `EuropeanOptionSurface`. `prices_in_loss`, `all_active_prices` and `prices_on`, which chose by the method, are gone, and FinancialClosedForms is no longer a dependency.
- **Why:** the calibrator should not know the methods by name (the author's choice): how the quotes of a surface are priced together belongs to the method. FinancialClosedForms prices a surface in one broadcast (its D-011, #23), FinancialFFT
  a maturity at a time on the grids of the plan, and a new method gains the same without a change here.
- **Consequences:** the flat rate and dividend of each maturity come from the curves of the plan at each loss, once per maturity. `with_market_numbers` gives the plan curves through the numbers of every maturity, so the derivatives in
  the market pass through `with_market`. The sizes from a tolerance are widened on the whole surface (`widen!(plan, surface)`).
- **Cost** (`benchmark/benchmarks.jl`, DAX, idle PC, minimum of 3 alternating rounds of fresh processes, 2026-12-31, against 0.8.0, both with FinancialClosedForms 0.1.12 and FinancialMonteCarlo 0.13.4; Black–Scholes, Merton, Variance Gamma, Heston):
  calibrations 0.92 to 1.00, the loss 1.01 to 1.06, its gradient with ForwardDiff 0.94 to 1.00 and with Mooncake 0.89 to 1.00; a calibration from the solution with the derivatives in every market input 0.63 to 0.88 with ForwardDiff in one chunk and 0.69 to 0.94
  with Zygote (one parameter); with ForwardDiff's default chunk 6.4 to 14 times slower (#136). An earlier run of 2 rounds had the gradient of the loss with Zygote at 0.69 (mixture), 0.73, 0.89 and 0.96 (Heston). With the versions before those Zygote took up to 1.26 on the closed forms. The causes: a branch between two large formulas, which Zygote records without types, a rule of the loss that hid its
  types (`LossPullback`), and the partials of the curves, four arrays for each maturity (rcalxrc08/FinancialClosedForms.jl#27). `pricer` makes some arrays for a surface at each loss, the copies of the strikes and of the flags and the numbers of the maturities spread
  over the quotes: 22 allocations against 15 in 0.8.0 for Black–Scholes, in the same time.
- **Status:** active, replaces D-033

## D-038 (2026-12-30, #129) `calibrate` is one differentiable function of the quotes, the underlying and the rate

- **Decision:** `calibrate(model, und, rate, method, surface, vols, settings)` runs the calibration on the values of its arguments (`calibrate_values`, in the list of constants), and one function carries the
  derivatives, `solution_variables(vols, numbers, calibration)`: the quotes, then the spot and the dividend and rate of each maturity (`curve_numbers`). It has a method for dual
  numbers, a ChainRules rule (Zygote), Enzyme rules in both modes and a Mooncake rule; all apply the implicit function theorem (D-039). The model alone carries derivatives, the diagnostics are plain numbers.
- **Why:** a user differentiates a price through the calibration as through any other function, with no flat vector, no object to keep and no second function (`calibrated_parameters`, `sensitivities`).
- **Two arguments** for the quotes and the other numbers, not one vector: either can be a constant, and Enzyme asks for runtime activity where a constant and a differentiated array are joined in one.
- **Second order** (dual numbers of dual numbers): the linear conditions have first derivatives only, so `newton_variables` runs Newton's iteration on the gradient of the loss from the solution, with the Hessian kept: one
  iteration for each level. ForwardDiff alone.
- **Errors:** a dual strike or maturity, and a solution that cannot be priced, are an `ArgumentError`, not a zero derivative.
- **Status:** active, replaces D-021, D-022 and D-034, and the part of D-035 on the calibration kept by the user

## D-039 (2026-12-31, #129) The derivatives of a solution without ImplicitDifferentiation

- **Decision:** `SolutionDerivatives` holds the factors of the Hessian H of the loss, the Jacobian J of the errors in the variables and the mixed derivatives M in the spot, the dividends and the rates. Every rule of
  `solution_variables` is one of two products: `solution_tangent`, H⁻¹(Jᵀ dvols - M dnumbers), for ForwardDiff and Enzyme's forward mode, and `solution_cotangents`, (J w, -Mᵀ w) with w = H⁻ᵀ dy, for Zygote, Mooncake and Enzyme's reverse
  mode. ImplicitDifferentiation is no dependency any more, and `implicit_backends = (x, y)` of the settings is one `hessian_backend` (its `y`).
- **Why:** since D-036 H and the mixed derivatives are matrices of ours, and the library differentiated a linear function made of them to find them again. Its Enzyme rules needed two workarounds here (the activity of a tuple, and inputs constant at
  run time, ImplicitDifferentiation.jl#247), its ChainRules rule a config of our own for Mooncake, and `x` was a setting without a meaning for the user. The author's choice, 2026-12-31, on the condition that code and performance gain.
- **Only what is asked:** J is computed for a derivative in the quotes, M for one in the other numbers, where the package says so (ForwardDiff by the number type, Enzyme by the activity). Zygote and Mooncake ask for both.
- **Time** (idle i7-8550U, Julia 1.13.4, 99 quotes of the DAX, from the solution, with the library → without): the gradient in the quotes of the first parameter of Black–Scholes 6.0 → 3.1 ms with ForwardDiff, 0.95 → 0.73 with Zygote, 0.78 → 0.57
  with Mooncake, 0.99 → 0.77 with Enzyme in reverse mode; Heston with `CosMethod(1e-6)` 248 → 181, 22.8 → 21.8, 22.8 → 22.0, 26.6 → 25.7. The first calls with ForwardDiff, the quotes and then the spot: 11.9 → 9.2 s and 88 → 72 s.
- **Status:** active, replaces the implicit function of D-010, D-025 (its warning stays, in `solution_hessian`) and D-036

## D-040 (2026-12-31, #137) No second polish next to the sizes checked last

- **Decision:** where the polish moved the variables by less than 1e-6 (`NO_SECOND_POLISH`, relative) and the sizes of the plan grow in the check after it, the errors are computed again at the new sizes and the calibration ends, unless
  the loss changed by more than the tolerance of the first stage (D-028). The polish ends at a relative step of 1e-12, as before.
- **Why:** the sizes chosen at the start are the exact ones, short after a step of 3e-8, larger than the 1.5e-8 below which nothing is checked. They grow by the margin of FinancialFFT (its D-032), which moves the optimum of Heston on DAX by 1e-7, and
  the whole polish ran again to follow it. Every derivative through `calibrate` contains such a calibration (D-038). A growth is still made and priced, so the loss and the volatilities of the result are those of sizes that meet the tolerance.
- **Measured** (DAX, 99 quotes, `CosMethod(1e-6)`), evaluations with dual numbers from the solution, and once more from there: Heston 8 and 8 to 5 and 2, Merton 10 and 11 to 5 and 2, NIG 7 and 4 to 4 and 2, NIG with `LewisMethod(1e-6)` 5 and 2,
  Kou 2 and 2 as before.
- **What stays:** two calibrations that choose their sizes at different starts end with parameters that differ by 1e-7 and losses that differ by up to 1e-8 (relative), within the tolerance of the prices, as before.
- **Rejected:** a polish that ends at a step of 1e-7: the derivatives of Variance Gamma lose the agreement of 1e-9 with the implicit function theorem. A polish that ends
  where the ratio of its last two steps says that less than 1e-12 is left: 2 evaluations of 30 fewer for Variance Gamma, with an error of 4e-9 in its parameters, and none fewer for the others. A margin for the first sizes
  (FinancialFFT.jl#209, closed): as few evaluations, but a plan at its first parameters would no longer have the prices of `pricer`. A start that is
  already a solution skipping the optimizer (one Jacobian first, and the polish alone where its undamped step is short and promises less than the rounding of the loss): the same count of evaluations in `Float64`, where the optimizer stops at once,
  and in `Float32` from half as many to twice as many (Heston 24 to 16, NIG once 16 to 35), for thirty lines and one Jacobian more in every other calibration.
- **Status:** active, refines D-028

## D-041 (2026-12-31) In `Float32` the undamped steps of the polish have a damping of 3e-5, not sqrt(eps)

- **Decision:** `smallest_damping(T) = min(sqrt(eps(T)), 3e-5)`, relative to the diagonal of JᵀJ: 1.5e-8 in `Float64` as before, 3e-5 in `Float32` in place of 3.5e-4.
- **Why:** one evaluation is 1.1 to 2 times faster in `Float32`, but Variance Gamma and NIG took more of them, from nearly every start, and whole calibrations were slower than in `Float64`. The optimizer stops earlier there, at the rounding of the loss, and leaves
  the way along the flat valley to the polish. The flattest curvature of Variance Gamma on DAX is 2.4e-5 of the largest one: with a damping of 3.5e-4 every step left 93% of the error, for 25 steps.
- **Measured** (DAX, evaluations of the errors, plain and with dual numbers, `Float32`): over 16 starts Variance Gamma 897 to 686, NIG 1487 to 1111; over 10 other starts 437 to 397 and 880 to 753, Merton 812 to 870, Kou and Heston as before; the shifted mixture 917
  to 996, with a lower median loss. The end points are as good or better.
- **Rejected:** 1e-5 and 1e-6 (the same for Variance Gamma, more evaluations for NIG and the mixture); 8 eps(T) for both types (`Float64`: Kou 1370 to 1466 evaluations, the mixture 956 to 1222).
- **Status:** active, refines D-023

## D-042 (2026-12-31, #142) The parameters of the default parametrizations are an `SVector`, not a small literal `[...]`

- **Decision:** `to_params` of Merton, Kou, Variance Gamma, NIG and Heston returns an `SVector`. A new dependency, StaticArrays, which FinancialMonteCarlo loads already.
- **Why:** Julia allocates `[a, b, c]` inline and writes its length and the address of its data after the allocation. In reverse mode Enzyme allocates the shadow, shows it to the garbage collector, and allocates again before those two are written
  (EnzymeAD/Enzyme.jl#3698, reported for forward mode, open; 0.13.244, Julia 1.13.5). A collection at that moment reads what the memory held before: the process ended with a segmentation fault or "GC error (probable corruption)" in the
  reverse gradient of an exotic through a Heston calibration, once in four runs of the test suite on aarch64.
- **Checked:** on aarch64, with a thread that collects all the time and random words in the freed memory: 3 processes of 3 crashed with the literal, 0 of 3 with the `SVector` (348 gradients). On x86 the gap is in the generated code too, no crash was seen in 179 gradients.
- **Consequences:** the `rrule` of the loss gives the gradient the type of `zero(params)`: `similar` of an `SVector` is mutable. A parametrization of a user that returns a small literal still has the problem with Enzyme: the docstring says so.
- **Status:** active, until Enzyme#3698 is closed

## D-043 (2027-01-02, FinancialToolbox.jl#152) A model price below its value for a volatility of zero is an `Inf` loss

- **Decision:** FinancialToolbox throws a `DomainError` for such a price, and no longer returns a volatility of 0. On the host the loss turns it into `Inf`, as for a
  price at the upper bound (D-031). On the device `check_prices` of the CUDA extension checks this bound too, in the same reduction, with the same margin of 16 eps.
- **Why:** a volatility of 0 is an error of the method read as one of the model. A throw in the kernel is a `KernelException`, which ends the calibration.
- **Consequences:** none for quotes out of the money, whose lower bound is zero: on the DAX surface (99 quotes, all out of the money) no volatility was 0 at the solutions of Heston,
  Merton and Black–Scholes nor at 15 random points around them. In the money a method that is too coarse for a quote with almost no time value now gives `Inf`.
- **Status:** active

## D-044 (2027-01-02) The benchmark suite: both types, and only what the docs recommend

- **Decision:** the calibration, the loss and its gradient of five models in `Float64` and `Float32`; the shifted mixture, which the suite did not have; the reverse modes on the mixture and on Heston, `Enzyme` included. Gone: the derivatives with ForwardDiff's default chunk,
  which the docs advise against, `NelderMead` but on one model, and the calls of 0.8.
- **Why:** no row was in `Float32`, whose slowdowns were found by hand (#52, #141), and the rows of a model moved together.
- **Status:** active
