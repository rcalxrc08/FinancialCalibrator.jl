# Automatic differentiation: backends, rules, traps

_Read before touching anything on the differentiated path._ (Layer 3 reference: stable facts, loaded only when a stage CONTEXT.md lists it.)

- Monte Carlo prices through FinancialMonteCarlo reseed at every call, so their AD gradient is the pathwise derivative
  on fixed paths: right for smooth payoffs, biased for barriers and binaries (the knock-out is not differentiated).
- Timings (VG/Lewis, 15 quotes, `docs/src/backends.md`): a gradient through `calibrate` costs one calibration and the implicit derivatives, ~8 ms. ForwardDiff through `calibrate` calibrates once for each chunk of
  inputs (all on plain numbers, D-038): a reverse backend for the gradient in many quotes, and keep the default chunk otherwise. Not one chunk for all the inputs:
  since ImplicitDifferentiation 0.9.5 (its #238) a chunk is one batched pushforward of the conditions, and
  DifferentiationInterface's ForwardDiff duals for B tangents cost ~B² and compile for minutes past B ≈ 30 (`Dual.(x,
  tx...)`, a broadcast with one argument per tangent: 100 tangents 77 ms and 234 s to compile, 12 tangents 7 μs;
  DI 0.7.22, 2026-12-10). On the DAX mixture with 99 quotes in one chunk: 88 ms, against 7.5 ms. Reported as
  DifferentiationInterface#1102 (and a batch cap asked on ImplicitDifferentiation#238): recheck with their new releases.
  First calls after a
  calibration are compilation (ForwardDiff 14 s, Zygote 29 s, Mooncake 30 s, Enzyme 80-90 s; Mooncake as inner `x` is
  reverse over forward through the pricer: ~140 s, 4x slower at run time). On the MX150 the device is launch-bound on
  DAX (a loss 7-9 ms whatever the precision): Float32 pays only on large smiles (2000 strikes, Cos 4096: 6.7 ms vs 14 ms). Benchmark each backend in a fresh process: in one process later cases reuse compiled code.
- Enzyme through `calibrate` (#20, #21, #129): `ext/FinancialCalibratorEnzymeExt.jl` (weak dep EnzymeCore) gives `solution_variables` forward, augmented primal and
  reverse rules that build the implicit function as plain Julia code and delegate to ImplicitDifferentiation's own
  Enzyme rules with `Const(implicit)`, keeping only `y` of `(y, z)`, and with the return activity of `(y, z)`, not that of
  `y` (`implicit_activity`: ImplicitDifferentiation ≥ 0.9.5 builds its returns from that activity's type, #235; passing
  the activity of `y` failed with `Cannot convert Tuple{...} to Vector`). Enzyme must never trace the construction: even
  marked `inactive`, the struct went on its tape (a tape type mismatch on the host, an LLVM assertion in
  `createCacheForScope` on GPU quotes). Those rules check the type of the shadow against the result, so the solver must
  be inferred: `levenberg_marquardt` prepares its Jacobian once and writes the trial point into a copy of `x` (an
  unprepared `DI.jacobian` picks ForwardDiff's chunk at run time, which made everything `Any`); test "Inferred" of `test/core.jl`, no type assertion there. Tested in `test/models_methods.jl` and `test/gpu.jl`
  (reverse on the device compiles for about 18 minutes, then 2.3 s on BS/Cos DAX).
- **Runtime activity and constant inputs** (2026-12-29, ImplicitDifferentiation 0.9.5, Enzyme 0.13.242): with `set_runtime_activity` an input that is constant only at run time comes to a rule with itself as its shadow. The
  rules of ImplicitDifferentiation do not check for it (JuliaDecisionFocusedLearning/ImplicitDifferentiation.jl#247), so 0.7 had a wrong derivative in forward mode, without an error, and in reverse
  mode the adjoint was added to the array of the caller (20 on the spot of the DAX). The extension checks (`constant_market`) before it calls them; `test/models_methods.jl` has the case in both modes.
- Enzyme as an inner backend of the implicit function (`conditions_backend`, `implicit_backends.x`/`.y`, #41 group 2):
  next to ForwardDiff it needs no runtime activity since FinancialToolbox 0.8.7 (rcalxrc08/FinancialToolbox.jl#108: no
  identity call returns the constant strikes into the tuple of a broadcast of duals) and #61. Since D-036 the conditions are a line in `x` and `y`: as `x` a backend differentiates
  one matrix-vector product, and the roles of `y` and of the conditions meet only once, in the Hessian that the solver keeps. With Enzyme's forward mode for the conditions that Hessian was wrong on a closed form
  (0.75825 for 0.76007 on Black–Scholes, on the machines where the compiler does not inline `primal_value`): rcalxrc08/FinancialToolbox.jl#140. Checked 2026-12-12 on the mixture (`x`, `y`, conditions) and Black–Scholes/Cos (conditions, tested).
  VG/Lewis and Heston/Cos fail to compile in all three roles: `IllegalTypeAnalysisException` in Base's complex `sqrt`
  and `ssqs` (complex division) of duals, whose `ldexp` ForwardDiff differentiates as `exp2(k)` with a run-time `k`;
  Enzyme alone fails on `x * exp2(exponent(x))` (EnzymeAD/Enzyme.jl#4193). A dual `ldexp` that scales the partials with
  `ldexp` compiles (an upstream ForwardDiff change, not proposed yet); a `sqrt_mod` of complex duals in FinancialFFT
  only moved the failure to `ssqs` (dropped). With `strictAliasing!(false)`, Heston as `y` asks for runtime activity in
  ForwardDiff's `GradientConfig` (the mixture does not). Enzyme over Enzyme stops at EnzymeAD/Enzyme.jl#4005. As
  `conditions_backend`, DI returns Enzyme forward's `TupleArray` (JuliaDiff/DifferentiationInterface.jl#754, by design):
  `loss_gradient` converts it to the asserted `Vector`.
- Run-time dispatch in the sensitivities (#103): `fixed_chunk_backend` returns one of two backends, so what depends on it is a function of its
  own (`gradient_as`, `implicit_function`), inferred for each. A dispatch looks up a tuple type in Julia's global table, at a cost that depends on every type
  loaded in the session: the same calls took 1.33 to 1.50 ms in different sessions (Black–Scholes on DAX, 2026-12-26). What is left is in ForwardDiff's outer
  Jacobian, whose chunk the caller chooses.
- Benchmark of every combination, 2026-11-20 (`benchmark/backends/`, results in `benchmark/backends/results/2026-11-20.txt`, tables in
  `docs/src/backends.md` "Which backend"): inside, Enzyme forward is the fastest (up to a third less than ForwardDiff on
  Lewis/Cos), reverse modes build the `quote_errors` Jacobian per quote (100-300x slower); outside, Zygote and Enzyme reverse
  tie with ForwardDiff on 99 quotes, ForwardDiff for the full Jacobian; the device pays from ~1000 quotes, Float32 only on
  the device (on the host slower than Float64). 43 failing combinations and one silently wrong gradient (Enzyme reverse,
  Heston loss in Float32, relative error 1) are explained in #41. The current numbers are those of the last run in `benchmark/CONTEXT.md`: since
  2026-12-12 ForwardDiff ties with Enzyme forward inside, and `Float32` pays on the host.
- **Branches on the differentiated path** (#39, relaxed by D-006): allowed since Zygote 0.7.19, which fixed their
  penalty (below); what follows is the history and the select forms that remain the better choice where a select is used.
  Before: no `if`/ternary on a flag or a value in the pricing and loss code. Use
  selects (`ifelse`, `Bool * x`, which has a strong zero, `call_put_sign` weights, `max`/`min`); validations that throw
  are named functions marked `ChainRulesCore.@non_differentiable` and called directly (`check_shift`, `α < 1` of the
  shifted mixture; `check_prices`; `check_surface_size`, the `size(vols)` checks), with the throw out of line (#43): an
  `@ignore_derivatives` block is a closure whose captures Zygote traces, ~11 μs each (FinancialMonteCarlo#80, #85).
  The flat quotes of the market reach the loss through `quoted_volatilities`,
  also `@non_differentiable` (the implicit function has the derivatives in the quotes in closed form): otherwise Zygote projects
  a cotangent onto the `VectorOfVectors`, which on the device is an ArraysOfArrays kernel with a type argument that
  CUDA refuses (`test/gpu.jl`, Zygote gradient of the closed form, 2026-12-09).
  Since 2026-12-28 (#114, D-032) one list says what is a constant for Zygote, Enzyme and Mooncake (`src/03_loss/constants.jl`), and the errors read the cache through functions
  of that list: `cache.field` on the differentiated path costs Zygote a cotangent of the whole cache at every read. ForwardDiff and FiniteDiff do not read the marks.
  Measured 2026-11-22 (DAX, shifted mixture of 3, `AnalyticMethod`, Zygote gradient of `sum(abs2, quote_errors)`,
  minimum, fresh processes interleaved): 1838 / 2211 μs with the blocks, 1504 / 1616 μs without; value and
  ForwardDiff unchanged. Enzyme and Mooncake are indifferent to the pattern (FinancialMonteCarlo#85). Which backends differentiate `quote_errors` and `loss` (checked 2026-11-19, DAX, mixture with
  `AnalyticMethod` and VG with Lewis, against ForwardDiff, one process each): every backend both. Heston/Cos fails
  with Enzyme as `autodiff` of `calibrate` (#41, group 1; fixed by FinancialFFT 0.6.3, tested in `test/models_methods.jl`
  since 2026-12-08). Zygote and Mooncake
  cannot differentiate a `catch` (Zygote "pop_exception" where it runs, Mooncake rejects the `try` in reverse mode), so
  `loss(::Type{R}, ...)` has rules that run the `try` themselves around the reverse pass of `loss_value` (the loss
  without it), `Inf` with a zero gradient on a `numerical_failure` (#40, fixed 2026-11-20): a ChainRules `rrule` with a
  `RuleConfig` (`rrule_via_ad`) for Zygote, and a Mooncake `rrule!!` in the extension (`@from_rrule` passes no config)
  around a rule of `loss_value` taken from a pool per signature (#41, 2026-12-08): `build_rrule` caches the code but
  returns a copy whose inner `LazyDerivedRule`s start unbuilt and whose stacks start empty, so a rule built at every call
  compiled its inner rules again each time (opaque closures, 60% of the Mooncake gradient of the Heston/Cos loss). A rule
  is taken out of the pool for a call and given back once its pullback has run (not reentrant while a pullback is
  pending, not shared between threads), never after a forward pass that threw. Mooncake loss gradient on DAX, before →
  after (bench, this branch, a loaded 4-core container): SLNM 101 → 57 μs, VG/Lewis 37 → 18 ms, Heston/Cos 32 → 10 ms
  (on master, unloaded: VG 48 → 12 ms, Heston 63.6 → 10.2 ms). The zero gradient is `zero(params)`: a
  `ZeroTangent` reaches DifferentiationInterface as `nothing`. Tested as `autodiff` of `calibrate` with `LBFGS()` on
  DAX in `test/models_methods.jl`. Mooncake forward mode (`AutoMooncakeForward`, probed 2026-12-08, Mooncake 0.5.74, host): `loss`
  fails (`:the_exception` is not supported in forward mode, the `try`), `quote_errors` is exact but 2.5-4x slower than
  ForwardDiff (SLNM, VG/Lewis, Heston/Cos on DAX, #41): not supported for now; `calibrate` would get it
  from ImplicitDifferentiation#239. A numerical failure is `Inf` only where the values cannot be priced either
  (`priceable`, #42, in the number type that failed, #98): a failure of the derivatives alone propagates instead of passing as a zero gradient. `loss` runs
  that check after its `try`, not in the `catch`: arguments live into the `catch` made Enzyme ask for runtime activity
  (Heston/Cos Float32, both modes); the dual numbers lose their partials through FinancialToolbox's
  `PrimalValues.innermost_value` (every dual type and nesting, FinancialToolbox ≥ 0.8.9; the ForwardDiff extension
  that defined `primal_value` here is gone). Under Enzyme `priceable` has forward and reverse rules that call it through
  `Base.invokelatest` (#41 group 7, 2026-12-08): Enzyme compiles an `inactive` call, and the body of a rule, into its own
  module, where `sqrt`/`inv` of a `ComplexF32` return wrong values (EnzymeAD/Enzyme.jl#4108, values too: a probe saw
  `sqrt(0.5f0 + 0.1f0im)` as `0 + 40002im` inside an inactive call). There `priceable` said "cannot be priced" (prices
  `NaN`) at parameters that can be, and `loss` returned `Inf` with a zero gradient, silently (relative error 1 in the
  bench). The dynamic call runs Julia's own compiled code: `priceable` is `true`, and `loss` throws the `DomainError` of
  the derivatives, as #42 intends (bench `heston host32 A EnzymeF/EnzymeR`: `FAIL DomainError` instead of `err 1e+00`).
  Enzyme 0.13.222 fixed #4108 (2026-12-18): `priceable` is plain `inactive` again, the compat floor is 0.13.222, and the
  Float32 gradients match ForwardDiff within 5e-4 (reverse) and 6e-5 (forward) on DAX (test "Enzyme on Heston / Cos (#41)"). Zygote on `quote_errors` needed `analytic_prices` without `.=` into `similar`: one allocating broadcast through the
  isbits callable `PriceAs{PT}`, a closure over `PT` is not isbits and a GPU broadcast refuses it. On the device Zygote (0.7.18) differentiates the
  fields of a broadcast callable by rebuilding it with dual numbers: only fields typed by a bare, unbounded type parameter
  can hold them (`LognormalMixtureKernel` has one per field, its tuples included, and an outer constructor sets `N`), and
  `PriceAs` converts to `promote_type(PT, typeof(price))`, since `convert(PT, dual)` made the broadcast `Union{}` (#41
  group 4; before, the gradient was `nothing` with a warning). Mooncake refuses a callable with state on the device: the
  closed form there goes through a rule (`FinancialClosedFormsCUDAMooncakeExt`, in FinancialClosedForms since D-013) that differentiates `stateless_prices`,
  the same prices with a field-less `MixturePrice{PT, N}` and the numbers of the kernel as broadcast arguments; device
  gradients match ForwardDiff on the host to 1e-14 (#41 group 3c). Not the default for every backend: Zygote's device
  broadcast infers its duals for at most 10 arguments (`Zygote.dualize`, 0.7.18), and a mixture of N components takes
  2N + 6. Since Mooncake 0.5.74 (the compat floor) the Mooncake Jacobian of `quote_errors` on the device works: before, its output check
  refused a `CuArray` (`ValueAndPullbackReturnTypeError` on the stream pointer of the array's memory,
  chalk-lab/Mooncake.jl#1485, #41 group 3d); and Mooncake differentiates `reduce(vcat, ...)` of `CuArray`s itself (the kernel
  launch of `_typed_vcat!` bitcast a `CuPtr`, chalk-lab/Mooncake.jl#1484). The extension's own rule for it, written
  as the workaround and once faster than Mooncake's (15% and 5% on the host, 2026-11-29), was removed on 2026-12-19:
  Mooncake's is now as fast (shifted mixture's loss gradient 0.97, Jacobian 0.99, NIG Lewis gradient 1.01, minima of
  three alternating processes) and the GPU checks pass with it (MX150); the Fourier methods on the device match ForwardDiff
  (vg, heston: 4e-15, 5e-15, #41 group 3b). `loss_cache` is a
  zero-derivative function there (it depends on neither the parameters nor the differentiated quotes): built inside the
  differentiated loss on the device, it copies the vega mask to the host, whose CUDA copy has a `try` Mooncake rejects. ForwardDiff and
  Enzyme go through the `try` itself, Enzyme without runtime activity since FinancialMonteCarlo 0.9 (isbits `SVector` curves, FinancialMonteCarlo#79;
  with 0.8 any model built from active parameters on the `UnderlyingVec` of `adapter` needed `set_runtime_activity`). A
  closure annotated `Const` that captures the loss cache still makes Enzyme ask for runtime activity, on any underlying:
  pass model, market data and cache as `Const` arguments. Table in `docs/src/backends.md`. Zygote on `quote_errors` is
  correct but slow: with FinancialMonteCarlo 0.9 mixture 1.6 ms vs ForwardDiff 0.11 ms, BS/Lewis 16 vs 2.7 ms (0.8:
  7.7 ms on the mixture, of which `with_parameters` ~0.2 ms and the dividend-curve `integral` ~0.45 ms per maturity;
  0.9 gives both reverse rules, FinancialMonteCarlo#80: 11-19 μs and 4 μs). What remains on the mixture is mostly the
  constructors' `@ignore_derivatives` closures (~11 μs each under Zygote 0.7.18, ~2.5 μs under 0.7.19, FinancialMonteCarlo#80,
  #85) and this package's
  pricing; with Lewis it is FinancialFFT's pricer. FinancialMonteCarlo's simulations are not for Zygote but its structs
  (models, curves, `with_parameters`) must be. The branch stacks on that path (`Core._typeof_captured_variable`,
  which Zygote has a rule for only in forward mode, FluxML/Zygote.jl#1753, 33-57 of them; `Adapt.adapt_structure`;
  FinancialFFT's `pricer`) cost only 3-16% of it. Zygote upstream, filed 2026-11-19 (Zygote 0.7.18): #1751 `oftype`
  pullback not inferred (our `promote`; fixed in 0.7.20, 2026-11-23), #1752 `gradient`/`pullback` compiled for `f::Function` (4.4 μs ->
  57 ns specialized, the size-dependent slowdowns), #1753, #1754 branch-only stacks: #1752-#1754 fixed in Zygote 0.7.19
  (2026-11-22). Re-measured on 0.7.19 (fresh processes, the same toy kernel): ternary 18-21 → 2.8-2.9 μs, `Bool *`
  4.5-4.6 → 3.2-3.4 μs, `ifelse` on the flag 13.5-13.8 → 12.6 μs; two nested branches 30-43 → 5.4-5.7 μs against
  5.1-5.2 μs for nested `ifelse`. The Zygote penalty of branches is gone from 0.7.19 on (D-003). Measured 2026-11-19 (i7-8550U, Julia 1.13.4, DifferentiationInterface 0.7.22, one
  process per case, gradient in ns, ternary on `isCall` vs `Bool *`): toy kernel `exp(-rT) (F - κ)` Zygote 48100 vs
  6675 (7x), Mooncake 0.5.71 110 vs 106, Enzyme 0.13.221 (reverse) 66 vs 62; the mixture kernel (3 components, one
  option, from a vector) Zygote 43000 vs 42200, Mooncake 432 vs 421, Enzyme 797 vs 750. Mooncake and Enzyme compile the
  branch to straight code (differences within noise); Zygote stores the branch decisions in `Vector{Any}` stacks, so its
  pullback is not inferred (scalar toy with non-constant arguments: 6.9 μs and 52 allocations with the ternary, 22 ns
  with `Bool *` or `ifelse`; FluxML/Zygote.jl#1736 typed the stacks of loops but kept `Vector{Any}` for branch-only
  code on purpose). Benchmark Zygote with interpolated arguments and no splatting: literal arguments constant-fold the
  whole gradient (2.6 ns), and `@btime gradient($f, $(args)...)` splats at run time (`jl_f__apply_iterate`, boxed
  Float64s, microseconds that are the harness's). Gradients identical for calls and puts.
- **Enzyme and functions that return their argument** (#41, 2026-12-08). The flat quotes went through `flat_quotes`,
  the identity on a flat vector (#25). Enzyme compiled it as a call (`@inline` did not change that) that returns the
  quotes, and when those are the constant data of the market (then the default of a keyword, in a closure over globals,
  as in `benchmark/backends/` or a script) it could not prove the returned memory inactive: the `quote_errors` Jacobian on Lewis and
  Cos asked for runtime activity in both modes (the closed form, and every loss gradient, were fine). `quote_errors`
  and `half_squared_errors` now dispatch on the layout instead (D-016). Tested with module-level `const` data in
  `test/models_methods.jl`: the locals of a testset do not show it.
- **Zygote and keyword arguments** (#41, 2026-12-08). Zygote differentiates the lowering of a keyword call. A keyword
  typed by a `UnionAll` (`vols::AbstractMatrix{<:Number}`, the keyword of the former `vol_errors` before #25) builds the type at
  run time, a call with `DataType` arguments whose pullback Zygote generates again at every call (`_pullback_generator`,
  IRTools reflection): 60% of the Zygote gradient of the mixture's loss. A toy `f(x; v::AbstractVector{<:Number} = x)`:
  318 μs per gradient, `v::AbstractVector` 4.8 μs, positional `f(x, v)` 1 μs. The package differentiates
  `quote_errors(params, model, cache, vols)`, positional (up to 0.8 `vol_errors` was a keyword front end of it). No
  keyword on the differentiated path, and no `UnionAll`-typed keyword anywhere a backend may differentiate. With #54
  (the ChainRules rule of `half_squared_errors` for `AnalyticMethod{SerialMode}` sent Zygote to the broadcast form,
  `rrule_via_ad` on `half_squared_errors(nothing, ...)`), the Zygote loss gradient of the mixture went 1.66 → 0.93 ms on
  this branch (2.07 → 1.37 ms on master, where the keyword was the `UnionAll` one). Since #61 (D-017) every backend
  takes the broadcast form, and the rule is gone.
- **Zygote: one uninferred pullback makes the whole gradient dynamic.** Besides branches, two constructs did it in the
  mixture kernel (#39): `sum(map(closure, w, σ))` over tuples (7.5 μs vs 0.9 μs unrolled, pullback not inferred with the kernel's closure over
  `F`, `κ` and `blkprice`; a minimal tuple `map` is inferred, so the cause is not pinned down)
  and `oftype(x, y)` (Base's `oftype` is `y isa typeof(x) ? y : convert(...)`, a branch: FluxML/Zygote.jl#1751,
  fixed in Zygote 0.7.20: `oftype` can come back when that is the floor). The kernel now sums with the `@generated` `mixture_price` (nested `muladd`s, any arity) and ends
  with `ifelse(positive, promote(mixture, linear)...)`: Zygote gradient 18.2 μs -> 0.55 μs on a copy of the kernel,
  Mooncake ~0.75 μs and Enzyme ~1.05 μs either way. The real kernel built from the parameters inside the gradient (as
  `pricer` does), fresh process per arity: value / Zygote gradient 87/120, 179/262, 265/369, 345/462 ns for 1-4
  components (1.4x). With the kernel struct itself as the argument of `Zygote.gradient`, 2 and 4 components take
  2.5-3.3 μs (19 allocations, Zygote's accumulation of the tuple fields of a struct argument; odd arities are fast); no
  calibration differentiates that way.
  Also not inferred: an `if` on a compile-time constant (`Val`): Zygote transforms the untyped lowered code, so dispatch,
  not `if`, to choose code. A module-qualified call inside the differentiated function (`FC.mixture_price(...)` in a
  closure) makes Zygote differentiate `getproperty(::Module, ::Symbol)`, uninferred: 4.4 μs vs 0.36 μs (a benchmark
  artifact, the package calls its functions unqualified). Indexing a `Vector` (`x[i]`) costs a dense zero array per access in the pullback
  (~20 μs for 8 accesses): pass scalars, tuples or structs to differentiated kernels. Check with
  `Base.return_types(Zygote.pullback, Tuple{typeof(f), ...})`: no `Any` inside. Scripts were in the session scratchpad.
- **Through `calibrate`** (#129, D-038, 2026-12-30; Julia 1.13.4, Zygote 0.7.25, Mooncake 0.5.83, Enzyme 0.13.243). Every package meets two functions: `calibrate_values`, a constant, and `solution_variables`, which has a
  rule for each. The calibration that the first returns is an argument of the second, a constant too (`inactive_type`, `NoTangent`). The rules of Enzyme join the quotes and the other numbers inside, on plain arrays, and apply
  those of ImplicitDifferentiation to the joined vector with shadows of their own; a constant argument, or one that is constant at run time (`constant_market`), gets none. The Zygote and the Mooncake rule share
  `solution_and_pullback`. `curve_numbers` is a comprehension that converts each entry: Zygote rejects the mutation of a typed one.
  The diagnostics of the result are constants beside the active model, which Enzyme refuses in the result of a function that is not inlined (a call from a script with global variables; aarch64): `volatilities_beside` has a rule with zeros
  as the shadow of the volatilities. The tuple is built field by field from the `Calibration`: a `merge` starts from the constant tuple and is refused too. Test "Enzyme from a script".
