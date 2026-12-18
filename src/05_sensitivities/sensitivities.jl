# Calibrated parameters as a differentiable function of the quoted volatilities. The optimizer is not differentiated:
# at its solution x* the gradient of the loss vanishes, ∇ₓL(x*, v) = 0, and by the implicit function theorem
# ∂x*/∂v = -(∂ₓ∇ₓL)⁻¹ ∂ᵥ∇ₓL, from derivatives at x* only. ImplicitDifferentiation builds the rules from the solver and
# those conditions: a method for ForwardDiff duals, a ChainRules rrule (Zygote) and Enzyme rules; the extension for
# Mooncake adds a Mooncake rule on top of the ChainRules one.
struct CalibrationSolver{M, P, D, C, O, S, Z, A, B, G, V, X, Q}
    model::M
    method::P
    mktData::D
    cache::C
    opt_method::O
    opt_options::S
    parametrization::Z
    autodiff::A
    polish_backend::B
    conditions_backend::G
    # The last quotes, their solution and its byproduct (#48): ForwardDiff differentiates the implicit function in
    # chunks, one call per chunk, each with the same values, and every call would run the whole calibration again (2.9x
    # at 45 quotes). The solver lives as long as the implicit function, one calibrated_parameters call; the AD back-ends
    # treat it as a constant (Enzyme: Const, Mooncake: zero derivative of implicit_calibration, Zygote: inside the
    # rrule). Typed by the quotes of mktData, the variables of the start and the byproduct, so that the solver stays type
    # stable (Enzyme needs it). A vector of at most one entry, not a Ref of a Union with Nothing: there V, X and Q were
    # unbound parameters of the constructor for Julia 1.10 (Aqua).
    memo::Vector{Tuple{V, X, Q}}
end

# The byproduct of the solver (#49): the errors are σ_model(x) - vols[positions], linear in the quotes, so with J₀ the
# Jacobian of the errors in the variables at the solution, ∂ᵥ∇ₓL = -J₀ᵀ S exactly (S the selection of the quotes in the
# loss). The conditions use it to have a part linear in the quotes (see CalibrationConditions). g₀ = ∇ₓL(y₀, v₀) by
# the backend of the conditions, the value they would compute at the solution. Jt is a Matrix on the host and an array
# of the device with quotes on the device (#50), where its product with the quotes is reduced to host numbers
# (quotes_term).
struct LinearQuotes{V, X, M, P}
    v0::V
    y0::X
    Jt::M
    g0::X
    positions::P
end

function (s::CalibrationSolver{M, P, D, C, O, S, Z, A, B, G, V, X, Q})(vols::AbstractVector{<:Real}) where {M, P, D, C, O, S, Z, A, B, G, V, X, Q}
    if !isempty(s.memo)
        last = only(s.memo)
        last[1] == vols && return copy(last[2]), last[3]
    end
    quotes = with_volatilities(s.mktData, vols)
    # the quotes in the loss are those of the cache, chosen on mktData: the same for the solver and the conditions.
    # The polish brings the solution to where the conditions hold.
    x = convert(X, optimal_variables(s.model, s.method, quotes, s.cache, s.opt_method, s.opt_options, s.parametrization; autodiff = s.autodiff, polish = true, polish_backend = s.polish_backend))
    v0 = convert(V, copy(vols))
    z = linear_quotes(Q, s, v0, x)
    empty!(s.memo)
    push!(s.memo, (v0, copy(x), z))
    return x, z
end

function linear_quotes(::Type{Q}, s, v0, x) where {M, Q <: LinearQuotes{<:Any, <:Any, M}}
    to_params = s.parametrization.to_params
    errors(y) = quote_errors(to_params(y), s.model, s.method, s.mktData, s.cache, v0)
    J = DI.jacobian(errors, fixed_chunk_backend(s.polish_backend, s.model, x), x)
    # the same function as the conditions, at the same point: bit for bit what they would compute
    g0 = loss_gradient(s.model, s.method, s.mktData, s.cache, s.parametrization, s.conditions_backend, v0, x)
    return Q(v0, copy(x), convert(M, permutedims(J)), g0, s.cache.flat.positions)
end

struct CalibrationConditions{M, P, D, C, Z, B, F}
    model::M
    method::P
    mktData::D
    cache::C
    parametrization::Z
    backend::B
    # whether ImplicitDifferentiation differentiates the variables with dual numbers (ForwardDiff): then a call with the
    # plain solution is never the derivative in x, whatever the quotes (see reuse_gradient)
    dual_variables::Val{F}
end

# ∇ₓL(x, v) for L = ½‖vol_errors‖², in the variables x of the parametrization, by the backend of the conditions
# (ImplicitDifferentiation differentiates it again, with its own backends: nested differentiation)
conditions_gradient(c, vols, x) = loss_gradient(c.model, c.method, c.mktData, c.cache, c.parametrization, c.backend, vols, x)
# ∇ₓL with the ForwardDiff chunk fixed by the number of parameters (fixed_chunk_backend): without it the chunk comes from
# length(x) at run time and the conditions were not inferred (`Any`). fixed_chunk_backend keeps the given backend when a
# parametrization changes the number of variables, a branch whose gradient is not inferred: the gradient is a vector like
# x whose numbers carry the derivatives of x and of the quotes (duals in the quotes on the device, where the conditions
# keep them), converted and asserted, so that the conditions are inferred either way. Enzyme's forward mode returns an
# array of its own (Enzyme.TupleArray), which DifferentiationInterface passes on by design
# (JuliaDiff/DifferentiationInterface.jl#754): the conversion makes it a Vector like x (a no-op for the other backends).
function loss_gradient(model, method, mktData, cache, parametrization, backend, vols, x::AbstractVector)
    L(y) = half_squared_errors(parametrization.to_params(y), model, method, mktData, cache, vols)
    G = gradient_type(x, vols)
    return convert(G, DI.gradient(L, fixed_chunk_backend(backend, model, x), x))::G
end
gradient_type(::Vector{T}, vols) where {T} = Vector{promote_type(T, eltype(vols))}
gradient_type(::AbstractVector, _) = AbstractVector

# With the byproduct (#49): c(v, x) = ∇ₓL(x, v₀) - J₀ᵀ (S v - S v₀). ImplicitDifferentiation evaluates the conditions and
# their derivatives at the solution only, where this equals ∇ₓL(x, v) = 0, its derivative in x is ∇²ₓL(x, v₀) (exact,
# the Σ eᵢ∇²eᵢ term included) and its derivative in the quotes is -J₀ᵀ S = ∂ᵥ∇ₓL (exact, the errors being linear in
# the quotes). The quotes then enter through one matrix-vector product: no pricing is differentiated with respect to
# them (Bw and Bᵀz were one pushforward through the pricing each, 1.5 s of a 2.9 s VJP in #34).
# The gradient part does not depend on the quotes, but it is still evaluated each time the quotes are differentiated:
# there x is the plain solution, and g₀ (computed by the same code at the same point) stands for it. That is only safe
# when x is not the input being differentiated. ImplicitDifferentiation calls the conditions with the quotes at v₀ and
# plain for the value and for A (the derivative in x: duals, perturbed or plain-but-active variables, depending on the
# backend), and with the quotes differentiated for B. So g₀ is used when x is the plain solution and the quotes visibly
# move: another element type (duals, tracked reals) or other values (finite differences), or whatever the quotes when
# the variables are differentiated by ForwardDiff (`dual_variables`: A then never sees a plain x). Otherwise (Enzyme or
# Mooncake on both) a plain-array call cannot be told from A, and the gradient is recomputed: exact. Without the flag,
# Mooncake on the quotes also differentiated back through that gradient, 7-60% slower than 0.4.5 (measured).
# Each branch returns an array of its own: a variable holding either g₀ (a field of the constant byproduct) or the
# gradient made Enzyme ask for runtime activity, as Enzyme reverse for `x` (constant memory where active memory may be).
function (c::CalibrationConditions)(vols::AbstractVector{<:Real}, x::AbstractVector{<:Real}, z::LinearQuotes)
    dv = quotes_term(z.Jt, vols[z.positions] .- z.v0[z.positions])
    reuse_gradient(vols, x, z, c.dual_variables) && return z.g0 .- dv
    return conditions_gradient(c, z.v0, x) .- dv
end
# J₀ᵀ (S v - S v₀): a matrix-vector product on the host; on the device one reduction per variable, each a number on the
# host like the gradient part, as the loss on the device is (#50)
quotes_term(Jt::Matrix, dv::AbstractVector) = Jt * dv
quotes_term(Jt::AbstractMatrix, dv::AbstractVector) = [sum(view(Jt, i, :) .* dv) for i in axes(Jt, 1)]
reuse_gradient(vols, x, z, ::Val{F}) where {F} = eltype(x) === eltype(z.y0) && x == z.y0 && (F || eltype(vols) !== eltype(z.v0) || vols != z.v0)
ChainRulesCore.@non_differentiable reuse_gradient(::Any, ::Any, ::Any, ::Any)

# The variables at the solution of the implicit function, for the quotes `vols`: a function of its own, so that the
# extension for Mooncake can give it a rule.
implicit_variables(implicit::ImplicitFunction, vols::AbstractVector{<:Real}) = first(implicit(vols))

"""
    calibrated_parameters(model, und, pricing_method, mktData, vols = flatview(mktData.Volatility), opt_method = LBFGS(linesearch = MoreThuente()), opt_options = Optim.Options(g_tol = 1e-6); parametrization = default_parametrization(model), autodiff, polish_backend, conditions_backend, implicit_backends = (x = ..., y = ...), min_vega = 1e-3)

The parameters that [`calibrate`](@ref) finds for the quoted implied volatilities `vols`, as a function of `vols` that
can be differentiated. `vols` is the flat vector of the quotes of `mktData` (whose maturities, rates and strikes it
takes), `flatview(mktData.Volatility)`: every quote, maturity by maturity, so that a Jacobian has a column per quote
whatever the strikes of each maturity (#25). A surface shaped as `mktData.Volatility` (a `VectorOfVectors`) is
flattened. The quotes that enter the loss are chosen on `mktData.Volatility`, see `calibrate`.

```julia
∂p_∂v = ForwardDiff.jacobian(v -> calibrated_parameters(model, und, method, mkt, v), flatview(mkt.Volatility))
```

The parameters are those of the model, `parametrization.to_params` of the variables the calibration searches over. The
derivatives come from the implicit function theorem at the solution, not from differentiating the optimizer: that needs
the gradient of the loss to vanish there, which the Levenberg–Marquardt polish of `calibrate` provides, and a smooth
loss around it.

Every automatic differentiation package can differentiate `calibrated_parameters` from outside: ForwardDiff through
its dual numbers, Zygote through the ChainRules rule of ImplicitDifferentiation, Enzyme through its Enzyme rules, and
Mooncake through a rule of FinancialCalibrator (an extension, loaded with Mooncake). Inside, the backends are ADTypes
objects, ForwardDiff when it is loaded and finite differences otherwise by default:
- `autodiff`, `polish_backend`: the gradients of the optimizer and the Jacobian of the polish, as in `calibrate`;
- `conditions_backend`: the gradient ``\\nabla_x L`` of the loss in the variables, the optimality conditions;
- `implicit_backends = (x = ..., y = ...)`: how ImplicitDifferentiation differentiates those conditions, with respect to
  the quotes (`x`) and to the variables (`y`). This differentiates the `conditions_backend` gradient again (nested).

ForwardDiff everywhere suits a model with few parameters. With a reverse mode outer backend and many quotes, `x` is the
one to change: the pullback needs ``(\\partial_v \\nabla_x L)^\\top w``, which forward mode gets one direction per quote.
"""
function calibrated_parameters(model::FinancialMonteCarlo.BaseProcess, und::FinancialMonteCarlo.AbstractUnderlying, pricing_method::FinancialMonteCarlo.AbstractMethod, mktData::MarketData, vols::AbstractVector = flat_values(mktData.Volatility), opt_method::Optim.AbstractOptimizer = DEFAULT_OPTIMIZER, opt_options::Optim.Options = DEFAULT_OPTIONS; parametrization::Parametrization = default_parametrization(model), autodiff::ADTypes.AbstractADType = default_backend(), polish_backend::ADTypes.AbstractADType = default_backend(), conditions_backend::ADTypes.AbstractADType = default_backend(), implicit_backends::NamedTuple{(:x, :y)} = (x = default_backend(), y = default_backend()), min_vega::Real = 1e-3)
    check_surface_size(vols, mktData)
    # the variables at the solution, with the rules of ImplicitDifferentiation; the parameters follow by the chain rule
    return parametrization.to_params(calibrated_variables(flat_quotes(vols), model, und, pricing_method, mktData, opt_method, opt_options, parametrization, autodiff, polish_backend, conditions_backend, implicit_backends, min_vega))
end

"""
    calibrated_parameters_function(model, und, pricing_method, mktData, opt_method = LBFGS(linesearch = MoreThuente()), opt_options = Optim.Options(g_tol = 1e-6); parametrization, autodiff, polish_backend, conditions_backend, implicit_backends, min_vega = 1e-3)

The function `vols -> calibrated_parameters(model, und, pricing_method, mktData, vols, opt_method, opt_options; ...)`,
with the same keywords, built once: it keeps the implicit function, whose solver remembers its last quotes and
solution. Differentiating it runs one calibration however many calls the backend makes on the same quotes: ForwardDiff
makes one per chunk of quotes, each of which would calibrate again with `calibrated_parameters` (#48).

```julia
f = calibrated_parameters_function(model, und, method, mkt)
∂p_∂v = ForwardDiff.jacobian(f, flatview(mkt.Volatility))
```
"""
function calibrated_parameters_function(model::FinancialMonteCarlo.BaseProcess, und::FinancialMonteCarlo.AbstractUnderlying, pricing_method::FinancialMonteCarlo.AbstractMethod, mktData::MarketData, opt_method::Optim.AbstractOptimizer = DEFAULT_OPTIMIZER, opt_options::Optim.Options = DEFAULT_OPTIONS; parametrization::Parametrization = default_parametrization(model), autodiff::ADTypes.AbstractADType = default_backend(), polish_backend::ADTypes.AbstractADType = default_backend(), conditions_backend::ADTypes.AbstractADType = default_backend(), implicit_backends::NamedTuple{(:x, :y)} = (x = default_backend(), y = default_backend()), min_vega::Real = 1e-3)
    implicit = implicit_calibration(model, und, pricing_method, mktData, opt_method, opt_options, parametrization, autodiff, polish_backend, conditions_backend, implicit_backends, min_vega)
    return CalibratedParametersFunction(implicit, parametrization, mktData)
end

struct CalibratedParametersFunction{F, Z, D}
    implicit::F
    parametrization::Z
    mktData::D
end
function (f::CalibratedParametersFunction)(vols::AbstractVector)
    check_surface_size(vols, f.mktData)
    return f.parametrization.to_params(implicit_variables(f.implicit, flat_quotes(vols)))
end

# The implicit function built and called in one function, the quotes first and then the arguments of
# implicit_calibration: the extension for Enzyme gives it rules that build the implicit function outside of the
# differentiated code (Enzyme fails on a construction it traces, even marked inactive, #21), then apply the rules of
# ImplicitDifferentiation. Mooncake traces it, with its rules for implicit_calibration and implicit_variables.
calibrated_variables(vols::AbstractVector{<:Real}, setup::Vararg{Any, N}) where {N} = implicit_variables(implicit_calibration(setup...), vols)

# The implicit function of a calibration: what does not depend on the quotes being differentiated (the quotes in the
# loss, the solver, the conditions), in a function of its own with positional arguments, which the extension for
# Mooncake gives a zero derivative: Mooncake would otherwise differentiate the setup, copies from the GPU included.
function implicit_calibration(model, und, pricing_method, mktData, opt_method, opt_options, parametrization, autodiff, polish_backend, conditions_backend, implicit_backends, min_vega)
    cache = loss_cache(model, und, pricing_method, mktData; min_vega = min_vega)
    V = typeof(flat_values(mktData.Volatility))
    X = typeof(parametrization.from_params(FinancialMonteCarlo.get_parameters(model)))
    # the byproduct of #49, its Jacobian an array like the quotes (#50: on the device too)
    Q = LinearQuotes{V, X, typeof(similar(flat_values(mktData.Volatility), eltype(X), 0, 0)), typeof(cache.flat.positions)}
    memo = Tuple{V, X, Q}[]
    solver = CalibrationSolver(model, pricing_method, mktData, cache, opt_method, opt_options, parametrization, autodiff, polish_backend, conditions_backend, memo)
    conditions = CalibrationConditions(model, pricing_method, mktData, cache, parametrization, conditions_backend, Val(implicit_backends.y isa ADTypes.AutoForwardDiff))
    # strict (ImplicitDifferentiation's default): the cotangent of sum, a FillPattern PatternVector from PatternVectors'
    # rule (loaded with FinancialFFT) or a Vector from ChainRules' rule (Zygote 0.7), passes the check of the prepared
    # pullback (checked 2026-12-12 with Zygote 0.7.22 and ImplicitDifferentiation 0.9.5)
    return ImplicitFunction(solver, conditions; representation = MatrixRepresentation(), linear_solver = DirectLinearSolver(), backends = implicit_backends)
end
