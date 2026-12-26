# Calibrated parameters as a differentiable function of the market: the quoted volatilities, the spot, the dividends and
# the zero rates (#75). The optimizer is not differentiated: at its solution y* the gradient of the loss vanishes,
# ∇ᵧL(y*, x) = 0, and by the implicit function theorem ∂y*/∂x = -(∂ᵧ∇ᵧL)⁻¹ ∂ₓ∇ᵧL, from derivatives at y* only.
# ImplicitDifferentiation builds the rules from the solver and those conditions: a method for ForwardDiff duals, a
# ChainRules rrule (Zygote) and Enzyme rules; the extension for Mooncake adds a Mooncake rule on top of the ChainRules
# one.

"""
    market_inputs(und, mktData)

The market data that a calibration depends on, as one flat vector `x`: what [`calibrated_parameters`](@ref) takes, and
differentiates with respect to. With `n` quotes and `m` maturities its `n + 1 + 2m` entries are, in order:

| Entries | Input |
|:--|:--|
| `1:n` | the quoted implied volatilities, `flatview(mktData.Volatility)`: every quote, maturity by maturity |
| `n+1` | the spot of `und` |
| `n+2:n+1+m` | the dividend yield of each maturity, the flat-equivalent one of `und` up to it |
| `n+2+m:n+1+2m` | the zero rate of each maturity, `mktData.ZeroRates` |

[`split_market_inputs`](@ref) gives them back by name, and the blocks of a Jacobian.

# Arguments
- `und`: the `Underlying`, whose dividend is a number or a curve.
- `mktData`: the quotes, a [`MarketData`](@ref); `x` lives where its quotes live.
"""
market_inputs(und::FinancialMonteCarlo.AbstractUnderlying, mktData::MarketData) = vcat(flat_values(mktData.Volatility), market_numbers(und, mktData))
# the entries after the quotes, in the array type of the quotes
function market_numbers(und, mktData::MarketData)
    numbers = eltype(mktData)[und.S0; [implied_dividend(und, t) for t in mktData.TimeToMaturity]; mktData.ZeroRates]
    return convert(typeof(flat_values(mktData.Volatility)), numbers)
end
ChainRulesCore.@non_differentiable market_numbers(::Any, ::Any)

"""
    split_market_inputs(mktData, x::AbstractVector)
    split_market_inputs(mktData, J::AbstractMatrix)

The parts of a vector laid out as [`market_inputs`](@ref), as a `NamedTuple`: `vols`, a vector per maturity (as
`mktData.Volatility`), `spot`, `dividends` and `rates`, an entry per maturity. Of a matrix with a column per input, such
as the Jacobian of [`calibrated_parameters`](@ref), the same blocks of columns: `vols[i]` is the block of maturity `i`,
`spot` a vector.

# Arguments
- `mktData`: the [`MarketData`](@ref) that gives the maturities and the number of quotes of each.
- `x`, `J`: the vector of the inputs, or the matrix with a column for each.
"""
function split_market_inputs(mktData::MarketData, x::AbstractVector)
    n, m = check_market_inputs(length(x), mktData)
    numbers = Array(x[(n+1):end])
    return (vols = with_surface_layout(mktData, x[1:n]), spot = numbers[1], dividends = numbers[2:(m+1)], rates = numbers[(m+2):end])
end
function split_market_inputs(mktData::MarketData, J::AbstractMatrix)
    n, m = check_market_inputs(size(J, 2), mktData)
    return (vols = [J[:, quote_range(mktData, i)] for i = 1:m], spot = J[:, n+1], dividends = J[:, (n+2):(n+1+m)], rates = J[:, (n+2+m):end])
end
# the numbers of quotes and of maturities, where the length is that of the market inputs
function check_market_inputs(len, mktData)
    n, m = length(flat_values(mktData.Volatility)), length(mktData.TimeToMaturity)
    len == n + 1 + 2 * m || throw_inputs_mismatch(len, n, m)
    return n, m
end
@noinline throw_inputs_mismatch(len, n, m) = throw(DimensionMismatch("$len market inputs, not $(n + 1 + 2 * m): $n quotes, the spot, then the dividend and the zero rate of each of $m maturities (market_inputs)"))
ChainRulesCore.@non_differentiable check_market_inputs(::Any, ::Any)

# The byproduct of the solver (#49, #75): the conditions made linear in the market inputs around those of the solution,
# x₀. B = ∂ₓ∇ᵧL at the solution, a column per input that enters the loss, `positions` their entries in x. g₀ = ∇ᵧL(y₀, x₀) by
# the backend of the conditions, the value they would compute at the solution. B is a Matrix on the host and an array
# of the device with quotes on the device (#50), where its product with the inputs is reduced to host numbers
# (inputs_term).
struct LinearInputs{V, X, M, P}
    x0::V
    y0::X
    B::M
    g0::X
    positions::P
end

function CalibrationState(cache::CalibrationCache, y::X) where {X}
    inputs = market_inputs(cache.problem.underlying, cache.problem.market)
    quotes = flat_values(cache.problem.market.Volatility)
    V, P = typeof(inputs), typeof(cache.loss_cache.flat.positions)
    # B is an array like the quotes (#50: on the device too)
    Q = LinearInputs{V, X, typeof(similar(quotes, eltype(X), 0, 0)), P}
    return CalibrationState(cache, inputs, y, Tuple{V, X, Q}[], ReentrantLock())
end

# The market data and the loss cache at the market inputs x, plain numbers: those of the calibration at its own inputs. The
# quotes in the loss are chosen on the market of the calibration: the same for every x.
function market_at(state::CalibrationState, x)
    (; market) = state.cache.problem
    x == state.inputs && return market, state.cache.loss_cache
    n, m = check_market_inputs(length(x), market)
    numbers = Array(x[(n+1):end])
    return with_volatilities(market, x[1:n]), with_market_numbers(state.cache.loss_cache, numbers[1], numbers[2:(m+1)], numbers[(m+2):end])
end
ChainRulesCore.@non_differentiable market_at(::Any, ::Any)

struct CalibrationSolver{stateType <: CalibrationState, backendType <: ADTypes.AbstractADType}
    state::stateType
    conditions_backend::backendType
end

# The variables of the calibration at the market inputs x: the solution that calibrate found at its own inputs (no
# other calibration is run there), and elsewhere a calibration that starts from it.
function (s::CalibrationSolver{<:CalibrationState{<:Any, V, X, Q}})(inputs::AbstractVector{<:Real}) where {V, X, Q}
    state = s.state
    return @lock state.lock begin
        if !isempty(state.memo)
            last = only(state.memo)
            last[1] == inputs && return copy(last[2]), last[3]
        end
        x0 = convert(V, copy(inputs))
        market, loss_data = market_at(state, x0)
        # The polish brings the solution to where the conditions hold.
        y = x0 == state.inputs ? copy(state.variables) : convert(X, optimal_variables(state.cache, market, loss_data, state.variables))
        z = linear_inputs(Q, s, market, loss_data, x0, y)
        empty!(state.memo)
        push!(state.memo, (x0, copy(y), z))
        y, z
    end
end

# B: the errors are σ_model(y) - vols[positions], linear in the quotes, so with J the Jacobian of the errors in the
# variables at the solution its columns in the quotes are -Jᵀ exactly; those of the spot, the dividends and the rates
# come from market_columns.
function linear_inputs(::Type{Q}, s, market, loss_data, x0, y) where {M, Q <: LinearInputs{<:Any, <:Any, M}}
    (; problem, polish_backend) = s.state.cache
    v0 = flat_values(market.Volatility)
    errors(z) = quote_errors(problem.parametrization.to_params(z), problem.model, problem.method, market, loss_data, v0)
    J = DI.jacobian(errors, fixed_chunk_backend(polish_backend, problem.model, y), y)
    B = hcat(convert(M, .-permutedims(J)), convert(M, market_columns(problem, market, loss_data, v0, y, nested_backends(default_backend(), eltype(y))...)))
    # the same function as the conditions, at the same point: bit for bit what they would compute
    g0 = loss_gradient(problem, market, loss_data, s.conditions_backend, v0, y)
    positions = [loss_data.flat.positions; (length(v0)+1):length(x0)]
    return Q(x0, copy(y), B, g0, positions)
end

# With the quotes on the device the numbers of the market (t) and of the model (params) get both levels of ForwardDiff's dual
# numbers before they meet in a broadcast. ForwardDiff nests two numbers with a level each by the order of a counter, tagcount, a
# generated function that the GPU compiler runs again in the order of the kernel: there they nested the other way round than on the
# host, which gives the array its type (InvalidIRError with CosMethod; JuliaDiff/ForwardDiff.jl#886, ForwardDiff 1.5.1, CUDA 6.6.0, Julia 1.13.4). On the
# host each keeps its own level: fewer partials.
market_level(::Type{T}, z, ::Array) where {T} = T
market_level(::Type, z, ::AbstractArray) = eltype(z)
both_levels(params, t, ::Array) = params
both_levels(params, t, ::AbstractArray) = params .+ zero(eltype(t))

# The columns of B for the spot, the dividends and the zero rates, on the host. With eᵢ the errors of maturity i,
# ∇ᵧL = ∇ᵧ Σᵢ ½|eᵢ|², so that ∂ₓ∇ᵧL is the Jacobian in y of the products eᵢᵀ∂ₓeᵢ. eᵢ depends on the spot and on its own
# dividend and rate only: three directions, the spot, all the dividends together and all the rates together, give every
# product, for 1 + 2m columns. The market is the inner derivative and the variables the outer one: the other way round
# blsimpv lost a term of the mixed derivative up to FinancialToolbox 0.8.10. The direction of the spot is relative, for
# finite differences, whose step is absolute at zero.
function market_columns(problem, market, loss_data, v0, y::AbstractVector{T}, inner, outer) where {T}
    (; S0, dividends, rates, active, quoted) = loss_data
    p, m = length(y), length(dividends)
    # the rows of each maturity in the errors
    last_rows = cumsum(length.(quoted[active]))
    rows = [(stop-length(quoted[i])+1):stop for (i, stop) in zip(active, last_rows)]
    function products(z)
        params = problem.parametrization.to_params(z)
        errors(t) = quote_errors(both_levels(params, t, v0), problem.model, problem.method, market, with_market_numbers(loss_data, S0 * (1 + t[1]), dividends .+ t[2], rates .+ t[3]), v0)
        e, E = DI.value_and_jacobian(errors, inner, zeros(market_level(T, z, v0), 3))
        return [sum(view(e, r) .* view(E, r, k)) for k = 1:3 for r in rows]
    end
    # variables × maturities with quotes × directions
    D = reshape(permutedims(DI.jacobian(products, outer, y)), p, length(active), 3)
    columns = zeros(T, p, 1 + 2 * m)   # a maturity without quotes in the loss: zero
    columns[:, 1] .= vec(sum(D[:, :, 1]; dims = 2)) ./ S0
    columns[:, 1 .+ active] .= D[:, :, 2]
    columns[:, (1+m) .+ active] .= D[:, :, 3]
    return columns
end
# The backends of the inner and the outer derivative. Finite differences (without ForwardDiff): central, and an outer
# step far above the noise ~eps^(2/3) of the inner one, which the default step, ~sqrt(eps), would divide: eps^(1/4), a
# relative error of 3e-6 (Variance Gamma on DAX, LewisMethod(100, 4001)) that is truncation still, 1.8e-5 at 3e-4.
nested_backends(backend::ADTypes.AbstractADType, ::Type) = backend, backend
function nested_backends(::ADTypes.AutoFiniteDiff, ::Type{T}) where {T}
    step = sqrt(sqrt(eps(T)))
    return ADTypes.AutoFiniteDiff(; fdjtype = Val(:central)), ADTypes.AutoFiniteDiff(; fdjtype = Val(:central), relstep = step, absstep = step)
end

struct CalibrationConditions{stateType <: CalibrationState, backendType <: ADTypes.AbstractADType, F}
    state::stateType
    backend::backendType
    # whether ImplicitDifferentiation differentiates the variables with dual numbers (ForwardDiff): then a call with the
    # plain solution is never the derivative in y, whatever the inputs (see reuse_gradient)
    dual_variables::Val{F}
end

# ∇ᵧL(y) for L = ½‖vol_errors‖², in the variables y of the parametrization, by the backend of the conditions
# (ImplicitDifferentiation differentiates it again, with its own backends: nested differentiation), with the ForwardDiff
# chunk fixed by the number of parameters (fixed_chunk_backend): without it the chunk comes from
# length(y) at run time and the conditions were not inferred (`Any`). fixed_chunk_backend keeps the given backend when a
# parametrization changes the number of variables, a branch whose gradient is not inferred: the gradient is a vector like
# y, converted and asserted, so that the conditions are inferred either way. Enzyme's forward mode returns an
# array of its own (Enzyme.TupleArray), which DifferentiationInterface passes on by design
# (JuliaDiff/DifferentiationInterface.jl#754): the conversion makes it a Vector like y (a no-op for the other backends).
function loss_gradient(problem, market, loss_data, backend, vols, y::AbstractVector)
    L(z) = half_squared_errors(problem.parametrization.to_params(z), problem.model, problem.method, market, loss_data, vols)
    return gradient_as(gradient_type(y), L, fixed_chunk_backend(backend, problem.model, y), y)
end
# A function of its own: the backend is one of two types (fixed_chunk_backend), and here each has a method, inferred with the fixed
# chunk. Converted in loss_gradient, the gradient was `Any` for both, a run-time dispatch at every evaluation (#103).
gradient_as(::Type{G}, L, backend, y) where {G} = convert(G, DI.gradient(L, backend, y))::G
gradient_type(::Vector{T}) where {T} = Vector{T}
gradient_type(::AbstractVector) = AbstractVector

# With the byproduct (#49): c(x, y) = ∇ᵧL(y, x₀) + B (x - x₀). ImplicitDifferentiation evaluates the conditions and
# their derivatives at the solution only, where this equals ∇ᵧL(y, x) = 0, its derivative in y is ∇²ᵧL(y, x₀) (exact,
# the Σ eᵢ∇²eᵢ term included) and its derivative in the inputs is B = ∂ₓ∇ᵧL (exact there). The inputs then enter through
# one matrix-vector product: no pricing is differentiated with respect to them by the backend of the caller (one pushforward
# through the pricing each for Bw and Bᵀz, 1.5 s of a 2.9 s VJP in #34). Second derivatives in the inputs are not those of
# the calibration: B is a constant.
# The gradient part does not depend on the inputs, but it is still evaluated each time the inputs are differentiated:
# there y is the plain solution, and g₀ (computed by the same code at the same point) stands for it. That is only safe
# when y is not the variable being differentiated. ImplicitDifferentiation calls the conditions with the inputs at x₀ and
# plain for the value and for A (the derivative in y: duals, perturbed or plain-but-active variables, depending on the
# backend), and with the inputs differentiated for B. So g₀ is used when y is the plain solution and the inputs visibly
# move: another element type (duals, tracked reals) or other values (finite differences), or whatever the inputs when
# the variables are differentiated by ForwardDiff (`dual_variables`: A then never sees a plain y). Otherwise (Enzyme or
# Mooncake on both) a plain-array call cannot be told from A, and the gradient is recomputed: exact. Without the flag,
# Mooncake on the quotes also differentiated back through that gradient, 7-60% slower than 0.4.5 (measured).
# Each branch returns an array of its own: a variable holding either g₀ (a field of the constant byproduct) or the
# gradient made Enzyme ask for runtime activity, as Enzyme reverse for `x` (constant memory where active memory may be).
function (c::CalibrationConditions)(inputs::AbstractVector{<:Real}, y::AbstractVector{<:Real}, z::LinearInputs)
    term = inputs_term(z.B, inputs[z.positions] .- z.x0[z.positions])
    reuse_gradient(inputs, y, z, c.dual_variables) && return z.g0 .+ term
    market, loss_data = market_at(c.state, z.x0)
    return loss_gradient(c.state.cache.problem, market, loss_data, c.backend, flat_values(market.Volatility), y) .+ term
end
# B (x - x₀): a matrix-vector product on the host; on the device one reduction per variable, each a number on the
# host like the gradient part, as the loss on the device is (#50)
inputs_term(B::Matrix, dx::AbstractVector) = B * dx
inputs_term(B::AbstractMatrix, dx::AbstractVector) = [sum(view(B, i, :) .* dx) for i in axes(B, 1)]
reuse_gradient(inputs, y, z, ::Val{F}) where {F} = eltype(y) === eltype(z.y0) && y == z.y0 && (F || eltype(inputs) !== eltype(z.x0) || inputs != z.x0)
ChainRulesCore.@non_differentiable reuse_gradient(::Any, ::Any, ::Any, ::Any)

# The variables at the solution of the implicit function, for the market inputs `x`: a function of its own, so that the
# extension for Mooncake can give it a rule.
implicit_variables(implicit::ImplicitFunction, x::AbstractVector{<:Real}) = first(implicit(x))

"""
    calibrated_parameters(res::CalibratedData, x; conditions_backend, implicit_backends = (x = ..., y = ...))

The calibrated parameters of the calibration `res` as a function of the market inputs `x`, which every automatic
differentiation package can differentiate. `x` is laid out as [`market_inputs`](@ref): the quoted implied volatilities,
the spot, then a dividend yield and a zero rate per maturity.

```julia
res = calibrate(model, und, method, mkt)
x0 = market_inputs(und, mkt)
calibrated_parameters(res, x0) == res.OptimalParam
J = ForwardDiff.jacobian(x -> calibrated_parameters(res, x), x0)
split_market_inputs(mkt, J).spot   # the sensitivities to the spot, at fixed strikes and quotes
```

At the inputs of `res` nothing is calibrated again: the solution is that of `res`. At other inputs the
model is calibrated to them, starting from it. The quotes that enter the loss, and which of them are calls, are those
of `res` for every `x`. The derivatives come from the implicit function theorem at the solution, not from
differentiating the optimizer: that needs the gradient of the loss to vanish there, so `res` must come from a calibration
with `polish = true` (the default; an `ArgumentError` otherwise), and a smooth loss around it. First derivatives only.

ForwardDiff goes through its dual numbers, Zygote through the ChainRules rule of ImplicitDifferentiation, Enzyme through its
Enzyme rules, and Mooncake through a rule of FinancialCalibrator (an extension, loaded with Mooncake).

# Arguments
- `res`: the result of [`calibrate`](@ref) or [`solve!`](@ref), a constant for the differentiation.
- `x`: the market inputs.
- `conditions_backend`: the backend (ADTypes) of the gradient ``\\nabla_y L`` of the loss in the variables, the optimality
  conditions; ForwardDiff when it is loaded and finite differences otherwise by default.
- `implicit_backends = (x = ..., y = ...)`: how ImplicitDifferentiation differentiates those conditions, with respect to
  the market inputs (`x`) and to the variables (`y`). The second differentiates the `conditions_backend` gradient again (nested).

The backends of the optimizer and of the polish are those of the calibration. ForwardDiff everywhere suits a model with few
parameters. With a reverse mode outer backend and many quotes, `x` is the
one to change: the pullback needs ``(\\partial_x \\nabla_y L)^\\top w``, which forward mode gets one direction per input.
"""
function calibrated_parameters(res::CalibratedData, x::AbstractVector{<:Real}; conditions_backend::ADTypes.AbstractADType = default_backend(), implicit_backends::NamedTuple{(:x, :y)} = (x = default_backend(), y = default_backend()))
    check_differentiable(res)
    check_market_inputs(length(x), res.state.cache.problem.market)
    # the variables at the solution, with the rules of ImplicitDifferentiation; the parameters follow by the chain rule
    return res.state.cache.problem.parametrization.to_params(calibrated_variables(x, res, conditions_backend, implicit_backends))
end
function check_differentiable(res)
    res.state.cache.polish || throw(ArgumentError("calibrated_parameters needs a calibration with polish = true: the implicit function theorem holds where the gradient of the loss vanishes"))
    isfinite(res.OptimalValue) || throw(ArgumentError("the calibration stopped at parameters that cannot be priced: there is no solution to differentiate"))
    return nothing
end
ChainRulesCore.@non_differentiable check_differentiable(::Any)

# The implicit function built and called in one function, the market inputs first and then the arguments of
# implicit_calibration: the extension for Enzyme gives it rules that build the implicit function outside of the
# differentiated code (Enzyme fails on a construction it traces, even marked inactive, #21), then apply the rules of
# ImplicitDifferentiation. Mooncake traces it, with its rules for implicit_calibration and implicit_variables.
calibrated_variables(x::AbstractVector{<:Real}, setup::Vararg{Any, N}) where {N} = implicit_variables(implicit_calibration(setup...), x)

# ImplicitDifferentiation's direct solver, after a check of the matrix it factorizes: the Hessian of the loss at the solution, in
# the variables. A solution is a minimum, so a Hessian with a negative eigenvalue says that the second derivatives of the
# prices are not those of the loss that was minimised, and the sensitivities were then wrong by any factor without a sign of it
# (#88: NIG with CosMethod(256), before FinancialFFT 0.11.5). A warning, once per calibration (the matrix is built for every
# chunk of ForwardDiff); p × p, so it costs nothing.
struct CheckedHessianSolver <: AbstractSolver
    method::Symbol
    calibration::UInt
end
function ImplicitDifferentiation.prepare_operator(solver::CheckedHessianSolver, A::AbstractMatrix)
    warn_if_not_minimum(solver, A)
    return ImplicitDifferentiation.prepare_operator(DirectLinearSolver(), A)
end
ImplicitDifferentiation.solve(::CheckedHessianSolver, A, Aᵀ, b, x0) = ImplicitDifferentiation.solve(DirectLinearSolver(), A, Aᵀ, b, x0)
ImplicitDifferentiation.solve_batch(::CheckedHessianSolver, A, Aᵀ, bs, x0s) = ImplicitDifferentiation.solve_batch(DirectLinearSolver(), A, Aᵀ, bs, x0s)
# Below the rounding of the largest eigenvalue a negative one is a flat direction (Kou on DAX), not a sign of anything.
function warn_if_not_minimum(solver, A)
    all(isfinite, A) || return nothing
    smallest, largest = extrema(eigvals(Symmetric(Matrix(A))))
    smallest < -sqrt(eps(typeof(largest))) * abs(largest) && @warn "calibrated_parameters: the Hessian of the loss at the calibrated parameters has a negative eigenvalue ($smallest, the largest is $largest), so these derivatives are not reliable. The pricing method ($(solver.method)) is probably too coarse for the model: more terms, or a tolerance such as CosMethod(1e-6)." maxlog = 1 _id = Symbol(:negative_eigenvalue_, solver.calibration)
    return nothing
end

# The implicit function of a calibration: what does not depend on the market inputs being differentiated, in a function
# of its own with positional arguments, which has no derivative.
function implicit_calibration(res::CalibratedData, conditions_backend, implicit_backends)
    # the chunk of the Hessian of the loss fixed too: with one chosen from length(y) at run time its matrix, the linear solve and the
    # solution were not inferred (#103). The derivative in the inputs has the batch of the caller, no chunk to choose.
    return implicit_function(res, conditions_backend, implicit_backends.x, fixed_chunk_backend(implicit_backends.y, res.state.cache.problem.model, res.state.variables))
end
# A function of its own, as gradient_as: the backend of the variables is one of two types, and here each has a method.
function implicit_function(res, conditions_backend, backend_x, backend_y)
    solver = CalibrationSolver(res.state, conditions_backend)
    conditions = CalibrationConditions(res.state, conditions_backend, Val(backend_y isa ADTypes.AutoForwardDiff))
    # strict (ImplicitDifferentiation's default): the cotangent of sum, a FillPattern PatternVector from PatternVectors'
    # rule (loaded with FinancialFFT) or a Vector from ChainRules' rule (Zygote 0.7), passes the check of the prepared
    # pullback (checked 2026-12-12 with Zygote 0.7.22 and ImplicitDifferentiation 0.9.5)
    return ImplicitFunction(solver, conditions; representation = MatrixRepresentation(), linear_solver = CheckedHessianSolver(nameof(typeof(res.state.cache.problem.method)), objectid(res.state.memo)), backends = (x = backend_x, y = backend_y))
end
ChainRulesCore.@non_differentiable implicit_calibration(::Any...)
