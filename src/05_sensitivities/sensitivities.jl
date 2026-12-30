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
market_inputs(und::FinancialMonteCarlo.AbstractUnderlying, mktData::MarketData) = market_inputs(QuotedMarket(und, mktData))
market_inputs(market::QuotedMarket) = vcat(market.vols, market_numbers(market))
# the entries after the quotes, in the array type of the quotes
market_numbers(market::QuotedMarket) = convert(typeof(market.vols), eltype(market.vols)[market.spot; market.dividends; market.rates])
ChainRulesCore.@non_differentiable market_numbers(::Any)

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
function split_market_inputs(mktData::Union{MarketData, QuotedMarket}, x::AbstractVector)
    n, m = check_market_inputs(length(x), mktData)
    numbers = Array(x[(n+1):end])
    return (vols = with_surface_layout(mktData, x[1:n]), spot = numbers[1], dividends = numbers[2:(m+1)], rates = numbers[(m+2):end])
end
function split_market_inputs(mktData::Union{MarketData, QuotedMarket}, J::AbstractMatrix)
    n, m = check_market_inputs(size(J, 2), mktData)
    return (vols = [J[:, quote_range(mktData, i)] for i = 1:m], spot = J[:, n+1], dividends = J[:, (n+2):(n+1+m)], rates = J[:, (n+2+m):end])
end
# the numbers of quotes and of maturities, where the length is that of the market inputs
function check_market_inputs(len, market)
    n, m = length(quoted_volatilities(market)), length(maturities_of(market))
    len == n + 1 + 2 * m || throw_inputs_mismatch(len, n, m)
    return n, m
end
@noinline throw_inputs_mismatch(len, n, m) = throw(DimensionMismatch("$len market inputs, not $(n + 1 + 2 * m): $n quotes, the spot, then the dividend and the zero rate of each of $m maturities (market_inputs)"))
ChainRulesCore.@non_differentiable check_market_inputs(::Any, ::Any)

# The byproduct of the solver: the conditions ∇ᵧL(y, x) = 0 to first order around the solution (y₀, x₀) (#49, #75). g₀ is the gradient there, by
# the backend of the conditions, and H = ∇²ᵧL. B = ∂ₓ∇ᵧL has a column per input that enters the loss, `positions` their entries in x: a Matrix
# on the host and an array of the device with quotes on the device (#50), where its product with the inputs is reduced to host numbers
# (inputs_term).
struct LinearInputs{V, X, M, P, T}
    x0::V
    y0::X
    B::M
    H::Matrix{T}
    g0::X
    positions::P
end

# the memo of a calibration (CalibrationCache), empty: market inputs of the type V, variables of the type X, their byproduct, and the
# backends that computed it
function solution_memo(inputs::V, variables::X, loss_data) where {V, X}
    # B is an array like the quotes, as the inputs (#50: on the device too)
    Q = LinearInputs{V, X, typeof(similar(inputs, eltype(X), 0, 0)), typeof(loss_data.flat.positions), eltype(X)}
    return Tuple{V, X, Q, Any}[]
end

# The market and the loss cache at the market inputs x, plain numbers: those of the calibration at its own inputs. The
# quotes in the loss are chosen on the market of the calibration: the same for every x.
function market_at(calibration::CalibrationCache, x)
    (; market) = calibration
    x == calibration.inputs && return market, calibration.loss_cache
    n, m = check_market_inputs(length(x), market)
    numbers = Array(x[(n+1):end])
    return with_volatilities(market, x[1:n]), with_market_numbers(calibration.loss_cache, numbers[1], numbers[2:(m+1)], numbers[(m+2):end])
end

struct CalibrationSolver{calibrationType <: CalibrationCache, backendType <: ADTypes.AbstractADType, variablesBackendType <: ADTypes.AbstractADType}
    calibration::calibrationType
    conditions_backend::backendType
    variables_backend::variablesBackendType
end

# The variables of the calibration at the market inputs x: the solution that solve! found at its own inputs (no
# other calibration is run there), and elsewhere a calibration that starts from it.
function (s::CalibrationSolver{<:CalibrationCache{V, X, Q}})(inputs::AbstractVector{<:Real}) where {V, X, Q}
    calibration, backends = s.calibration, (s.conditions_backend, s.variables_backend)
    return @lock calibration.lock begin
        if !isempty(calibration.memo)
            last = only(calibration.memo)
            last[1] == inputs && last[4] == backends && return copy(last[2]), last[3]
        end
        x0 = convert(V, copy(inputs))
        market, loss_data = market_at(calibration, x0)
        # The polish brings the solution to where the conditions hold.
        y = x0 == calibration.inputs ? copy(calibration.variables) : convert(X, optimal_variables(calibration, market, loss_data, calibration.variables))
        z = linear_inputs(Q, s, market, loss_data, x0, y)
        empty!(calibration.memo)
        push!(calibration.memo, (x0, copy(y), z, backends))
        y, z
    end
end

# B: the errors are σ_model(y) - vols[positions], linear in the quotes, so with J the Jacobian of the errors in the
# variables at the solution its columns in the quotes are -Jᵀ exactly; those of the spot, the dividends and the rates
# come from market_columns. H: the derivative of the gradient of the conditions, once for every derivative at these inputs. Left to
# ImplicitDifferentiation it was computed again for each chunk of ForwardDiff and by each gradient.
function linear_inputs(::Type{Q}, s, market, loss_data, x0, y) where {M, Q <: LinearInputs{<:Any, <:Any, M}}
    (; problem, polish_backend) = s.calibration
    v0 = market.vols
    errors(z) = quote_errors(problem.parametrization.to_params(z), problem.model, problem.method, market, loss_data, v0)
    J = DI.jacobian(errors, fixed_chunk_backend(polish_backend, problem.model, y), y)
    B = hcat(convert(M, .-permutedims(J)), convert(M, market_columns(problem, market, loss_data, v0, y, nested_backends(default_backend(), eltype(y))...)))
    g(z) = loss_gradient(problem, market, loss_data, s.conditions_backend, v0, z)
    positions = [loss_data.flat.positions; (length(v0)+1):length(x0)]
    return Q(x0, copy(y), B, DI.jacobian(g, s.variables_backend, y), g(y), positions)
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

# ∇ᵧL(y) for L = ½‖vol_errors‖², in the variables y of the parametrization, by the backend of the conditions
# (linear_inputs differentiates it again, with the backend of the variables: nested differentiation), with the ForwardDiff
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

# The conditions, linear: c(x, y) = g₀ + H (y - y₀) + B (x - x₀). ImplicitDifferentiation evaluates them and their derivatives at the
# solution only, where they are those of ∇ᵧL(y, x), exact (the Σ eᵢ∇²eᵢ term of H included). No pricing is differentiated by the backend of
# the caller, in the inputs (one pushforward through the pricing each for Bw and Bᵀz, 1.5 s of a 2.9 s VJP in #34) or in the variables. Second
# derivatives in the inputs are not those of the calibration: H and B are constants.
function linear_conditions(inputs::AbstractVector{<:Real}, y::AbstractVector{<:Real}, z::LinearInputs)
    return z.g0 .+ z.H * (y .- z.y0) .+ inputs_term(z.B, inputs[z.positions] .- z.x0[z.positions])
end
# B (x - x₀): a matrix-vector product on the host; on the device one reduction per variable, each a number on the
# host like the gradient part, as the loss on the device is (#50)
inputs_term(B::Matrix, dx::AbstractVector) = B * dx
inputs_term(B::AbstractMatrix, dx::AbstractVector) = [sum(view(B, i, :) .* dx) for i in axes(B, 1)]

# The variables at the solution of the implicit function, for the market inputs `x`: a function of its own, so that the
# extension for Mooncake can give it a rule.
implicit_variables(implicit::ImplicitFunction, x::AbstractVector{<:Real}) = first(implicit(x))

"""
    calibrated_parameters(calibration, x; conditions_backend, implicit_backends = (x = ..., y = ...))

The calibrated parameters of a `calibration`, from [`init`](@ref) and run by [`solve!`](@ref), as a function of the market inputs `x`,
which every automatic differentiation package can differentiate. `x` is laid out as [`market_inputs`](@ref): the quoted implied
volatilities, the spot, then a dividend yield and a zero rate per maturity.

```julia
calibration = init(CalibrationProblem(model, und, method, mkt))
res = solve!(calibration)
x0 = market_inputs(und, mkt)
calibrated_parameters(calibration, x0) == res.OptimalParam
J = ForwardDiff.jacobian(x -> calibrated_parameters(calibration, x), x0)
split_market_inputs(mkt, J).spot   # the sensitivities to the spot, at fixed strikes and quotes
```

At the inputs of `calibration` nothing is calibrated again: the solution is that of its last `solve!`. At other inputs the
model is calibrated to them, starting from it. The quotes that enter the loss, and which of them are calls, are those
of `calibration` for every `x`. The derivatives come from the implicit function theorem at the solution, not from
differentiating the optimizer: that needs the gradient of the loss to vanish there, so the calibration must have `polish = true` (the
default; an `ArgumentError` otherwise), and a smooth loss around it. First derivatives only.

ForwardDiff goes through its dual numbers, Zygote through the ChainRules rule of ImplicitDifferentiation, Enzyme through its
Enzyme rules, and Mooncake through a rule of FinancialCalibrator (an extension, loaded with Mooncake).

# Arguments
- `calibration`: the calibration, from [`init`](@ref) or [`with_market`](@ref), after its [`solve!`](@ref): a constant for the differentiation.
- `x`: the market inputs.
- `conditions_backend`: the backend (ADTypes) of the gradient ``\\nabla_y L`` of the loss in the variables, the optimality
  conditions; ForwardDiff when it is loaded and finite differences otherwise by default.
- `implicit_backends = (x = ..., y = ...)`: how ImplicitDifferentiation differentiates those conditions, with respect to
  the market inputs (`x`) and to the variables (`y`). The second differentiates the `conditions_backend` gradient again (nested).

The backends of the optimizer and of the polish are those of the calibration. ForwardDiff everywhere suits a model with few
parameters. With a reverse mode outer backend and many quotes, `x` is the
one to change: the pullback needs ``(\\partial_x \\nabla_y L)^\\top w``, which forward mode gets one direction per input.
"""
function calibrated_parameters(calibration::CalibrationCache, x::AbstractVector{<:Real}; conditions_backend::ADTypes.AbstractADType = default_backend(), implicit_backends::NamedTuple{(:x, :y)} = (x = default_backend(), y = default_backend()))
    check_differentiable(calibration)
    check_market_inputs(length(x), calibration.market)
    # the variables at the solution, with the rules of ImplicitDifferentiation; the parameters follow by the chain rule
    return calibration.problem.parametrization.to_params(calibrated_variables(x, calibration, conditions_backend, implicit_backends))
end
function check_differentiable(calibration)
    calibration.polish || throw(ArgumentError("calibrated_parameters needs a calibration with polish = true: the implicit function theorem holds where the gradient of the loss vanishes"))
    isnan(calibration.value[]) && throw(ArgumentError("the calibration has no solution to differentiate yet: run solve!(calibration) first"))
    isfinite(calibration.value[]) || throw(ArgumentError("the calibration stopped at parameters that cannot be priced: there is no solution to differentiate"))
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
function implicit_calibration(calibration::CalibrationCache, conditions_backend, implicit_backends)
    # the chunk of the Hessian of the loss fixed too: with one chosen from length(y) at run time its matrix, the linear solve and the
    # solution were not inferred (#103). The derivative in the inputs has the batch of the caller, no chunk to choose.
    return implicit_function(calibration, conditions_backend, implicit_backends.x, fixed_chunk_backend(implicit_backends.y, calibration.problem.model, calibration.variables))
end
# A function of its own, as gradient_as: the backend of the variables is one of two types, and here each has a method.
function implicit_function(calibration, conditions_backend, backend_x, backend_y)
    solver = CalibrationSolver(calibration, conditions_backend, backend_y)
    # strict (ImplicitDifferentiation's default): the cotangent of sum, a FillPattern PatternVector from PatternVectors'
    # rule (loaded with FinancialFFT) or a Vector from ChainRules' rule (Zygote 0.7), passes the check of the prepared
    # pullback (checked 2026-12-12 with Zygote 0.7.22 and ImplicitDifferentiation 0.9.5)
    return ImplicitFunction(solver, linear_conditions; representation = MatrixRepresentation(), linear_solver = CheckedHessianSolver(nameof(typeof(calibration.problem.method)), hash(calibration.variables, objectid(calibration.memo))), backends = (x = backend_x, y = backend_y))
end
ChainRulesCore.@non_differentiable implicit_calibration(::Any...)

# What calibrate differentiates (#129): the variables of the solution, as a function of the quotes and of the other numbers of the market (curve_numbers), two arguments
# so that either can be a constant. For plain numbers the solution that calibrate has just found. Dual numbers go through the implicit function here, the reverse
# packages and Enzyme through a rule for this function: the ChainRules one below, those of Enzyme and Mooncake in the extensions.
function solution_variables(vols::AbstractVector, numbers::AbstractVector, calibration::CalibrationCache, conditions_backend, implicit_backends)
    T = promote_type(eltype(vols), eltype(numbers))
    levels = derivative_levels(T)
    levels == 0 && return copy(calibration.variables)
    check_differentiable(calibration)
    x = joined_inputs(T, vols, numbers)
    levels == 1 && return calibrated_variables(x, calibration, conditions_backend, implicit_backends)
    return newton_variables(x, calibration, conditions_backend, implicit_backends, levels)
end
# The spot, then the dividend and the rate of each maturity: the entries of market_inputs after the quotes, on the host. A comprehension with the conversion inside: Zygote
# rejects the mutation of a typed one.
function curve_numbers(und, rate, T)
    m = length(T)
    S = promote_type(typeof(und.S0), typeof(implied_dividend(und, T[1])), typeof(zero_rate_to(rate, T[1])))
    return [convert(S, i == 1 ? und.S0 : i <= m + 1 ? implied_dividend(und, T[i-1]) : zero_rate_to(rate, T[i-m-1])) for i = 1:(2*m+1)]
end
# the inputs in one vector, where the quotes live, in the number type T
joined_inputs(::Type{T}, vols, numbers) where {T} = vcat(convert.(T, vols), copyto!(similar(vols, T, length(numbers)), convert.(T, numbers)))

function ChainRulesCore.rrule(::typeof(solution_variables), vols::AbstractVector, numbers::AbstractVector, calibration::CalibrationCache, conditions_backend, implicit_backends)
    y, market_pullback = solution_and_pullback(calibration, conditions_backend, implicit_backends)
    function solution_variables_pullback(ȳ)
        dvols, dnumbers = market_pullback(unthunk(ȳ))
        return (NoTangent(), dvols, dnumbers, NoTangent(), NoTangent(), NoTangent())
    end
    return y, solution_variables_pullback
end
# The solution, and the function from its cotangent to those of the quotes and of the other numbers: the ChainRules rule of ImplicitDifferentiation, which never uses the config
# since the backends are given.
struct NoModesConfig <: ChainRulesCore.RuleConfig{Union{ChainRulesCore.NoForwardsMode, ChainRulesCore.NoReverseMode}} end
function solution_and_pullback(calibration, conditions_backend, implicit_backends)
    check_differentiable(calibration)
    implicit = implicit_calibration(calibration, conditions_backend, implicit_backends)
    (y, _), pullback = ChainRulesCore.rrule(NoModesConfig(), implicit, calibration.inputs)
    n = length(calibration.market.vols)
    function market_pullback(ȳ)
        dx = unthunk(pullback((ȳ, NoTangent()))[2])
        return dx[1:n], Array(dx[(n+1):end])
    end
    return y, market_pullback
end

# How many levels of derivatives a number type has, dual numbers of dual numbers two
derivative_levels(::Type{<:PlainNumber}) = 0
derivative_levels(::Type{T}) where {T} = 1 + derivative_levels(typeof(primal_value(zero(T))))
# The variables of the solution at inputs x with more than one level. The conditions of the implicit function are linear, their H and B constants, so it has first derivatives only.
# Here Newton's iteration on ∇ᵧL(y, x) = 0 from the solution, with the Hessian of the solution kept: the gradient there vanishes in the values, and each
# iteration makes one more order of the derivatives right.
function newton_variables(x::AbstractVector{T}, calibration, conditions_backend, implicit_backends, levels) where {T}
    (; problem, market, loss_cache) = calibration
    n, m = check_market_inputs(length(x), market)
    numbers = Array(x[(n+1):end])
    at_x = with_market_numbers(loss_cache, numbers[1], numbers[2:(m+1)], numbers[(m+2):end])
    gradient(y, data, vols) = loss_gradient(problem, market, data, conditions_backend, vols, y)
    y0 = calibration.variables
    H = lu(DI.jacobian(y -> gradient(y, loss_cache, market.vols), fixed_chunk_backend(implicit_backends.y, problem.model, y0), y0))
    y = convert(Vector{T}, y0)
    for _ = 1:levels
        y = y .- H \ gradient(y, at_x, x[1:n])
    end
    return y
end
