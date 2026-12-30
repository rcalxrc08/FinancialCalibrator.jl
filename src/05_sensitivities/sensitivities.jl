# The derivatives of calibrate in the market: the quotes, the spot, the dividends and the zero rates (#75, #129, D-038). The optimizer is not differentiated: at its solution y* the gradient
# of the loss vanishes, ∇ᵧL(y*, x) = 0, and by the implicit function theorem ∂y*/∂x = -(∂ᵧ∇ᵧL)⁻¹ ∂ₓ∇ᵧL, from derivatives at y* only. ImplicitDifferentiation applies it: a method for
# ForwardDiff's dual numbers, a ChainRules rule and Enzyme rules, which the rules of solution_variables call.

# What calibrate differentiates: the variables of the solution, as a function of the quotes and of the other numbers of the market (curve_numbers), two arguments
# so that either can be a constant. For plain numbers the solution that calibrate has just found. Dual numbers go through the implicit function here, the reverse
# packages and Enzyme through a rule for this function: the ChainRules one below, those of Enzyme and Mooncake in the extensions.
function solution_variables(vols::AbstractVector, numbers::AbstractVector, calibration::Calibration)
    T = promote_type(eltype(vols), eltype(numbers))
    levels = derivative_levels(T)
    levels == 0 && return copy(calibration.variables)
    check_differentiable(calibration)
    x = joined_inputs(T, vols, numbers)
    # the backend of the variables is one of two types (fixed_chunk_backend): with the type of the result the calibrated model is inferred
    V = Vector{promote_type(T, eltype(calibration.variables))}
    return convert(V, levels == 1 ? first(implicit_solution(calibration)(x)) : newton_variables(x, calibration, levels))::V
end
# The spot, then the dividend and the rate of each maturity, on the host. A comprehension with the conversion inside: Zygote rejects the mutation of a typed one.
function curve_numbers(und, rate, T)
    m = length(T)
    S = promote_type(typeof(und.S0), typeof(implied_dividend(und, T[1])), typeof(zero_rate_to(rate, T[1])))
    return [convert(S, i == 1 ? und.S0 : i <= m + 1 ? implied_dividend(und, T[i-1]) : zero_rate_to(rate, T[i-m-1])) for i = 1:(2*m+1)]
end
# The inputs in one vector, where the quotes live, in the number type T; and those of a calibration, whose loss gives them back split
joined_inputs(::Type{T}, vols, numbers) where {T} = vcat(convert.(T, vols), copyto!(similar(vols, T, length(numbers)), convert.(T, numbers)))
calibration_inputs((; vols, S0, dividends, rates)) = joined_inputs(eltype(vols), vols, [S0; dividends; rates])
function check_differentiable(calibration)
    isfinite(calibration.diagnostics.loss) || throw(ArgumentError("the calibration stopped at parameters that cannot be priced: there is no solution to differentiate"))
    return nothing
end
ChainRulesCore.@non_differentiable check_differentiable(::Any)

function ChainRulesCore.rrule(::typeof(solution_variables), vols::AbstractVector, numbers::AbstractVector, calibration::Calibration)
    y, market_pullback = solution_and_pullback(calibration)
    function solution_variables_pullback(ȳ)
        dvols, dnumbers = market_pullback(unthunk(ȳ))
        return (NoTangent(), dvols, dnumbers, NoTangent())
    end
    return y, solution_variables_pullback
end
# The solution, and the function from its cotangent to those of the quotes and of the other numbers: the ChainRules rule of ImplicitDifferentiation, which never uses the config
# since the backends are given.
struct NoModesConfig <: ChainRulesCore.RuleConfig{Union{ChainRulesCore.NoForwardsMode, ChainRulesCore.NoReverseMode}} end
function solution_and_pullback(calibration)
    check_differentiable(calibration)
    (y, _), pullback = ChainRulesCore.rrule(NoModesConfig(), implicit_solution(calibration), calibration_inputs(calibration.loss_cache))
    n = length(calibration.loss_cache.vols)
    function market_pullback(ȳ)
        dx = unthunk(pullback((ȳ, NoTangent()))[2])
        return dx[1:n], Array(dx[(n+1):end])
    end
    return y, market_pullback
end

# The implicit function of a calibration, for one derivative of it. The chunk of the Hessian of the loss is fixed: with one chosen from length(y) at run time its matrix, the linear
# solve and the solution were not inferred (#103). implicit_function is a function of its own, as gradient_as: the backend of the variables is one of two types, and here each has a method.
function implicit_solution(calibration)
    return implicit_function(calibration, calibration.settings.implicit_backends.x, fixed_chunk_backend(last(hessian_backends(calibration)), calibration.model, calibration.variables))
end
function implicit_function(calibration, backend_x, backend_y)
    linear_solver = CheckedHessianSolver(nameof(typeof(calibration.loss_cache.plan.method)), hash(calibration.variables))
    return ImplicitFunction(solution_solver(calibration, backend_y), linear_conditions; representation = MatrixRepresentation(), linear_solver = linear_solver, backends = (x = backend_x, y = backend_y))
end
ChainRulesCore.@non_differentiable implicit_solution(::Any)

# The byproduct of the solver: the conditions ∇ᵧL(y, x) = 0 to first order around the solution (y₀, x₀) (#49, #75). g₀ is the gradient there, by the backend of the conditions, and
# H = ∇²ᵧL. B = ∂ₓ∇ᵧL has a column per input: a Matrix on the host and an array of the device with quotes on the device (#50), where its product with the inputs is reduced to
# host numbers (inputs_term).
struct LinearInputs{V, X, M, T}
    x0::V
    y0::X
    B::M
    H::Matrix{T}
    g0::X
end
# The solver of the implicit function: the solution is known, at the inputs of the calibration. Q is the type of its byproduct.
struct SolutionSolver{Q, calibrationType <: Calibration, backendType <: ADTypes.AbstractADType}
    calibration::calibrationType
    variables_backend::backendType
end
function solution_solver(calibration::Calibration, backend_y)
    (; variables, loss_cache) = calibration
    T = eltype(variables)
    Q = LinearInputs{typeof(loss_cache.vols), typeof(variables), typeof(similar(loss_cache.vols, T, 0, 0)), T}
    return SolutionSolver{Q, typeof(calibration), typeof(backend_y)}(calibration, backend_y)
end
(s::SolutionSolver{Q})(inputs::AbstractVector{<:Real}) where {Q} = copy(s.calibration.variables), linear_inputs(Q, s.calibration, s.variables_backend)

# B: the errors are σ_model(y) - vols, so with J the Jacobian of the errors in the variables at the solution its columns in the quotes are -Jᵀ exactly; those of the spot, the dividends
# and the rates come from market_columns. H: the derivative of the gradient of the conditions, once for every derivative at these inputs. Left to ImplicitDifferentiation it was computed
# again for each chunk of ForwardDiff and by each gradient (D-036).
function linear_inputs(::Type{Q}, calibration, variables_backend) where {M, Q <: LinearInputs{<:Any, <:Any, M}}
    (; model, parametrization, loss_cache, settings, variables) = calibration
    errors(z) = quote_errors(parametrization.to_params(z), model, loss_cache, loss_cache.vols)
    J = DI.jacobian(errors, fixed_chunk_backend(settings.polish_backend, model, variables), variables)
    B = hcat(convert(M, .-permutedims(J)), convert(M, market_columns(calibration, nested_backends(default_backend(), default_backend(), eltype(variables))...)))
    g(z) = loss_gradient(calibration, loss_cache, loss_cache.vols, z)
    return Q(calibration_inputs(loss_cache), copy(variables), B, DI.jacobian(g, variables_backend, variables), g(variables))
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
function market_columns(calibration, inner, outer)
    (; model, parametrization, loss_cache, variables) = calibration
    (; S0, dividends, rates, vols, surface) = loss_cache
    ranges = quote_ranges(surface.K)
    function products(z)
        params = parametrization.to_params(z)
        errors(t) = quote_errors(both_levels(params, t, vols), model, with_market_numbers(loss_cache, S0 * (1 + t[1]), dividends .+ t[2], rates .+ t[3]), vols)
        e, E = DI.value_and_jacobian(errors, inner, zeros(market_level(eltype(variables), z, vols), 3))
        return [sum(view(e, r) .* view(E, r, k)) for k = 1:3 for r in ranges]
    end
    # variables × maturities × directions
    D = reshape(permutedims(DI.jacobian(products, outer, variables)), length(variables), length(ranges), 3)
    return hcat(sum(D[:, :, 1]; dims = 2) ./ S0, D[:, :, 2], D[:, :, 3])
end
# The backends of the inner and the outer derivative. Finite differences for both (without ForwardDiff): central, and an outer
# step far above the noise ~eps^(2/3) of the inner one, which the default step, ~sqrt(eps), would divide: eps^(1/4), a
# relative error of 3e-6 (Variance Gamma on DAX, LewisMethod(100, 4001)) that is truncation still, 1.8e-5 at 3e-4.
nested_backends(inner::ADTypes.AbstractADType, outer::ADTypes.AbstractADType, ::Type) = inner, outer
function nested_backends(::ADTypes.AutoFiniteDiff, ::ADTypes.AutoFiniteDiff, ::Type{T}) where {T}
    step = sqrt(sqrt(eps(T)))
    return ADTypes.AutoFiniteDiff(; fdjtype = Val(:central)), ADTypes.AutoFiniteDiff(; fdjtype = Val(:central), relstep = step, absstep = step)
end

# Those of the Hessian of the loss: of its gradient and of the derivative of that
hessian_backends((; settings, variables)) = nested_backends(settings.conditions_backend, settings.implicit_backends.y, eltype(variables))

# ∇ᵧL(y) for L = ½‖errors‖², in the variables y of the parametrization, by the backend of the conditions
# (linear_inputs differentiates it again, with the backend of the variables: nested differentiation), with the ForwardDiff
# chunk fixed by the number of parameters (fixed_chunk_backend): without it the chunk comes from
# length(y) at run time and the conditions were not inferred (`Any`). fixed_chunk_backend keeps the given backend when a
# parametrization changes the number of variables, a branch whose gradient is not inferred: the gradient is a vector like
# y, converted and asserted, so that the conditions are inferred either way. Enzyme's forward mode returns an
# array of its own (Enzyme.TupleArray), which DifferentiationInterface passes on by design
# (JuliaDiff/DifferentiationInterface.jl#754): the conversion makes it a Vector like y (a no-op for the other backends).
function loss_gradient(calibration, loss_data, vols, y::AbstractVector)
    (; model, parametrization) = calibration
    L(z) = half_squared_errors(parametrization.to_params(z), model, loss_data, vols)
    return gradient_as(gradient_type(y), L, fixed_chunk_backend(first(hessian_backends(calibration)), model, y), y)
end
# A function of its own: the backend is one of two types (fixed_chunk_backend), and here each has a method, inferred with the fixed
# chunk. Converted in loss_gradient, the gradient was `Any` for both, a run-time dispatch at every evaluation (#103).
gradient_as(::Type{G}, L, backend, y) where {G} = convert(G, DI.gradient(L, backend, y))::G
gradient_type(::Vector{T}) where {T} = Vector{T}
gradient_type(::AbstractVector) = AbstractVector

# The conditions, linear: c(x, y) = g₀ + H (y - y₀) + B (x - x₀). ImplicitDifferentiation evaluates them and their derivatives at the
# solution only, where they are those of ∇ᵧL(y, x), exact (the Σ eᵢ∇²eᵢ term of H included). No pricing is differentiated by the backend of
# the caller, in the inputs (one pushforward through the pricing each for Bw and Bᵀz, 1.5 s of a 2.9 s VJP in #34) or in the variables.
linear_conditions(inputs::AbstractVector{<:Real}, y::AbstractVector{<:Real}, z::LinearInputs) = z.g0 .+ z.H * (y .- z.y0) .+ inputs_term(z.B, inputs .- z.x0)
# B (x - x₀): a matrix-vector product on the host; on the device one reduction per variable, each a number on the
# host like the gradient part, as the loss on the device is (#50)
inputs_term(B::Matrix, dx::AbstractVector) = B * dx
inputs_term(B::AbstractMatrix, dx::AbstractVector) = [sum(view(B, i, :) .* dx) for i in axes(B, 1)]

# ImplicitDifferentiation's direct solver, after a check of the matrix it factorizes: the Hessian of the loss at the solution, in
# the variables. A solution is a minimum, so a Hessian with a negative eigenvalue says that the second derivatives of the
# prices are not those of the loss that was minimised, and the sensitivities were then wrong by any factor without a sign of it
# (#88: NIG with CosMethod(256), before FinancialFFT 0.11.5). A warning, once per solution (the matrix is built for every
# chunk of ForwardDiff); p × p, so it costs nothing.
struct CheckedHessianSolver <: AbstractSolver
    method::Symbol
    solution::UInt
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
    smallest < -sqrt(eps(typeof(largest))) * abs(largest) && @warn "calibrate: the Hessian of the loss at the calibrated parameters has a negative eigenvalue ($smallest, the largest is $largest), so these derivatives are not reliable. The pricing method ($(solver.method)) is probably too coarse for the model: more terms, or a tolerance such as CosMethod(1e-6)." maxlog = 1 _id = Symbol(:negative_eigenvalue_, solver.solution)
    return nothing
end

# How many levels of derivatives a number type has, dual numbers of dual numbers two
derivative_levels(::Type{<:PlainNumber}) = 0
derivative_levels(::Type{T}) where {T} = 1 + derivative_levels(typeof(primal_value(zero(T))))
# The variables of the solution at inputs x with more than one level. The conditions of the implicit function are linear, their H and B constants, so it has first derivatives only.
# Here Newton's iteration on ∇ᵧL(y, x) = 0 from the solution, with the Hessian of the solution kept: the gradient there vanishes in the values, and each
# iteration makes one more order of the derivatives right.
function newton_variables(x::AbstractVector{T}, calibration, levels) where {T}
    (; model, loss_cache) = calibration
    n, m = length(loss_cache.vols), length(loss_cache.rates)
    numbers = Array(x[(n+1):end])
    at_x = with_market_numbers(loss_cache, numbers[1], numbers[2:(m+1)], numbers[(m+2):end])
    y0 = calibration.variables
    H = lu(DI.jacobian(y -> loss_gradient(calibration, loss_cache, loss_cache.vols, y), fixed_chunk_backend(last(hessian_backends(calibration)), model, y0), y0))
    y = convert(Vector{T}, y0)
    for _ = 1:levels
        y = y .- H \ loss_gradient(calibration, at_x, x[1:n], y)
    end
    return y
end
