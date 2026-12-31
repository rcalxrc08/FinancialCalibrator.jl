# The derivatives of calibrate in the market: the quotes, the spot, the dividends and the zero rates (#75, #129, D-038). The optimizer is not differentiated: at its solution y* the gradient
# of the loss vanishes, ∇ᵧL(y*, x) = 0, and by the implicit function theorem ∂y*/∂x = -(∂ᵧ∇ᵧL)⁻¹ ∂ₓ∇ᵧL, from derivatives at y* only (SolutionDerivatives). Two products with them
# are all that the rules of solution_variables need: solution_tangent for ForwardDiff's dual numbers and Enzyme's forward mode, solution_cotangents for the reverse packages.

# What calibrate differentiates: the variables of the solution, as a function of the quotes and of the other numbers of the market (curve_numbers), two arguments
# so that either can be a constant. For plain numbers the solution that calibrate has just found. Dual numbers go through solution_tangent here, the reverse
# packages and Enzyme through a rule for this function: the ChainRules one below, those of Enzyme and Mooncake in the extensions.
function solution_variables(vols::AbstractVector, numbers::AbstractVector, calibration::Calibration)
    T = promote_type(eltype(vols), eltype(numbers))
    levels = derivative_levels(T)
    levels == 0 && return copy(calibration.variables)
    check_differentiable(calibration)
    # the backend of the variables is one of two types (fixed_chunk_backend): with the type of the result the calibrated model is inferred
    V = Vector{promote_type(T, eltype(calibration.variables))}
    levels == 1 || return convert(V, newton_variables(vols, numbers, calibration, levels))::V
    # the derivatives in what has dual numbers only
    derivatives = solution_derivatives(calibration, Val(!(eltype(vols) <: PlainNumber)), Val(!(eltype(numbers) <: PlainNumber)))
    (; loss_cache, variables) = calibration
    return convert(V, variables .+ solution_tangent(derivatives, vols .- loss_cache.vols, numbers .- market_numbers(loss_cache)))::V
end
# The spot, then the dividend and the rate of each maturity, on the host. A comprehension with the conversion inside: Zygote rejects the mutation of a typed one.
function curve_numbers(und, rate, T)
    m = length(T)
    S = promote_type(typeof(und.S0), typeof(implied_dividend(und, T[1])), typeof(zero_rate_to(rate, T[1])))
    return [convert(S, i == 1 ? und.S0 : i <= m + 1 ? implied_dividend(und, T[i-1]) : zero_rate_to(rate, T[i-m-1])) for i = 1:(2*m+1)]
end
# those of a calibration
market_numbers((; S0, dividends, rates)) = [S0; dividends; rates]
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
# The solution, and the function from its cotangent to those of the quotes and of the other numbers, for the ChainRules and the Mooncake rules
function solution_and_pullback(calibration)
    check_differentiable(calibration)
    derivatives = solution_derivatives(calibration, Val(true), Val(true))
    return copy(calibration.variables), dy -> solution_cotangents(derivatives, dy)
end

# The derivatives of the loss at a solution, once for every derivative of it (D-036): the factors of its Hessian H = ∇²ᵧL, the Jacobian J of the errors σ_model(y) - vols in the
# variables, where the quotes live, and the mixed derivatives M = ∂²L/∂y∂numbers, on the host. The errors are linear in the quotes, so the mixed derivatives in them are -Jᵀ
# exactly: dy = H⁻¹(Jᵀ dvols - M dnumbers). J or M is `nothing` where no derivative in the quotes or in the numbers is asked.
struct SolutionDerivatives{T, quotesType, numbersType}
    H::LU{T, Matrix{T}, Vector{Int}}
    J::quotesType
    M::numbersType
end
solution_derivatives(calibration, in_quotes::Val, in_numbers::Val) = SolutionDerivatives(solution_hessian(calibration), errors_jacobian(calibration, in_quotes), numbers_columns(calibration, in_numbers))

errors_jacobian(calibration, ::Val{false}) = nothing
function errors_jacobian(calibration, ::Val{true})
    (; model, parametrization, loss_cache, settings, variables) = calibration
    errors(z) = quote_errors(parametrization.to_params(z), model, loss_cache, loss_cache.vols)
    # on the device also with a reverse backend, whose Jacobian is on the host. The backend is one of two types (fixed_chunk_backend): the assertion keeps the solution inferred
    M = typeof(similar(loss_cache.vols, eltype(variables), 0, 0))
    return convert(M, DI.jacobian(errors, fixed_chunk_backend(settings.polish_backend, model, variables), variables))::M
end
numbers_columns(calibration, ::Val{false}) = nothing
function numbers_columns(calibration, ::Val{true})
    T = eltype(calibration.variables)
    return convert(Matrix{T}, market_columns(calibration, nested_backends(default_backend(), default_backend(), T)...))::Matrix{T}
end
# Factorized, after a check
function solution_hessian(calibration)
    (; model, loss_cache, variables) = calibration
    g(z) = loss_gradient(calibration, loss_cache, loss_cache.vols, z)
    M = Matrix{eltype(variables)}
    H = convert(M, DI.jacobian(g, fixed_chunk_backend(last(hessian_backends(calibration)), model, variables), variables))::M
    warn_if_not_minimum(H, calibration)
    return lu(H)
end

# The tangent of the solution, from those of the quotes and of the numbers, and the cotangents of the two from that of the solution
solution_tangent((; H, J, M)::SolutionDerivatives, dvols, dnumbers) = H \ (quotes_term(J, dvols) .- numbers_term(M, dnumbers))
function solution_cotangents((; H, J, M)::SolutionDerivatives, dy)
    w = transpose(H) \ dy
    return quotes_cotangent(J, w), M === nothing ? nothing : -(transpose(M) * w)
end
numbers_term(::Nothing, dnumbers) = false
numbers_term(M, dnumbers) = M * dnumbers
quotes_term(::Nothing, dvols) = false
quotes_term(J::Matrix, dvols) = transpose(J) * dvols
# on the device one reduction per variable, each a number on the host, as the loss is (#50): dvols may be dual numbers, without BLAS
quotes_term(J, dvols) = [sum(view(J, :, k) .* dvols) for k in axes(J, 2)]
quotes_cotangent(::Nothing, w) = nothing
quotes_cotangent(J::Matrix, w) = J * w
quotes_cotangent(J, w) = J * copyto!(similar(J, length(w)), w)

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
hessian_backends((; settings, variables)) = nested_backends(settings.conditions_backend, settings.hessian_backend, eltype(variables))

# ∇ᵧL(y) for L = ½‖errors‖², in the variables y of the parametrization, by the backend of the conditions
# (solution_hessian differentiates it again, with the backend of the variables: nested differentiation), with the ForwardDiff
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

# A solution is a minimum, so a Hessian with a negative eigenvalue says that the second derivatives of the
# prices are not those of the loss that was minimised, and the sensitivities were then wrong by any factor without a sign of it
# (#88: NIG with CosMethod(256), before FinancialFFT 0.11.5). A warning, once per solution; p × p, so it costs nothing.
# Below the rounding of the largest eigenvalue a negative one is a flat direction (Kou on DAX), not a sign of anything.
function warn_if_not_minimum(H, calibration)
    all(isfinite, H) || return nothing
    smallest, largest = extrema(eigvals(Symmetric(H)))
    smallest < -sqrt(eps(typeof(largest))) * abs(largest) && @warn "calibrate: the Hessian of the loss at the calibrated parameters has a negative eigenvalue ($smallest, the largest is $largest), so these derivatives are not reliable. The pricing method ($(nameof(typeof(calibration.loss_cache.plan.method)))) is probably too coarse for the model: more terms, or a tolerance such as CosMethod(1e-6)." maxlog = 1 _id = Symbol(:negative_eigenvalue_, hash(calibration.variables))
    return nothing
end

# How many levels of derivatives a number type has, dual numbers of dual numbers two
derivative_levels(::Type{<:PlainNumber}) = 0
derivative_levels(::Type{T}) where {T} = 1 + derivative_levels(typeof(primal_value(zero(T))))
# The variables of the solution at inputs with more than one level. SolutionDerivatives are constants, so solution_tangent has first derivatives only.
# Here Newton's iteration on ∇ᵧL(y, x) = 0 from the solution, with the Hessian of the solution kept: the gradient there vanishes in the values, and each
# iteration makes one more order of the derivatives right.
function newton_variables(vols, numbers, calibration, levels)
    m = length(calibration.loss_cache.rates)
    T = promote_type(eltype(vols), eltype(numbers))
    # both in one number type, which the order of the levels depends on
    v, t = convert.(T, vols), convert.(T, numbers)
    at_x = with_market_numbers(calibration.loss_cache, t[1], t[2:(m+1)], t[(m+2):end])
    H = solution_hessian(calibration)
    y = convert(Vector{T}, calibration.variables)
    for _ = 1:levels
        y = y .- H \ loss_gradient(calibration, at_x, v, y)
    end
    return y
end
