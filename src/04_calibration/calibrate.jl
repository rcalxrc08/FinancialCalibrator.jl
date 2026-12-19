# The default first stage (#33, #52, D-012): LBFGS with the MoreThuente line search when `autodiff` differentiates,
# Nelder–Mead with finite differences (a gradient there costs a loss per variable). On DAX, recommended method of each
# model, ForwardDiff, the default start and 4 starts scaled by U(0.5, 1.5) (2026-12-08): LBFGS reaches the best optimum
# from all 30 starts of the six smooth models, 1.5–3x faster than Nelder–Mead (Kou 1.3x slower), and Nelder–Mead misses
# 3 of 5 Kou starts (+10%); on the mixture of three lognormals Nelder–Mead ends 2.7% above the others. HagerZhang, LBFGS's
# own line search, took up to 1216 losses on the mixture (MoreThuente at most 131) and 2.5x the losses in Float32
# (#52). DefaultOptimizer only stands for that choice; first_stage resolves it.
struct DefaultOptimizer <: Optim.AbstractOptimizer end
# Built once: a default argument is evaluated in the body of the method that a reverse mode backend traces, and
# NelderMead() builds a Dict of its keywords, whose constructor has a try/catch on Julia 1.10, which Mooncake cannot
# differentiate. All are immutable.
const DEFAULT_OPTIMIZER = DefaultOptimizer()
const GRADIENT_FIRST_STAGE = LBFGS(linesearch = Optim.LineSearches.MoreThuente())
const DERIVATIVE_FREE_FIRST_STAGE = NelderMead()
first_stage(opt_method::Optim.AbstractOptimizer, autodiff) = opt_method
first_stage(::DefaultOptimizer, autodiff) = GRADIENT_FIRST_STAGE
first_stage(::DefaultOptimizer, ::ADTypes.AutoFiniteDiff) = DERIVATIVE_FREE_FIRST_STAGE
# The default options hand over to the polish: the optimizer stops once its simplex (or gradient) is below 1e-6, and the
# Levenberg–Marquardt polish converges from there in a few steps. Optim's default, 1e-8, made the optimizer crawl to a
# point the polish would reach anyway: on DAX the same optimum for the seven models tried, Kou 2.7 s -> 1.4 s, Merton
# 0.9 s -> 0.6 s (#22). Without the polish the default is Optim's own (FULL_OPTIONS).
const DEFAULT_OPTIONS = Optim.Options(g_tol = 1e-6)
const FULL_OPTIONS = Optim.Options()
# At most this many restarts of the optimizer from an optimum where the methods sized from a tolerance were widened.
const MAX_RESIZES = 3

"""
    calibrate(model, und, pricing_method, mktData::MarketData, opt_method = LBFGS(linesearch = MoreThuente()), opt_options = Optim.Options(g_tol = 1e-6); parametrization = default_parametrization(model), autodiff, polish = true, polish_backend, min_vega = 1e-3, verbose = false)

Calibrate the parameters of `model` to the implied volatility surface in `mktData`. Each smile is priced with
`pricing_method`, any `FinancialMonteCarlo.AbstractMethod`: a FinancialFFT method such as `CarrMadanMethod`,
`AnalyticMethod()` for models with a closed form, a `MonteCarloConfiguration` or a VibratoMonteCarlo method. Its execution
mode moves to `CudaMode` when the strikes of `mktData` are on the GPU. Only out of the money options are priced: puts
below the forward, calls above it; and only the quotes whose Black–Scholes vega at the quoted volatility is at least
`min_vega * S0`, whose prices are well above the accuracy of a numerical method. `ModelVolatility` is shaped as
`mktData.Volatility`, a smile per maturity, and `NaN` at the quotes left out.

The loss (`FinancialCalibrator.loss`), half the sum of the squared volatility errors, is minimized with the Optim
optimizer `opt_method` (by default `LBFGS(linesearch = MoreThuente())`, with gradients from `autodiff`, or `NelderMead()`
when `autodiff` is `AutoFiniteDiff()`, the default without ForwardDiff loaded) and
settings `opt_options` (iterations, time limit, tolerances, ...), starting from the current parameters of `model`, over
the variables of `parametrization` (see [`Parametrization`](@ref); by default [`default_parametrization`](@ref), on
which every point is a valid model). The default options stop the optimizer at a tolerance of 1e-6 and leave the rest to
the polish; with `polish = false` the default is Optim's own `Optim.Options()`. To start from a previous solution, pass
the model with those parameters (`FinancialMonteCarlo.set_parameters!(model, p)`); a
gradient-based optimizer gets its gradients from `autodiff` (an ADTypes backend). With `polish = true` the result is then
refined by Levenberg–Marquardt on the volatility errors (their Jacobian by `polish_backend`, an ADTypes backend through
DifferentiationInterface), so that the calibration ends where
the gradient of the loss vanishes, not where the tolerances of `opt_method` stopped it: the calibrated parameters are then
a smooth function of the quotes, which the implicit function theorem can differentiate. Nothing is printed unless
`verbose = true`.
"""
function calibrate(model::FinancialMonteCarlo.BaseProcess, und::FinancialMonteCarlo.AbstractUnderlying, pricing_method::FinancialMonteCarlo.AbstractMethod, mktData::MarketData, opt_method::Optim.AbstractOptimizer = DEFAULT_OPTIMIZER, opt_options::Optim.Options = DEFAULT_OPTIONS; min_vega::Real = 1e-3, kwargs...)
    # what does not depend on the parameters is built once, not at every evaluation of the loss
    return calibrate_cached(model, pricing_method, mktData, loss_cache(model, und, pricing_method, mktData; min_vega = min_vega), opt_method, opt_options; kwargs...)
end

function calibrate_cached(model::FinancialMonteCarlo.BaseProcess, pricing_method::FinancialMonteCarlo.AbstractMethod, mktData::MarketData, cache, opt_method::Optim.AbstractOptimizer, opt_options::Optim.Options; parametrization::Parametrization = default_parametrization(model), kwargs...)
    x, e, result, iterations, loss_calls = optimal_variables_and_errors(model, pricing_method, mktData, cache, opt_method, opt_options, parametrization; kwargs...)
    warn_if_stopped_by_limit(result)
    converged = Optim.converged(result)
    # Everything in the float type P of the parameters, which may differ from that of the quotes (a Float64 model on
    # Float32 quotes): the value and the model volatilities are built in P, as the Matrix{P} of the surface before #25
    OptimalParameters = parametrization.to_params(x)
    P = eltype(OptimalParameters)
    OptimalParam = convert(Vector{P}, OptimalParameters)
    # shaped as the surface, on the host: a smile per maturity (#25), NaN at the quotes left out
    ModelVolatility = VectorOfArrays(fill(P(NaN), length(flat_values(mktData.Volatility))), copy(mktData.Volatility.elem_ptr), copy(mktData.Volatility.kernel_size), ArraysOfArrays.no_consistency_checks)
    e === nothing && return CalibratedData(OptimalParam, P(Inf), ModelVolatility, converged, iterations, loss_calls)
    # the value and the model volatilities from the errors at the optimum, which the polish has already computed: the
    # surface is not priced again (#22). The errors are maturity by maturity, in the order of the positions of the
    # cache in the flat quotes.
    positions = cache.flat.positions
    flat_values(ModelVolatility)[positions] = Array(flat_values(mktData.Volatility)[positions]) .+ Array(e)
    return CalibratedData(OptimalParam, P(sum(abs2, e) / 2), ModelVolatility, converged, iterations, loss_calls)
end

# A warning when the optimizer stopped at its iteration or time limit (#46): calibrate returned an ordinary result after
# LBFGS spent its 1000 iterations and 49486 losses (73 s) on Kou with CosMethod(256) on DAX, whose accuracy was lost
# along the path (#10, FinancialFFT#101). Many losses per iteration are a line search that gets wrong derivatives.
function warn_if_stopped_by_limit(result)
    code = Optim.termination_code(result)
    code == Optim.TerminationCode.Iterations || code == Optim.TerminationCode.Time || return nothing
    iterations, loss_calls = Optim.iterations(result), Optim.f_calls(result)
    limit = code == Optim.TerminationCode.Iterations ? "iteration limit" : "time limit"
    hint = loss_calls > 20 * max(iterations, 1) ? " Many evaluations per iteration point to a line search with wrong derivatives: an inaccurate pricing method (see the method sizes in the docs)." : ""
    @warn "calibrate: the optimizer stopped at its $limit ($iterations iterations, $loss_calls evaluations of the loss) without converging.$hint"
    return nothing
end

# The minimizer, in the variables of the parametrization: the optimizer, then the Levenberg–Marquardt polish.
# Inferred (the result of optimize and the polish): Enzyme's rules for the implicit function need the solver of
# calibrated_parameters inferred, they check the type of the shadow against the type of the result.
optimal_variables(args...; kwargs...) = first(optimal_variables_and_errors(args...; kwargs...))

# The minimizer, the volatility errors there (`nothing` if they cannot be priced), so that calibrate needs no other
# pricing of the surface, the result of the last run of the optimizer, and the iterations and losses of all its runs.
# With the default options and no polish, Optim runs with its own tolerances (FULL_OPTIONS).
function optimal_variables_and_errors(model, pricing_method, mktData::MarketData, cache, opt_method::Optim.AbstractOptimizer, opt_options::Optim.Options, parametrization::Parametrization; autodiff::ADTypes.AbstractADType = default_backend(), polish::Bool = true, polish_backend::ADTypes.AbstractADType = default_backend(), verbose::Bool = false)
    to_params = parametrization.to_params
    # where the methods sized so far (a grid from a tolerance, #47) cannot price x, they are widened to x and the loss is
    # evaluated again: an Inf vertex stops Nelder–Mead at once (Heston on DAX with LewisMethod(1e-6), 7 losses)
    function loss_function(x::AbstractVector{<:Real})
        value = loss(to_params(x), model, pricing_method, mktData, cache)
        isinf(value) && resize_methods!(cache, model, to_params(innermost_value.(x))) && return loss(to_params(x), model, pricing_method, mktData, cache)
        return value
    end
    errors(x) = quote_errors(to_params(x), model, pricing_method, mktData, cache, flat_values(mktData.Volatility))
    options = !polish && opt_options === DEFAULT_OPTIONS ? FULL_OPTIONS : opt_options
    # the first stage, then the polish from the errors where it stopped, or nothing if they cannot be priced there (#38):
    # then the polish is skipped, as without it, and calibrate returns the Inf result in both cases
    # (local: the names of the enclosing function, reassigned there, would otherwise be boxed and the solver not inferred)
    function first_stage_and_polish(x_start)
        local x, e, result
        result = optimize(loss_function, x_start, first_stage(opt_method, autodiff), options; autodiff = autodiff)
        x = result.minimizer
        e = numerical_or_nothing(errors, x)
        x, e = polish && e !== nothing ? levenberg_marquardt_and_errors(errors, x, e; backend = fixed_chunk_backend(polish_backend, model, x)) : (x, e)
        return x, e, result
    end
    x, e, result = first_stage_and_polish(parametrization.from_params(FinancialMonteCarlo.get_parameters(model)))
    iterations, loss_calls = Optim.iterations(result), Optim.f_calls(result)
    # A method that chose its size from a tolerance at the start (#47, #55) is checked at the optimum: where it no longer
    # meets the tolerance it is chosen there again, and the first stage and the polish run again from there. A COS method
    # with too few terms is inaccurate without an Inf loss to widen it on the way, and the polish alone stayed where they
    # had led the first stage: Kou on DAX with CosMethod(1e-6), whose range widens towards its optimum (FinancialFFT#101),
    # ended with a loss 0.06% above that of choosing the terms at every pricing; with the first stage again, at it.
    # Bounded: the sizes only grow.
    for _ = 1:MAX_RESIZES
        (e !== nothing && resize_methods!(cache, model, to_params(x))) || break
        verbose && println("method sizes chosen again at the optimum: the first stage runs again from there")
        x, e, result = first_stage_and_polish(x)
        iterations += Optim.iterations(result)
        loss_calls += Optim.f_calls(result)
    end
    if verbose
        println(result)
        println("loss after the polish: ", e === nothing ? Inf : sum(abs2, e) / 2)
    end
    return x, e, result, iterations, loss_calls
end

# errors(x), or nothing where the parameters cannot be priced
function numerical_or_nothing(errors, x)
    try
        return errors(x)
    catch err
        numerical_failure(err) || rethrow()
        return nothing
    end
end

# J, JᵀJ and Jᵀe at x (e the residuals there): the products on the device of J, the p × p system on the host.
# (errors only passed on: without the type parameter Julia compiles this for ::Function, and DI.jacobian dispatches at
# run time)
function normal_equations(errors::F, prep, backend, x, e) where {F}
    J = DI.jacobian(errors, prep, backend, x)
    return J, Array(transpose(J) * J), Array(transpose(J) * e)
end
# The same, or nothing where the Jacobian cannot be computed although the residuals can: at a point where the
# parametrization saturates the dual numbers leave the domain of the model. ForwardDiff 1 compares duals with their
# partials at a boundary, so a probability 1/(1 + e^{-x}) that underflows to 0 with NaN partials fails `0 <= p` (Kou), and
# mixture weights summing to 1 in value with a positive partial fail `sum <= 1` (#33: Kou from its start without a
# first stage, a mixture of three lognormals on DAX after Nelder–Mead). Then there is no direction: the polish stops,
# as for a Jacobian that is not finite.
function normal_equations_or_nothing(errors::F, prep, backend, x, e) where {F}
    try
        return normal_equations(errors, prep, backend, x, e)
    catch err
        numerical_failure(err) || rethrow()
        @debug "levenberg_marquardt: no Jacobian at x, the polish stops" x exception = err
        return nothing
    end
end

# Whether a step from the residuals e to e_new is accepted, with J the Jacobian and g = Jᵀe at the current point, and
# the gradient phase: `nothing` until a step is accepted on the gradient, then the sum of squares where the phase began
# and the last gradient accepted (each norm of Jᵀe_new with the J of its own step).
# Returns (accepted, phase). Outside the phase a step is accepted if it decreases the sum of squares, computed as
# Σ (e_new - e)(e_new + e), without the cancellation of |e_new|² - |e|²; or else, starting the phase, if it leaves the
# sum within sqrt(eps) (relative) and halves the gradient (Jᵀe_new, with the same J). In the phase every step must halve
# the last gradient accepted and keep the sum within sqrt(eps) of where the phase began.
# Why: near the optimum the decrease a step promises is far below the noise of the residuals. On DAX with Black-Scholes
# and GPU quotes, -6e-18 against changes of ±1e-15 from the implied volatilities (inverted to ~1e-14): tested on the
# values alone, the polish stopped where the noise hid the decrease, 9e-10 (relative) short of the optimum, with a
# gradient of 2e-8, which is resolved far better (noise ~1e-13). Why the phase: a step accepted on the gradient may
# raise the sum a little, and the next one could then be accepted on a noisy "decrease"; with a FiniteDiff Jacobian the
# two alternated for all the iterations (a random walk, 10 times slower). In the phase the gradient only halves, so the
# polish stops after a few steps, at the noise of the gradient; halving the last gradient accepted, not g, which comes
# from a new Jacobian at every step (a FiniteDiff Jacobian made g jump, and the phase walked as well).
function step_accepted(e, e_new, J, g, phase)
    S = sum(abs2, e)
    tolerance = sqrt(eps(typeof(S)))
    gradient = norm(transpose(J) * e_new)
    if phase === nothing
        change = sum((e_new .- e) .* (e_new .+ e))
        change < 0 && return true, phase
        change <= tolerance * S && gradient < norm(g) / 2 && return true, (S = S, gradient = gradient)
        return false, phase
    end
    sum(abs2, e_new) <= (1 + tolerance) * phase.S && gradient < phase.gradient / 2 && return true, (S = phase.S, gradient = gradient)
    return false, phase
end

# Levenberg–Marquardt on the residuals `errors(x)`, from `x`: (JᵀJ + μ diag(JᵀJ)) δ = -Jᵀe, with μ divided after a step
# that decreases the sum of squares, which is accepted, and multiplied after one that does not (or whose parameters are
# invalid: `errors` throws), which is rejected.
# When J lives on the GPU, the products JᵀJ and Jᵀe are computed there and only the p × p system comes to the host: a
# p × p solve on the device is a cuSOLVER factorization whose launches cost more than the copy of p² + p numbers, and
# copying J itself costs n × p. Mean time of one step, NVIDIA MX150, 1000 repetitions (products on the device and solve
# on the host / everything on the host after copying J / everything on the device):
#   n × p = 108 × 6 (the DAX surface, Heston):  412 / 161 / 1489 μs
#   n × p = 1000 × 6:                           518 / 1174 / 2322 μs
#   n × p = 10000 × 8:                          787 / 1720 / 1459 μs
# Copying J wins only on small surfaces, by less than 0.3 ms per step; a step also prices the surface once (the trial
# point) and differentiates it, which takes from tens to hundreds of milliseconds, so the choice is the one that does not
# degrade with the number of quotes.
# Exceptions of the residuals at `x` itself, where the optimizer stopped, propagate: they are not a matter of the step (a
# Jacobian that cannot be computed there, or after an accepted step, stops the polish: normal_equations_or_nothing).
# Type stability: the result has the type of `x` (Enzyme's rules for calibrated_parameters need the solver inferred).
# It used to be `Any`: `DI.jacobian(errors, backend, x)` unprepared lets ForwardDiff choose its chunk from `length(x)`,
# a run-time value, so the chunk, the dual numbers and the Jacobian are not inferred; the step δ = -(A + μD) \ g
# inherited that, and `x = x + δ` made the variables `Any` from the first accepted step, so the result was `Any`.
levenberg_marquardt(errors, x::AbstractVector{<:Real}; kwargs...) = first(levenberg_marquardt_and_errors(errors, x; kwargs...))

# The polish and the residuals at its end point.
levenberg_marquardt_and_errors(errors, x::AbstractVector{<:Real}; kwargs...) = levenberg_marquardt_and_errors(errors, x, errors(x); kwargs...)
# e: the residuals at x, already computed by the caller
function levenberg_marquardt_and_errors(errors, x::AbstractVector{T}, e; backend::ADTypes.AbstractADType = default_backend(), iterations::Integer = 100, μ::Real = 1e-2, xtol::Real = 1e-12) where {T <: Real}
    # The Jacobian is prepared once (not at every step). Its type, and the loop, are inferred when the backend fixes the
    # chunk (calibrate passes fixed_chunk_backend, #36); a ForwardDiff backend without a chunk size picks it from
    # length(x) at run time. For that case the trial point is written into an array of the type of x: the variables
    # keep their type whatever the type of the step. x and x_trial swap at each accepted step, hence the copy: the caller's array is
    # not overwritten.
    x = copy(x)
    prep = DI.prepare_jacobian(errors, backend, x)
    x_trial = similar(x)
    # the Jacobian and the normal equations at x, recomputed only when a step is accepted: a rejected step leaves x
    equations = normal_equations_or_nothing(errors, prep, backend, x, e)
    equations === nothing && return x, e
    J, A, g = equations
    phase = nothing   # the gradient phase, see step_accepted
    rejections = 0    # in a row
    for _ = 1:iterations
        # a Jacobian that is not finite (an overflow in the derivatives of the pricer) gives no direction: stop here
        all(isfinite, A) && all(isfinite, g) || break
        D = Diagonal(max.(diag(A), eps(T) * maximum(diag(A))))
        δ = -((A + μ * D) \ g)
        x_trial .= x .+ δ
        e_new = try
            errors(x_trial)
        catch err
            numerical_failure(err) || rethrow()
            @debug "levenberg_marquardt: invalid step, rejected" x δ exception = err
            nothing
        end
        accepted, phase = e_new === nothing || !all(isfinite, e_new) ? (false, phase) : step_accepted(e, e_new, J, g, phase)
        if accepted
            rejections = 0
            x, x_trial, e, μ = x_trial, x, e_new, μ / 3
            norm(δ) <= xtol * (1 + norm(x)) && break
            equations = normal_equations_or_nothing(errors, prep, backend, x, e)
            equations === nothing && break
            J, A, g = equations
        else
            # no step decreases the loss: the rounding floor of the volatilities. A larger μ only shortens the step, so
            # a rejected step already below the tolerance ends the polish (it took 25 more rejections to reach μ > 1e12)
            norm(δ) <= xtol * (1 + norm(x)) && break
            # at the rounding floor the steps are still ~1e-9, far above xtol, and μ, divided by 3 at every accepted
            # step, took ~30 rejections to pass 1e12 (#37): stop after three rejections in a row once the decrease that
            # the linear model promises, -(gᵀδ + δᵀAδ / 2), is below the resolution sqrt(eps) of the loss
            rejections += 1
            rejections >= 3 && -(dot(g, δ) + dot(δ, A * δ) / 2) <= sqrt(eps(T)) * sum(abs2, e) / 2 && break
            μ *= 4
            μ > 1e12 && break
        end
    end
    return x, e
end
