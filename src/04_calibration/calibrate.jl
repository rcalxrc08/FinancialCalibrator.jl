# The default first stage (#33, #52, D-012): LBFGS with the MoreThuente line search when `autodiff` differentiates,
# Nelder–Mead with finite differences (a gradient there costs a loss per variable). On DAX, recommended method of each
# model, ForwardDiff, the default start and 4 starts scaled by U(0.5, 1.5) (2026-12-08): LBFGS reaches the best optimum
# from all 30 starts of the six smooth models, 1.5–3x faster than Nelder–Mead (Kou 1.3x slower), and Nelder–Mead misses
# 3 of 5 Kou starts (+10%); on the mixture of three lognormals Nelder–Mead ends 2.7% above the others. HagerZhang, LBFGS's
# own line search, took up to 1216 losses on the mixture (MoreThuente at most 131) and 2.5x the losses in Float32
# (#52). DefaultOptimizer only stands for that choice; first_stage resolves it.
struct DefaultOptimizer <: Optim.AbstractOptimizer end
# Built once: a default argument is evaluated in the body of the method that a reverse mode backend traces, and
# NelderMead() builds a Dict of its keywords, nothing to differentiate. All are immutable.
const DEFAULT_OPTIMIZER = DefaultOptimizer()
const DERIVATIVE_FREE_FIRST_STAGE = NelderMead()
# T: the type of the variables. The line search ends where its interval is sqrt(eps(T)) (relative), or after as many evaluations as halvings
# take it there, 12 in Float32 and 26 in Float64: with the 1e-8 of LineSearches, below eps(Float32), it bisected the rounding of the loss (D-030).
gradient_first_stage(::Type{T}) where {T} = LBFGS(linesearch = Optim.LineSearches.MoreThuente(x_tol = Float64(sqrt(eps(T))), maxfev = ceil(Int, -log2(eps(T)) / 2)))
first_stage(opt_method::Optim.AbstractOptimizer, autodiff, ::Type) = opt_method
first_stage(::DefaultOptimizer, autodiff, ::Type{T}) where {T} = gradient_first_stage(T)
first_stage(::DefaultOptimizer, ::ADTypes.AutoFiniteDiff, ::Type) = DERIVATIVE_FREE_FIRST_STAGE
# The default options hand over to the polish: the optimizer stops once its simplex (or gradient) is below 1e-6, and the
# Levenberg–Marquardt polish converges from there in a few steps. Optim's default, 1e-8, made the optimizer crawl to a
# point the polish would reach anyway: on DAX the same optimum for the seven models tried, Kou 2.7 s -> 1.4 s, Merton
# 0.9 s -> 0.6 s (#22). Without the polish the default is Optim's own (FULL_OPTIONS).
const DEFAULT_OPTIONS = Optim.Options(g_tol = 1e-6)
const FULL_OPTIONS = Optim.Options()
# The default options with what the type T of the variables resolves (D-030): in Float32 the gradient of the loss is not known to 1e-6, nor are
# the losses of a simplex, so an optimizer went on among values that differ by rounding only. It stops too where two iterations in a row
# change the loss by less than its rounding, measured at 250 to 2000 eps (relative) on DAX with the Fourier methods, and Nelder–Mead where
# its simplex is not resolved. In Float64 (4.5e-13 and 1.5e-8) the gradient or the simplex is below 1e-6 before that.
const LOSS_ROUNDING = 2048
function first_stage_options(options, polish::Bool, ::Type{T}) where {T}
    options === DEFAULT_OPTIONS || return options
    polish || return FULL_OPTIONS
    return Optim.Options(g_tol = options.g_abstol, f_reltol = LOSS_ROUNDING * eps(T), callback = unresolved_simplex)
end
unresolved_simplex(state) = false
function unresolved_simplex(state::Optim.NelderMeadState)
    best = first(state.simplex)
    tolerance = sqrt(eps(eltype(best)))
    # a NaN fails the comparison: not resolved
    return all(x -> all(i -> abs(x[i] - best[i]) / (1 + abs(best[i])) <= tolerance, eachindex(x, best)), state.simplex)
end
# Whether the first stage ended as it should. Its own callback, that of the default options, is a stop at the rounding, not a failure.
stage_converged(result, options) = Optim.converged(result) || options === DEFAULT_OPTIONS && result.stopped_by.callback
# At most this many restarts of the optimizer from an optimum where the sizes chosen from a tolerance were widened.
const MAX_RESIZES = 3
# And at most this many polishes after sizes widened there without another run of the optimizer (D-028). They end on their own, after 2 to 4 for
# Kou on DAX, whose optimum is in a flat valley: every polish goes further along it, to parameters that need more terms.
const MAX_POLISHES = 10

"""
    CalibrationProblem(model, und, pricing_method, mktData::MarketData; parametrization = default_parametrization(model), min_vega = 1e-3)

What to calibrate: the parameters of `model` on the underlying `und` to the implied volatility surface `mktData`, priced
with `pricing_method`. [`init`](@ref) sets up a calibration of it, [`solve!`](@ref) runs it.

# Arguments
- `model`: the model, whose parameters are the start of the search.
- `und`: the `Underlying`, spot and dividends.
- `pricing_method`: any `FinancialMonteCarlo.AbstractMethod`, see [`calibrate`](@ref).
- `mktData`: the quotes, a [`MarketData`](@ref).
- `parametrization`: the variables of the search, a [`Parametrization`](@ref).
- `min_vega`: the quotes whose Black–Scholes vega is below `min_vega * S0` are left out.
"""
struct CalibrationProblem{modelType <: FinancialMonteCarlo.BaseProcess, undType <: FinancialMonteCarlo.AbstractUnderlying, methodType <: FinancialMonteCarlo.AbstractMethod, marketType <: MarketData, parametrizationType <: Parametrization, vegaType <: Real}
    model::modelType
    underlying::undType
    method::methodType
    market::marketType
    parametrization::parametrizationType
    min_vega::vegaType
end
CalibrationProblem(model::FinancialMonteCarlo.BaseProcess, und::FinancialMonteCarlo.AbstractUnderlying, pricing_method::FinancialMonteCarlo.AbstractMethod, mktData::MarketData; parametrization::Parametrization = default_parametrization(model), min_vega::Real = 1e-3) = CalibrationProblem(model, und, pricing_method, mktData, parametrization, min_vega)

# A calibration set up by init: the problem, what the loss needs that does not depend on the parameters (loss_cache, the
# plan of the pricing method in it), the settings of the search, and the last solution, which the next solve! starts from and stage 05
# differentiates (#97: the result of solve! holds numbers only). A constant for every AD back-end.
# variables: in the variables of the parametrization, the start of the search before the first solve!. value: the loss there, NaN before the first
# solve! and Inf where the last one stopped at parameters that cannot be priced, both without a solution to differentiate.
# inputs: the market inputs of the calibration (market_inputs). memo: the last inputs that were differentiated, with their solution and its byproduct (#48):
# ForwardDiff differentiates the implicit function in chunks, one call per chunk, each with the same values. A vector of at most one entry, behind a
# lock: a calibration may be differentiated by several threads.
struct CalibrationCache{V <: AbstractVector, X <: AbstractVector{<:Real}, Q, T <: AbstractFloat, problemType <: CalibrationProblem, lossType, optimizerType <: Optim.AbstractOptimizer, optionsType <: Optim.Options, autodiffType <: ADTypes.AbstractADType, polishType <: ADTypes.AbstractADType}
    problem::problemType
    loss_cache::lossType
    opt_method::optimizerType
    opt_options::optionsType
    autodiff::autodiffType
    polish::Bool
    polish_backend::polishType
    verbose::Bool
    variables::X
    value::Base.RefValue{T}
    inputs::V
    memo::Vector{Tuple{V, X, Q, Any}}
    lock::ReentrantLock
end
Base.show(io::IO, cache::CalibrationCache) = print(io, "CalibrationCache(", nameof(typeof(cache.problem.model)), ", ", nameof(typeof(cache.problem.method)), ", ", sum(length, cache.loss_cache.quoted), " quotes, ", length(cache.loss_cache.active), " maturities)")

"""
    init(problem::CalibrationProblem, opt_method = LBFGS(linesearch = MoreThuente()), opt_options = Optim.Options(g_tol = 1e-6); autodiff, polish = true, polish_backend, verbose = false)

Set up a calibration: the quotes that enter the loss and the plan of the pricing method. [`solve!`](@ref) runs it,
[`sensitivities`](@ref) and [`calibrated_parameters`](@ref) differentiate its solution, and [`with_market`](@ref) moves it to other
quotes. `init` and `solve!` are the functions of CommonSolve.jl; `solve(problem, ...)` is `solve!(init(problem, ...))`.

# Arguments
- `problem`: the [`CalibrationProblem`](@ref).
- `opt_method`, `opt_options`: an Optim optimizer and its `Optim.Options`.
- `autodiff`: the backend (ADTypes) of the gradients of `opt_method`.
- `polish`, `polish_backend`: whether to refine the result by Levenberg–Marquardt, and the backend of its Jacobian.
- `verbose`: print the result of the optimizer.

The defaults and what each does are described in [`calibrate`](@ref), which is `solve!(init(CalibrationProblem(...), ...))`.

# Examples
```julia
calibration = init(CalibrationProblem(model, und, method, mkt), LBFGS())
res = solve!(calibration)
res.model                                                      # the calibrated model
s = sensitivities(calibration)                                 # its parameters differentiated in the market
res_tomorrow = solve!(with_market(calibration, mkt_tomorrow))  # starts from the parameters of res
```
"""
init(problem::CalibrationProblem, opt_method::Optim.AbstractOptimizer = DEFAULT_OPTIMIZER, opt_options::Optim.Options = DEFAULT_OPTIONS; kwargs...) = calibration_cache(problem, opt_method, opt_options, start_variables(problem); kwargs...)
start_variables(problem) = problem.parametrization.from_params(FinancialMonteCarlo.get_parameters(problem.model))
function calibration_cache(problem, opt_method, opt_options, start; autodiff::ADTypes.AbstractADType = default_backend(), polish::Bool = true, polish_backend::ADTypes.AbstractADType = default_backend(), verbose::Bool = false)
    # what does not depend on the parameters is built once, not at every evaluation of the loss
    loss_data = loss_cache(problem.model, problem.underlying, problem.method, problem.market; min_vega = problem.min_vega)
    inputs = market_inputs(problem.underlying, problem.market)
    return CalibrationCache(problem, loss_data, opt_method, opt_options, autodiff, polish, polish_backend, verbose, start, Ref(float(eltype(start))(NaN)), inputs, solution_memo(inputs, start, loss_data), ReentrantLock())
end

"""
    with_market(calibration, [und,] mktData)

The `calibration` (from [`init`](@ref)) on other quotes `mktData`, and on another underlying `und` if given: the same
model, pricing method, parametrization and settings. It starts from the parameters of the last [`solve!`](@ref) of
`calibration`, near the new solution when the market has moved a little; `calibration` is not changed.

# Arguments
- `calibration`: the calibration to move, from `init` or `with_market`.
- `und`: the new `Underlying`; that of `calibration` by default.
- `mktData`: the new quotes, with maturities and strikes of their own.
"""
with_market(calibration::CalibrationCache, mktData::MarketData) = with_market(calibration, calibration.problem.underlying, mktData)
function with_market(calibration::CalibrationCache, und::FinancialMonteCarlo.AbstractUnderlying, mktData::MarketData)
    (; model, method, parametrization, min_vega) = calibration.problem
    problem = CalibrationProblem(model, und, method, mktData, parametrization, min_vega)
    return calibration_cache(problem, calibration.opt_method, calibration.opt_options, copy(calibration.variables); autodiff = calibration.autodiff, polish = calibration.polish, polish_backend = calibration.polish_backend, verbose = calibration.verbose)
end

"""
    solve!(calibration) -> CalibratedData

Run the calibration set up by [`init`](@ref): the result is that of [`calibrate`](@ref). `calibration` keeps the solution:
[`sensitivities`](@ref) and [`calibrated_parameters`](@ref) differentiate it, and the next `solve!` of `calibration`, or of a
[`with_market`](@ref) of it, starts from it.

# Arguments
- `calibration`: from `init` or `with_market`.
"""
function solve!(calibration::CalibrationCache)
    (; model, market, parametrization) = calibration.problem
    x, e, result, iterations, loss_calls = optimal_variables_and_errors(calibration, market, calibration.loss_cache, calibration.variables, calibration.polish)
    warn_if_stopped_by_limit(result)
    # Everything in the float type P of the parameters, which may differ from that of the quotes (a Float64 model on
    # Float32 quotes): the value and the model volatilities are built in P, as the Matrix{P} of the surface before #25
    OptimalParameters = parametrization.to_params(x)
    P = eltype(OptimalParameters)
    OptimalParam = convert(Vector{P}, OptimalParameters)
    # shaped as the surface, on the host: a smile per maturity (#25), NaN at the quotes left out
    ModelVolatility = vectors_between(fill(P(NaN), length(flat_values(market.Volatility))), copy(maturity_offsets(market.Volatility)))
    # the value and the model volatilities from the errors at the optimum, which the polish has already computed: the
    # surface is not priced again (#22). The errors are maturity by maturity, in the order of the positions of the
    # cache in the flat quotes.
    if e !== nothing
        positions = calibration.loss_cache.flat.positions
        flat_values(ModelVolatility)[positions] = Array(flat_values(market.Volatility)[positions]) .+ Array(e)
    end
    OptimalValue = e === nothing ? P(Inf) : P(sum(abs2, e) / 2)
    keep_solution!(calibration, x, OptimalValue)
    return CalibratedData(FinancialMonteCarlo.with_parameters(model, OptimalParam), OptimalParam, OptimalValue, ModelVolatility, stage_converged(result, calibration.opt_options), iterations, loss_calls)
end
# The solution that stage 05 differentiates and the next solve! starts from, unless it cannot be priced. What was kept of the last one, at the
# market inputs last differentiated, is of no use any more.
function keep_solution!(calibration, x, value)
    @lock calibration.lock begin
        calibration.value[] = value
        isfinite(value) && (calibration.variables .= x)
        empty!(calibration.memo)
    end
    return nothing
end

"""
    calibrate(model, und, pricing_method, mktData::MarketData, opt_method = LBFGS(linesearch = MoreThuente()), opt_options = Optim.Options(g_tol = 1e-6); parametrization = default_parametrization(model), autodiff, polish = true, polish_backend, min_vega = 1e-3, verbose = false)

Calibrate the parameters of `model` to the implied volatility surface in `mktData`. Each smile is priced with
`pricing_method`, any `FinancialMonteCarlo.AbstractMethod`: a FinancialFFT method such as `CarrMadanMethod`,
FinancialClosedForms' `AnalyticMethod()` for models with a closed form, a `MonteCarloConfiguration` or a VibratoMonteCarlo method. Its execution
mode moves to `CudaMode` when the strikes of `mktData` are on the GPU. Only out of the money options are priced: puts
below the forward, calls above it; and only the quotes whose Black–Scholes vega at the quoted volatility is at least
`min_vega * S0`, whose prices are well above the accuracy of a numerical method. `ModelVolatility` is shaped as
`mktData.Volatility`, a smile per maturity, and `NaN` at the quotes left out.

The loss (`FinancialCalibrator.loss`), half the sum of the squared volatility errors, is minimized with the Optim
optimizer `opt_method` (by default `LBFGS(linesearch = MoreThuente())`, with gradients from `autodiff`, or `NelderMead()`
when `autodiff` is `AutoFiniteDiff()`, the default without ForwardDiff loaded) and
settings `opt_options` (iterations, time limit, tolerances, ...), starting from the current parameters of `model`, over
the variables of `parametrization` (see [`Parametrization`](@ref); by default [`default_parametrization`](@ref), on
which every point is a valid model). The default options stop the optimizer at a tolerance of 1e-6, or where the loss changes
by no more than its rounding in the type of the parameters (in `Float32` it gets there first), and leave the rest to
the polish; with `polish = false` the default is Optim's own `Optim.Options()`. To start from a previous solution, pass
the model with those parameters (`FinancialMonteCarlo.with_parameters(model, p)`); a
gradient-based optimizer gets its gradients from `autodiff` (an ADTypes backend). With `polish = true` the result is then
refined by Levenberg–Marquardt on the volatility errors (their Jacobian by `polish_backend`, an ADTypes backend through
DifferentiationInterface), so that the calibration ends where
the gradient of the loss vanishes, not where the tolerances of `opt_method` stopped it: the calibrated parameters are then
a smooth function of the market. Nothing is printed unless `verbose = true`.

The result is numbers, the calibrated model among them ([`CalibratedData`](@ref)). To differentiate the calibration in the market
([`sensitivities`](@ref), [`calibrated_parameters`](@ref)), or to calibrate again as the market moves ([`with_market`](@ref)), set it up with
[`init`](@ref) and run it with [`solve!`](@ref): `calibrate(args...)` is `solve!(init(CalibrationProblem(args...)))`.
"""
calibrate(model::FinancialMonteCarlo.BaseProcess, und::FinancialMonteCarlo.AbstractUnderlying, pricing_method::FinancialMonteCarlo.AbstractMethod, mktData::MarketData, opt_method::Optim.AbstractOptimizer = DEFAULT_OPTIMIZER, opt_options::Optim.Options = DEFAULT_OPTIONS; parametrization::Parametrization = default_parametrization(model), min_vega::Real = 1e-3, kwargs...) = solve!(init(CalibrationProblem(model, und, pricing_method, mktData; parametrization = parametrization, min_vega = min_vega), opt_method, opt_options; kwargs...))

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

# The minimizer, in the variables of the parametrization: the optimizer, then the Levenberg–Marquardt polish, from
# `start`, on the quotes of `market` with the loss cache `loss_data` (those of the calibration `cache`, or others in the same
# layout: the solver of calibrated_parameters).
# Inferred (the result of optimize and the polish): Enzyme's rules for the implicit function need the solver of
# calibrated_parameters inferred, they check the type of the shadow against the type of the result.
optimal_variables(cache, market, loss_data, start) = first(optimal_variables_and_errors(cache, market, loss_data, start, true))

# The minimizer, the volatility errors there (`nothing` if they cannot be priced), so that solve! needs no other
# pricing of the surface, the result of the last run of the optimizer, and the iterations and losses of all its runs.
# With the default options and no polish, Optim runs with its own tolerances (FULL_OPTIONS).
function optimal_variables_and_errors(cache::CalibrationCache, market::MarketData, loss_data, start, polish::Bool)
    (; opt_method, opt_options, autodiff, polish_backend, verbose) = cache
    (; model, method) = cache.problem
    to_params = cache.problem.parametrization.to_params
    optimizer = first_stage(opt_method, autodiff, eltype(start))
    loss_at(x, data) = loss(to_params(x), model, method, market, data)
    errors(x) = quote_errors(to_params(x), model, method, market, loss_data, flat_values(market.Volatility))
    options = first_stage_options(opt_options, polish, eltype(start))
    # The first stage, then the polish from the errors where it stopped, or nothing if they cannot be priced there (#38):
    # then the polish is skipped, as without it, and solve! returns the Inf result in both cases.
    # A method that chose its size from a tolerance at the start (#47, #55) is checked at the optimum, before the polish and
    # after it: where it no longer meets the tolerance it is chosen there again. If that changes the loss, the first stage was
    # led by prices that were not accurate, and runs again from there: a COS method with too few terms is inaccurate without
    # an Inf loss to widen it on the way, and the polish alone stayed where they had led it (Kou on DAX with CosMethod(1e-6),
    # whose range widens towards its optimum, FinancialFFT#101: a loss 0.06% above that of choosing the terms at every
    # pricing; with the first stage again, at it). If the loss stays the same to the tolerance that stopped the first stage, a second
    # run would stop at the same point: only the polish follows (D-028).
    outgrown(x) = widen_plan!(loss_data, model, to_params(x), false)
    x, iterations, loss_calls = start, 0, 0
    search, resizes, polishes = true, 0, 0
    local e, result
    while true
        if search
            resizes > 0 && verbose && println("method sizes chosen again at the optimum: the first stage runs again from there")
            result = optimize(search_objective(optimizer, loss_at, loss_data, model, to_params), x, optimizer, options; autodiff = autodiff)
            iterations += Optim.iterations(result)
            loss_calls += Optim.f_calls(result)
            x = result.minimizer
            e = numerical_or_nothing(errors, x)
            e === nothing && break
            # before the polish too, which would be lost (a third of the calibration of Heston on DAX with CosMethod(1e-6))
            if resizes < MAX_RESIZES && outgrown(x)
                e, search = errors_and_change(errors, x, e, options.g_abstol)
                search && (resizes += 1; continue)
            end
        end
        polish || break
        sized_at = x
        x, e = levenberg_marquardt_and_errors(errors, x, e; backend = fixed_chunk_backend(polish_backend, model, x))
        # a polish that stays where the sizes were checked last leaves nothing to check: another growth there is only a rounding
        norm(x - sized_at) <= sqrt(eps(eltype(x))) * (1 + norm(x)) && break
        resizes < MAX_RESIZES && polishes < MAX_POLISHES && outgrown(x) || break
        e, search = errors_and_change(errors, x, e, options.g_abstol)
        search ? (resizes += 1) : (polishes += 1)
    end
    if verbose
        println(result)
        println("loss after the polish: ", e === nothing ? Inf : sum(abs2, e) / 2)
    end
    return x, e, result, iterations, loss_calls
end

# What the first stage minimizes. Where the sizes of the plan chosen so far (a grid from a tolerance, #47) cannot price x they
# are widened to x and the loss is evaluated again: an Inf vertex stops Nelder–Mead at once (Heston on DAX with
# LewisMethod(1e-6), 7 losses).
function search_objective(::Optim.AbstractOptimizer, loss_at, loss_data, model, to_params)
    return function (x)
        value = loss_at(x, loss_data)
        isinf(value) && widen_plan!(loss_data, model, to_params(innermost_value.(x)), true) && return loss_at(x, loss_data)
        return value
    end
end
# An optimizer without derivatives tries points far from its best one and discards most of them, but a plan only grows: one
# vertex left NIG on DAX with 8 times the terms its optimum needs. There x is priced with a plan of its own, and that of the
# search grows only where x beats the best point so far (D-028). Not with derivatives: the points of a line search are
# compared with each other, and need the same sizes.
function search_objective(::Optim.ZerothOrderOptimizer, loss_at, loss_data, model, to_params)
    # of this run of the first stage: the losses of a run before it had other sizes
    best = Ref(Inf)
    return function (x)
        value = loss_at(x, loss_data)
        if isinf(value)
            params, trial_data = to_params(x), with_new_plan(loss_data, model)
            # false for a method without a tolerance, and where its sizes are not what keeps x from being priced
            widen_plan!(trial_data, model, params, true) || return value
            value = loss_at(x, trial_data)
            value < best[] && widen_plan!(loss_data, model, params, true)
        end
        best[] = min(best[], value)
        return value
    end
end

# The errors at x after the sizes of the plan have grown there, `e` those of before, and whether the loss changed by more
# than `tolerance` (or cannot be priced any more, where the errors of before are kept).
function errors_and_change(errors, x, e, tolerance)
    widened = numerical_or_nothing(errors, x)
    widened === nothing && return e, true
    return widened, abs(sum(abs2, widened) - sum(abs2, e)) / 2 > tolerance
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
    # convert, not Array, which copies the products of the CPU too
    return J, convert(Array, transpose(J) * J), convert(Array, transpose(J) * e)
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

# The step δ of the quadratic model with the Hessian A + S, that Hessian and the decrease of the loss it promises: the Gauss-Newton A = JᵀJ, plus S, what is known of
# the curvature of the residuals (residual_curvature). Without S where the sum is not positive definite.
function polish_step(A, S, damping, g)
    H = A + S
    factors = cholesky(Symmetric(H + damping); check = false)
    positive = issuccess(factors)
    positive || (H = A)
    δ = positive ? -(factors \ g) : -((A + damping) \ g)
    return δ, H, -(dot(g, δ) + dot(δ, H, δ) / 2)
end
# S ≈ Σ eᵢ ∇²eᵢ, the part of the Hessian of the loss that JᵀJ leaves out, from the last step δ: y = J(x + δ)ᵀe - J(x)ᵀe, both with
# the residuals e at x + δ, is S δ to first order, and needs no other pricing. A symmetric update of rank one, as the secant
# methods for least squares (Dennis, Gay and Welsch, 1981). Without it the steps next to the solution shrink by a
# constant factor, 0.18 for Variance Gamma and 0.37 for Heston on DAX, 7 and 13 Jacobians; with it 4 and 6 (D-024).
# Forgotten where it exceeds JᵀJ along the step: Gauss-Newton would diverge there, so y is the noise of a finite difference Jacobian.
function residual_curvature(S, A, y, δ)
    abs(dot(y, δ)) < dot(δ, A, δ) || return zero(S)
    w = y - S * δ
    curvature = dot(w, δ)
    abs(curvature) > sqrt(eps(eltype(S))) * norm(w) * norm(δ) || return S
    return S .+ w .* transpose(w) ./ curvature
end

# Whether a step from the residuals e to e_new is accepted, with g = Jᵀe the gradient at the current point and g_new that
# at the new one, estimated without its Jacobian (Jᵀe_new, plus S δ), and the gradient phase: `nothing` until a step is accepted on the gradient, then the sum of squares where the phase began.
# Returns (accepted, phase). Outside the phase a step is accepted if it decreases the sum of squares, computed as
# Σ (e_new - e)(e_new + e), without the cancellation of |e_new|² - |e|²; or else, starting the phase, if it leaves the
# sum within sqrt(eps) (relative) and halves the gradient. In the phase every step must halve
# the gradient too, and keep the sum within sqrt(eps) of where the phase began.
# Why: near the optimum the decrease a step promises is far below the noise of the residuals. On DAX with Black-Scholes
# and GPU quotes, -6e-18 against changes of ±1e-15 from the implied volatilities (inverted to ~1e-14): tested on the
# values alone, the polish stopped where the noise hid the decrease, 9e-10 (relative) short of the optimum, with a
# gradient of 2e-8, which is resolved far better (noise ~1e-13). Why the phase: a step accepted on the gradient may
# raise the sum a little, and the next one could then be accepted on a noisy "decrease"; with a FiniteDiff Jacobian the
# two alternated for all the iterations (a random walk, 10 times slower). levenberg_marquardt_and_errors ends the phase when
# the decrease that the next step promises has not halved: a few steps, down to the noise of the gradient.
function step_accepted(e, e_new, g, g_new, phase)
    S = sum(abs2, e)
    # lazy: no vector on the CPU, one reduction on the device, and still a pairwise sum
    change = sum(Broadcast.instantiate(Broadcast.broadcasted((a, b) -> (b - a) * (b + a), e, e_new)))
    phase === nothing && change < 0 && return true, phase
    start = phase === nothing ? S : phase
    accepted = S + change <= (1 + sqrt(eps(typeof(S)))) * start && norm(g_new) < norm(g) / 2
    return accepted, accepted ? start : phase
end

# Levenberg–Marquardt on the residuals `errors(x)`, from `x`: (JᵀJ + S + μ diag(JᵀJ)) δ = -Jᵀe, with S the curvature of the
# residuals learnt on the way (residual_curvature; zero at the start and after a rejected step), with μ divided after a step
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
# xtol: relative, 1e-12 but never below what the type of x resolves: no Float32 step passed 1e-12
function levenberg_marquardt_and_errors(errors, x::AbstractVector{T}, e; backend::ADTypes.AbstractADType = default_backend(), iterations::Integer = 100, μ::Real = 1e-2, xtol::Real = max(T(1e-12), 4 * eps(T))) where {T <: Real}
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
    S = zero(A)   # the curvature of the residuals, see residual_curvature
    phase = nothing   # the gradient phase, see step_accepted
    refused = false   # whether the undamped Gauss-Newton step from x has been rejected
    last_promised = T(Inf)   # in that phase
    resolution = sqrt(eps(T)) / 256   # the relative step that ends the gradient phase, 6e-11 in Float64
    undamped = oftype(μ, sqrt(eps(T)))   # the damping of the steps at the rounding floor, in the type of μ (a Float64 by default, whatever T)
    for _ = 1:iterations
        # a Jacobian that is not finite (an overflow in the derivatives of the pricer) gives no direction: stop here
        all(isfinite, A) && all(isfinite, g) || break
        d = diag(A)
        D = Diagonal(max.(d, eps(T) * maximum(d)))
        # the rounding floor of the loss, against which promised is compared: the decrease that the quadratic model promises
        floor_of_loss = sqrt(eps(T)) * sum(abs2, e) / 2
        # Next to the solution the damping only delays the steps below, by one to three Jacobians on DAX: no damping where the
        # undamped step promises less than the floor and is short, two quadratic steps from eps. A long step that promises
        # nothing is a flat valley, as that of Kou on DAX, whose jumps up vanish (condition number 1e15): what is left is far below the
        # floor and the parameters along it are not identified, so the polish ends instead of walking on (60 steps).
        δ, H, promised = polish_step(A, S, undamped * D, g)
        short = norm(δ) <= eps(T)^(1 // 4) * (1 + norm(x))
        phase === nothing && !short && promised <= floor_of_loss / 128 && break
        if μ > undamped
            short && promised <= floor_of_loss ? (μ = undamped) : ((δ, H, promised) = polish_step(A, S, μ * D, g))
        end
        if phase !== nothing
            # at the noise of the gradient. Halving at every step of the phase, it cannot walk, also with a finite difference
            # Jacobian, whose noise jumps from step to step. The promise, not |g|: Gauss-Newton steps shrink the error in
            # the norm of A, and |g| may rise on the way (1.5e-10 to 1.5e-9 with Variance Gamma on DAX).
            promised < last_promised / 2 || break
            last_promised = convert(T, promised)
        end
        x_trial .= x .+ δ
        e_new = try
            errors(x_trial)
        catch err
            numerical_failure(err) || rethrow()
            @debug "levenberg_marquardt: invalid step, rejected" x δ exception = err
            nothing
        end
        valid = e_new !== nothing && all(isfinite, e_new)
        # the gradient at the trial point with the Jacobian at x
        g_frozen = valid ? convert(Array, transpose(J) * e_new) : g
        accepted, phase = valid ? step_accepted(e, e_new, g, g_frozen + S * δ, phase) : (false, phase)
        if accepted
            x, x_trial, e, μ = x_trial, x, e_new, max(μ / 3, undamped)
            refused = false
            # in the gradient phase every step is undamped and at most about a third of the one before: what is left after a step
            # below resolution is smaller than that step
            norm(δ) <= (phase === nothing ? xtol : resolution) * (1 + norm(x)) && break
            equations = normal_equations_or_nothing(errors, prep, backend, x, e)
            equations === nothing && break
            J, A, g = equations
            # μ is a Float64 by default, and so is then the step of a Float32 x: S keeps its type
            S = residual_curvature(S, A, g - g_frozen, convert(Vector{T}, δ))
            phase === nothing || (μ = min(μ, undamped))
        else
            # no step decreases the loss: the rounding floor of the volatilities. A larger μ only shortens the step, so
            # a rejected step already below the tolerance ends the polish (it took 25 more rejections to reach μ > 1e12)
            norm(δ) <= xtol * (1 + norm(x)) && break
            refused |= μ <= undamped && iszero(S)
            S = zero(A)
            # at the rounding floor a larger μ is no way out (~30 rejections to pass 1e12, #37). What holds the step back there is
            # the damping itself: with the curvatures of Variance Gamma on DAX, 0.006 to 248, μ = 1e-3 leaves 91% of the
            # gradient in the flattest direction. So the next step is almost without damping, and the polish ends if that
            # one is rejected too, without S, or was before from the same x: where it promises more than the floor and the damped
            # ones after it less, the same few steps were tried in turn for the rest of the iterations (D-029). Stopping at the
            # first rejection, with μ hardly reduced, a calibration that
            # starts near its solution (with_market, calibrated_parameters at other inputs) ended before its optimum: a
            # bump of 1e-5 of a quote moved the parameters by 20% more than their derivative.
            if promised <= floor_of_loss
                refused && break
                μ, last_promised = min(μ, undamped), convert(T, Inf)
                continue
            end
            μ *= 4
            μ > 1e12 && break
        end
    end
    return x, e
end
