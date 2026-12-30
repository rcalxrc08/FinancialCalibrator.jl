# The derivatives in the market by name, for the parameters and for anything priced with the calibrated model: calibrated_parameters
# without the layout of its inputs (#94).

"""
    sensitivities(calibration)
    sensitivities(f, calibration; autodiff)

The sensitivities to the market of a `calibration`, from [`init`](@ref) and run by [`solve!`](@ref), by name: `vols`, `spot`, `dividends` and `rates`, shaped as the
market (`vols[i][j]` is the `j`-th strike of maturity `i`, `dividends` and `rates` have an entry per maturity).

Without a function, those of every calibrated parameter, under the names of the model:

```julia
calibration = init(CalibrationProblem(model, und, method, mkt))
res = solve!(calibration)
s = sensitivities(calibration)
s.κ.vols[3]     # ∂κ/∂(the quoted volatilities of the third maturity)
s.κ.spot
```

A parameter that is a tuple, as the volatilities of a `LogNormalMixture`, gives a tuple: `s.η[2].spot`.

With a function `f(model, und, rate)`, those of the number it returns, for example the price of an exotic, and `value`, that number:

```julia
s = sensitivities(calibration) do model, und, rate
    pricer(model, und, rate, mc, AsianFixedStrikeOption(1.0, 100.0))
end
s.value
s.vols[3]       # through the calibrated parameters
s.spot          # through the parameters, and directly: the delta with the model recalibrated
```

`f` gets the calibrated model, the underlying and the zero rate curve of the market. It is differentiated once, in the
variables of the calibration, the spot and the two curves: the cost does not depend on the number of quotes. The derivatives of the
parameters come from the implicit function theorem, as in [`calibrated_parameters`](@ref), and need the same: a
calibration with `polish = true`. The strikes and the quoted volatilities stay fixed when the spot moves, and a quote
left out of the loss has a zero sensitivity. First derivatives only.

# Arguments
- `f`: a function of the model, the underlying and the zero rate that returns a number, differentiable by `autodiff`. A Monte Carlo
  price needs the same random numbers at every call: a fixed seed.
- `calibration`: the calibration, from [`init`](@ref) or [`with_market`](@ref), after its [`solve!`](@ref).
- `autodiff`: the backend (ADTypes) that differentiates `f`; ForwardDiff when it is loaded and finite differences otherwise by default.
"""
function sensitivities(calibration::CalibrationCache)
    check_differentiable(calibration)
    (; model, parametrization) = calibration.problem
    J = DI.jacobian(parametrization.to_params, default_backend(), calibration.variables) * variables_jacobian(calibration)
    return by_parameter(FinancialMonteCarlo.get_parameters(model), [split_market_inputs(calibration.market, row) for row in eachrow(J)])
end
function sensitivities(f, calibration::CalibrationCache; autodiff::ADTypes.AbstractADType = default_backend())
    check_differentiable(calibration)
    (; model, parametrization) = calibration.problem
    market = calibration.market
    T, y = maturities_of(market), calibration.variables
    k, m = length(y), length(T)
    # in the variables and not in the parameters: those that the parametrization fixes are not differentiated
    function value(u)
        params, (spot, dividends, rates) = parametrization.to_params(u[1:k]), (u[k+1], u[(k+2):(k+1+m)], u[(k+2+m):end])
        und = Underlying(spot, FinancialMonteCarlo.ImpliedCurve(dividends, T))
        return f(FinancialMonteCarlo.with_parameters(model, params), und, ZeroRate(FinancialMonteCarlo.ImpliedCurve(rates, T)))
    end
    numbers = Array(market_numbers(market))
    V, ∂V = DI.value_and_gradient(value, autodiff, [y; numbers])
    J = variables_jacobian(calibration)
    # through the variables, and directly in the spot and the curves
    direct = [zeros(eltype(numbers), size(J, 2) - length(numbers)); ∂V[(k+1):end]]
    return (value = V, split_market_inputs(market, mul!(direct, transpose(J), ∂V[1:k], true, true))...)
end
# ∂y*/∂x = -H⁻¹B, the implicit function theorem with what the solver keeps of the solution: a column per market input, zero for a
# quote left out of the loss, on the host. After the first call it costs one linear system.
function variables_jacobian(calibration)
    backend = default_backend()
    implicit = implicit_calibration(calibration, backend, (x = backend, y = backend))
    _, (; H, B, positions) = implicit.solver(calibration.inputs)
    warn_if_not_minimum(implicit.linear_solver, H)
    J = zeros(eltype(H), size(H, 1), length(calibration.inputs))
    J[:, positions] .= .-(H \ Array(B))
    return J
end
# `rows` has an entry per number of parameter_vector(parameters); a tuple of numbers takes one for each
function by_parameter(parameters::NamedTuple, rows)
    lengths = map(length, values(parameters))
    stops = cumsum(lengths)
    return NamedTuple{keys(parameters)}(map((p, n, stop) -> p isa Number ? rows[stop] : ntuple(j -> rows[stop-n+j], n), values(parameters), lengths, stops))
end
