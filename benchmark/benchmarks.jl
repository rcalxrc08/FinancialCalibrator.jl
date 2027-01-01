# The benchmark suite, `SUITE[model][task]`: whole calibrations on the DAX surface of the package (9 maturities, 99 quotes in the loss), the loss
# and its gradients, and the sensitivities of the calibrated parameters. AirspeedVelocity.jl compares it with master on every pull
# request (Benchmark.yml).
using BenchmarkTools, FinancialCalibrator, FinancialClosedForms, FinancialMonteCarlo, FinancialFFT, ForwardDiff, Zygote, Mooncake
using Optim: NelderMead
const FC = FinancialCalibrator
const FMC = FinancialMonteCarlo
# two seconds per benchmark, set before the suite is built: each benchmark copies the parameters when it is created
BenchmarkTools.DEFAULT_PARAMETERS.seconds = 2.0

const SUITE = BenchmarkGroup()

const RAW = retriever(CalibrationID("Dax", "22Aug2016", "EUR"), IOFileInputStrategy())
# This file also runs on the version that a pull request is compared with: the calls of 0.8, until master has those of 0.9 (#129)
const NEW = isdefined(FC, :CalibrationSettings)
# the methods that the docs recommend, a fixed quadrature and the closed form
const CASES = ("Black–Scholes, AnalyticMethod" => (BlackScholesProcess(0.2), AnalyticMethod()), "Merton, CosMethod(1e-6)" => (MertonProcess(0.2, 0.5, -0.1, 0.2), CosMethod(1e-6)), "Variance Gamma, LewisMethod(100, 4001)" => (VarianceGammaProcess(0.2, -0.03, 0.16), LewisMethod(100.0, 4001)), "Heston, CosMethod(1e-6)" => (HestonProcess(0.3, 0.2, 0.0, 1.0, -0.5, 0.04), CosMethod(1e-6)))

# (; calibrate, nelder_mead, loss, jacobian, one_chunk, gradient) for a model: two calibrations, the loss of the parameters as the optimizer evaluates it, on the plan of the
# calibration, and the derivatives in every market input (quotes, spot, dividends, rates) of all the calibrated parameters and of the first one. The derivatives
# start from the solution on a market not seen before, so both versions calibrate in them: 0.8 once and keeps it, 0.9 in every pass of the backend
function functions_0_9(model, method)
    (; und, rate, surface, vols) = adapter(RAW)
    n, m, T = length(vols), length(surface.T), surface.T
    at(start, settings...) = calibrate(start, und, rate, method, surface, vols, settings...)
    cache = FC.loss_cache(model, und, rate, method, FC.QuotedMarket(und, rate, surface, vols))
    of_maturities(curve) = [FMC.integral(curve, t) / t for t in T]
    curve(values) = FMC.ImpliedCurve(values, T)
    solution = at(model).model
    calibrated(x) = FMC.parameter_vector(FMC.get_parameters(calibrate(solution, Underlying(x[n+1], curve(x[(n+2):(n+1+m)])), ZeroRate(curve(x[(n+2+m):end])), method, surface, x[1:n]).model))
    inputs = [vols; und.S0; of_maturities(und.d); of_maturities(rate.r)]
    # one calibration for all the inputs, as the documentation says; the default of ForwardDiff calibrates once for 12 of them (#136)
    one_chunk() = ForwardDiff.jacobian(calibrated, inputs, ForwardDiff.JacobianConfig(calibrated, inputs, ForwardDiff.Chunk{length(inputs)}()))
    nelder_mead = CalibrationSettings(optimizer = NelderMead())
    return (calibrate = () -> at(model), nelder_mead = () -> at(model, nelder_mead), loss = p -> FC.loss(p, model, cache), jacobian = () -> ForwardDiff.jacobian(calibrated, inputs), one_chunk = one_chunk, gradient = () -> Zygote.gradient(v -> calibrated(v)[1], inputs))
end
function functions_0_8(model, method)
    und, mkt = adapter(RAW)
    cache = FC.loss_cache(model, und, method, mkt)
    solution = calibrate(model, und, method, mkt).model
    solved() = (calibration = init(FC.CalibrationProblem(solution, und, method, mkt)); solve!(calibration); calibration)
    inputs = market_inputs(und, mkt)
    jacobian() = (calibration = solved(); ForwardDiff.jacobian(x -> calibrated_parameters(calibration, x), inputs))
    gradient() = (calibration = solved(); Zygote.gradient(x -> calibrated_parameters(calibration, x)[1], inputs))
    return (calibrate = () -> calibrate(model, und, method, mkt), nelder_mead = () -> calibrate(model, und, method, mkt, NelderMead()), loss = p -> FC.loss(p, model, method, mkt, cache), jacobian = jacobian, one_chunk = jacobian, gradient = gradient)
end

for (name, (model, method)) in CASES
    group = SUITE[name] = BenchmarkGroup()
    f = NEW ? functions_0_9(model, method) : functions_0_8(model, method)
    group["calibrate"] = @benchmarkable $(f.calibrate)()
    group["calibrate, NelderMead"] = @benchmarkable $(f.nelder_mead)()
    # one evaluation, as the optimizer does it: in the parameters
    x = collect(FMC.parameter_vector(FMC.get_parameters(model)))
    group["loss"] = @benchmarkable $(f.loss)($x)
    group["loss, ForwardDiff"] = @benchmarkable ForwardDiff.gradient($(f.loss), $x)
    rule = Mooncake.prepare_gradient_cache(f.loss, x)
    group["loss, Mooncake"] = @benchmarkable Mooncake.value_and_gradient!!($rule, $(f.loss), $x)
    # a calibration from the solution and the sensitivities to every market input
    group["calibration and sensitivities, ForwardDiff"] = @benchmarkable $(f.one_chunk)()
    group["calibration and sensitivities, ForwardDiff, default chunk"] = @benchmarkable $(f.jacobian)()
    group["calibration and sensitivities of one parameter, Zygote"] = @benchmarkable $(f.gradient)()
end
