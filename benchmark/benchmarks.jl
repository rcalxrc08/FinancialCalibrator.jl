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

const und, mkt = adapter(retriever(CalibrationID("Dax", "22Aug2016", "EUR"), IOFileInputStrategy()))
# the methods that the docs recommend, a fixed quadrature and the closed form
const CASES = ("Black–Scholes, AnalyticMethod" => (BlackScholesProcess(0.2), AnalyticMethod()), "Merton, CosMethod(1e-6)" => (MertonProcess(0.2, 0.5, -0.1, 0.2), CosMethod(1e-6)), "Variance Gamma, LewisMethod(100, 4001)" => (VarianceGammaProcess(0.2, -0.03, 0.16), LewisMethod(100.0, 4001)), "Heston, CosMethod(1e-6)" => (HestonProcess(0.3, 0.2, 0.0, 1.0, -0.5, 0.04), CosMethod(1e-6)))

for (name, (model, method)) in CASES
    group = SUITE[name] = BenchmarkGroup()
    group["calibrate"] = @benchmarkable calibrate($model, $und, $method, $mkt)
    group["calibrate, NelderMead"] = @benchmarkable calibrate($model, $und, $method, $mkt, NelderMead())
    # one evaluation, as the optimizer does it: in the parameters, on the plan of the calibration
    x = collect(FMC.parameter_vector(FMC.get_parameters(model)))
    cache = FC.loss_cache(model, und, method, mkt)
    loss(p) = FC.loss(p, model, method, mkt, cache)
    group["loss"] = @benchmarkable $loss($x)
    group["loss, ForwardDiff"] = @benchmarkable ForwardDiff.gradient($loss, $x)
    rule = Mooncake.prepare_gradient_cache(loss, x)
    group["loss, Mooncake"] = @benchmarkable Mooncake.value_and_gradient!!($rule, $loss, $x)
    # the sensitivities to every market input (quotes, spot, dividends, rates)
    # (up to 0.7 they took the result of calibrate: this file also runs on the version that a pull request is compared with)
    calibration = init(FC.CalibrationProblem(model, und, method, mkt))
    result = solve!(calibration)
    calibrated = hasproperty(result, :state) ? result : calibration
    inputs = market_inputs(und, mkt)
    group["sensitivities, ForwardDiff"] = @benchmarkable ForwardDiff.jacobian(v -> calibrated_parameters($calibrated, v), $inputs)
    group["sensitivities of one parameter, Zygote"] = @benchmarkable Zygote.gradient(v -> calibrated_parameters($calibrated, v)[1], $inputs)
end
