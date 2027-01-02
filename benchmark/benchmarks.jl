# The benchmark suite, `SUITE[model][task]`, on the DAX surface of the package (9 maturities, 99 quotes): whole calibrations, the loss and its gradients, and
# the derivatives of the calibrated parameters in the market. AirspeedVelocity.jl compares it with master on every pull request (Benchmark.yml). A row for each path
# of the package: how a row is chosen is in benchmark/CONTEXT.md.
using BenchmarkTools, FinancialCalibrator, FinancialClosedForms, FinancialMonteCarlo, FinancialFFT, Enzyme, ForwardDiff, Zygote, Mooncake
using Optim: NelderMead
const FC = FinancialCalibrator
const FMC = FinancialMonteCarlo
# two seconds per benchmark, set before the suite is built: each benchmark copies the parameters when it is created
BenchmarkTools.DEFAULT_PARAMETERS.seconds = 2.0

const SUITE = BenchmarkGroup()
const RAW = retriever(CalibrationID("Dax", "22Aug2016", "EUR"), IOFileInputStrategy())
numbers(model) = collect(FMC.parameter_vector(FMC.get_parameters(model)))

# the models, each on the method that the docs recommend for it, in the type F
const CASES = (
    "Black–Scholes, AnalyticMethod" => F -> (BlackScholesProcess(F(0.2)), AnalyticMethod()),
    "Shifted mixture, AnalyticMethod" => F -> (ShiftedProcess(LogNormalMixture((F(0.15), F(0.3)), (F(0.6),)), F(-0.2)), AnalyticMethod()),
    "Merton, CosMethod(ε)" => F -> (MertonProcess(F(0.2), F(0.5), F(-0.1), F(0.2)), CosMethod(tolerance(F))),
    "Variance Gamma, LewisMethod(100, 4001)" => F -> (VarianceGammaProcess(F(0.2), F(-0.03), F(0.16)), LewisMethod(F(100), 4001)),
    "Heston, CosMethod(ε)" => F -> (HestonProcess(F(0.3), F(0.2), F(0), F(1), F(-0.5), F(0.04)), CosMethod(tolerance(F)))
)
tolerance(::Type{Float64}) = 1e-6
tolerance(::Type{Float32}) = 1.0f-5

# The calibration, and the loss at its start as the optimizer evaluates it: in the parameters, on the plan of the calibration
for (name, case) in CASES, F in (Float64, Float32)
    (model, method), (; und, rate, surface, vols) = case(F), adapter(RAW, F)
    cache = FC.loss_cache(model, und, rate, method, FC.QuotedMarket(und, rate, surface, vols))
    loss(p) = FC.loss(p, model, cache)
    x = numbers(model)
    SUITE[name]["calibrate, $F"] = @benchmarkable calibrate($model, $und, $rate, $method, $surface, $vols)
    SUITE[name]["loss, $F"] = @benchmarkable $loss($x)
    SUITE[name]["loss, ForwardDiff, $F"] = @benchmarkable ForwardDiff.gradient($loss, $x)
    F == Float64 || continue
    if startswith(name, "Variance")
        SUITE[name]["calibrate, NelderMead"] = @benchmarkable calibrate($model, $und, $rate, $method, $surface, $vols, $(CalibrationSettings(optimizer = NelderMead())))
    elseif startswith(name, "Shifted") || startswith(name, "Heston")
        SUITE[name]["loss, Zygote"] = @benchmarkable Zygote.gradient($loss, $x)
        SUITE[name]["loss, Mooncake"] = @benchmarkable Mooncake.value_and_gradient!!($(Mooncake.prepare_gradient_cache(loss, x)), $loss, $x)
        SUITE[name]["loss, Enzyme"] = @benchmarkable Enzyme.gradient(Enzyme.Reverse, $(Enzyme.Const(loss)), $x)
    end
end

# The derivatives of the calibrated parameters in every market input (quotes, spot, dividends, rates), from the solution: of all of them with ForwardDiff in one chunk, as the
# documentation says (#136), and of the first one with a reverse mode
for (name, case) in CASES
    (model, method), (; und, rate, surface, vols) = case(Float64), adapter(RAW)
    n, m, T = length(vols), length(surface.T), surface.T
    solution = calibrate(model, und, rate, method, surface, vols).model
    curve(values) = FMC.ImpliedCurve(values, T)
    calibrated(x) = FMC.parameter_vector(FMC.get_parameters(calibrate(solution, Underlying(x[n+1], curve(x[(n+2):(n+1+m)])), ZeroRate(curve(x[(n+2+m):end])), method, surface, x[1:n]).model))
    of_maturities(rates) = [FMC.integral(rates, t) / t for t in T]
    inputs = [vols; und.S0; of_maturities(und.d); of_maturities(rate.r)]
    SUITE[name]["derivatives in the market, ForwardDiff"] = @benchmarkable ForwardDiff.jacobian($calibrated, $inputs, $(ForwardDiff.JacobianConfig(calibrated, inputs, ForwardDiff.Chunk{length(inputs)}())))
    if startswith(name, "Shifted") || startswith(name, "Heston")
        SUITE[name]["derivatives in the market of one parameter, Zygote"] = @benchmarkable Zygote.gradient($(x -> calibrated(x)[1]), $inputs)
    end
end
