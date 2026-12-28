# The constants for differentiation: the list of src/03_loss/constants.jl against the @non_differentiable marks and the rules that the extensions
# define from it, as in FinancialFFT. A function marked and not listed is a constant for Zygote alone: Enzyme and Mooncake would differentiate it.
using ADTypes: AutoMooncake, AutoZygote
using Enzyme: EnzymeRules
using Mooncake: Mooncake
import DifferentiationInterface as DI

@testset "Constants for differentiation" begin
    progress("Constants for differentiation")
    constants = FinancialCalibrator.CONSTANTS
    @test allunique(constants)
    @testset "exceptions of $name" for (name, exceptions) in ("ChainRules" => FinancialCalibrator.NOT_CHAINRULES, "Enzyme" => FinancialCalibrator.NOT_ENZYME, "Mooncake" => FinancialCalibrator.NOT_MOONCAKE)
        @test isempty(setdiff(exceptions, constants))
    end
    # The function of a rule, from the type at the given position of its signature.
    rule_function(method, position) = Base.unwrap_unionall(method.sig).parameters[position].instance
    # @non_differentiable defines an frule, which the package writes for no other function (a second one, for keyword arguments, is of Core.kwcall).
    is_mark(m) = m.module === FinancialCalibrator && Base.unwrap_unionall(m.sig).parameters[1] === typeof(FinancialCalibrator.ChainRulesCore.frule)
    marked = [rule_function(m, 3) for m in methods(FinancialCalibrator.ChainRulesCore.frule) if is_mark(m)]
    @test Set(marked) == Set(setdiff(constants, FinancialCalibrator.NOT_CHAINRULES))
    enzyme_extension = Base.get_extension(FinancialCalibrator, :FinancialCalibratorEnzymeExt)
    inactive = [rule_function(m, 2) for m in methods(EnzymeRules.inactive) if m.module === enzyme_extension]
    @test Set(inactive) == Set(setdiff(constants, FinancialCalibrator.NOT_ENZYME))
    @testset "Mooncake, $mode" for mode in (Mooncake.ForwardMode, Mooncake.ReverseMode)
        is_primitive(f) = Mooncake.is_primitive(Mooncake.DefaultCtx, mode, Tuple{typeof(f), Float64}, Base.get_world_counter())
        @test Set(filter(is_primitive, constants)) == Set(setdiff(constants, FinancialCalibrator.NOT_MOONCAKE))
    end
end

# The market is a constant of the errors for the back-ends that read the list. Not for ForwardDiff: the market columns of calibrated_parameters are its.
# The displaced diffusion: the implied volatility of Black-Scholes does not depend on the spot.
@testset "The market of the errors is a constant for reverse mode" begin
    progress("The market of the errors is a constant for reverse mode")
    dax, quotes = adapter(retriever(CalibrationID("Dax", "22Aug2016", "EUR"), IOFileInputStrategy()))
    displaced, p = ShiftedProcess(BlackScholesProcess(0.2), -0.3), [0.25, -0.4]
    squared_errors(p, S0) = sum(abs2, FinancialCalibrator.vol_errors(p, displaced, Underlying(S0, dax.d), AnalyticMethod(), quotes))
    in_parameters = ForwardDiff.gradient(q -> squared_errors(q, dax.S0), p)
    @test abs(ForwardDiff.derivative(S0 -> squared_errors(p, S0), dax.S0)) > 1e-8
    for backend in (AutoZygote(), AutoMooncake(; config = nothing))
        @test DI.gradient(q -> squared_errors(q, dax.S0), backend, p) ≈ in_parameters rtol = 1e-10
        in_market = DI.gradient(x -> squared_errors(x[1:2], x[3]), backend, [p; dax.S0])
        @test in_market[1:2] ≈ in_parameters rtol = 1e-10
        @test iszero(in_market[3])
    end
end
