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

# Back-ends that read the list see the market as a constant inside of the calibration, and calibrate still has its derivatives in the market: they come from the
# solution. The displaced diffusion, whose calibrated parameters depend on the spot: the implied volatility of Black–Scholes does not. On quotes near its own: those of the
# DAX take it to a degenerate limit, where the derivatives are those of the rounding.
@testset "Derivatives in the market with the market a constant inside" begin
    progress("Derivatives in the market with the market a constant inside")
    displaced = ShiftedProcess(BlackScholesProcess(0.2), -0.3)
    (; und, rate, surface, vols) = with_quotes_of(dax(), displaced, AnalyticMethod(), 0.01)
    start = calibrate(displaced, und, rate, AnalyticMethod(), surface, vols).model
    in_spot(x, settings...) = sum(parameters(calibrate(start, Underlying(x[1], und.d), rate, AnalyticMethod(), surface, vols, settings...).model))
    reference = ForwardDiff.gradient(in_spot, [und.S0])
    @test abs(only(reference)) > 1e-8
    @testset "$(nameof(typeof(backend)))" for backend in (AutoZygote(), AutoMooncake(; config = nothing))
        @test DI.gradient(in_spot, backend, [und.S0]) ≈ reference rtol = 1e-8
        # and as the backend of the gradients inside; not of the conditions for Mooncake, which does not take the dual numbers of the backend of the variables
        settings = backend isa AutoZygote ? CalibrationSettings(autodiff = backend, conditions_backend = backend) : CalibrationSettings(autodiff = backend)
        @test DI.gradient(x -> in_spot(x, settings), backend, [und.S0]) ≈ reference rtol = 1e-7
    end
end
