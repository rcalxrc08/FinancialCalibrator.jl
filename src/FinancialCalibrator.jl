module FinancialCalibrator

using Dates, LinearAlgebra, Downloads
using Statistics: median
using ADTypes, Adapt, ChainRulesCore, FinancialMonteCarlo, FinancialToolbox, JSON, Optim
# the value of a number without its derivatives, any nesting of dual numbers (FinancialToolbox#81, 0.8.9)
using FinancialToolbox.PrimalValues: innermost_value
# ADTypes and DifferentiationInterface are interfaces, and dependencies of Optim (through NLSolversBase) anyway, and
# ImplicitDifferentiation builds the rules of calibrated_parameters on them: the packages that differentiate are weak
# dependencies, see backends.jl and ext/.
import DifferentiationInterface as DI
using ImplicitDifferentiation: ImplicitDifferentiation, ImplicitFunction, MatrixRepresentation, DirectLinearSolver, AbstractSolver
import FinancialMonteCarlo: pricer
# the verbs of the pricing plans and of a calibration (FinancialMonteCarlo.jl#94): init, solve and solve! are CommonSolve's, the
# functions of the SciML packages; solve(problem, ...) is CommonSolve's solve!(init(problem, ...))
import CommonSolve: init, solve, solve!
import FinancialMonteCarlo: with_model, with_market
using FinancialMonteCarlo: BlackScholesProcess, LogNormalMixture, ShiftedProcess
# a smile per maturity in one flat vector, the layout of FinancialMonteCarlo's OptionSurface (#25); flatview re-exported
using ArraysOfArrays: ArraysOfArrays, VectorOfVectors, VectorOfArrays, flatview
# the closed forms are a package of their own (#19, D-013), which exports AnalyticMethod: here the loss prices them in one call
using FinancialClosedForms: FinancialClosedForms, AnalyticMethod, quote_prices

# Directory containing the bundled example market data.
const DATA_DIR = normpath(joinpath(@__DIR__, "..", "data", "json"))

# The stages of a calibration, in order (each folder has a CONTEXT.md: its inputs, what it does, what it provides)
# 01: quotes in, MarketData and the Underlying out
include("01_market_data/structs.jl")
include("01_market_data/retriever_calibration.jl")
include("01_market_data/cboe.jl")
include("01_market_data/adapter_calibration.jl")
include("01_market_data/option_surface.jl")
# 02: a model and a method price the smiles (any method of FinancialMonteCarlo's pricer interface: the closed forms of
# FinancialClosedForms, FinancialFFT, Monte Carlo)
include("02_pricing/pricer.jl")
# 03: the volatility errors, their loss, the variables of the search, the default AD backend
include("03_loss/loss.jl")
include("03_loss/parametrization.jl")
include("03_loss/backends.jl")
# 04: the optimizer and the Levenberg-Marquardt polish
include("04_calibration/calibrated_data.jl")
include("04_calibration/calibrate.jl")
# 05: the calibrated parameters as a differentiable function of the market inputs (implicit function theorem)
include("05_sensitivities/sensitivities.jl")
include("05_sensitivities/by_name.jl")
include("05_sensitivities/deprecated.jl")
# what no back-end differentiates, in one list for their rules
include("03_loss/constants.jl")

export CalibrationID, IOFileInputStrategy, CboeInputStrategy, CboeWebInputStrategy, cboe_snapshot, retriever, adapter, calibrate, calibrated_parameters, calibrated_parameters_function, sensitivities, market_inputs, split_market_inputs
export CalibrationProblem, init, solve, solve!, with_market
export CalibratedData, MarketData, RawMarketData, Parametrization, default_parametrization, vol_errors, flatview

end # module
