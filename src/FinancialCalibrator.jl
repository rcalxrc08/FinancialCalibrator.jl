module FinancialCalibrator

using Dates, LinearAlgebra, Downloads
using Statistics: median
using ADTypes, ChainRulesCore, FinancialMonteCarlo, FinancialToolbox, JSON, Optim
# the value of a number without its derivatives, any nesting of dual numbers (FinancialToolbox#81, 0.8.9)
using FinancialToolbox.PrimalValues: innermost_value, primal_value
# ADTypes and DifferentiationInterface are interfaces, and dependencies of Optim (through NLSolversBase) anyway, and
# ImplicitDifferentiation builds the derivatives of calibrate on them: the packages that differentiate are weak
# dependencies, see backends.jl and ext/.
import DifferentiationInterface as DI
using ImplicitDifferentiation: ImplicitDifferentiation, ImplicitFunction, MatrixRepresentation, DirectLinearSolver, AbstractSolver
using ChainRulesCore: NoTangent, unthunk
import FinancialMonteCarlo: pricer
# the verbs of the pricing plans (FinancialMonteCarlo.jl#94): init and solve are CommonSolve's
import CommonSolve: init, solve
import FinancialMonteCarlo: with_model, with_market
# a smile per maturity in one flat vector, the layout of FinancialMonteCarlo's OptionSurface (#25); flatview re-exported
using ArraysOfArrays: ArraysOfArrays, VectorOfVectors, VectorOfArrays, flatview, fused, innerlengths

# Directory containing the bundled example market data.
const DATA_DIR = normpath(joinpath(@__DIR__, "..", "data", "json"))

# The stages of a calibration, in order (each folder has a CONTEXT.md: its inputs, what it does, what it provides)
# 01: quotes in, the arguments of calibrate out
include("01_market_data/structs.jl")
include("01_market_data/retriever_calibration.jl")
include("01_market_data/cboe.jl")
include("01_market_data/adapter_calibration.jl")
include("01_market_data/quoted_market.jl")
include("01_market_data/quotes.jl")
# 02: a model and a method price the smiles (any method of FinancialMonteCarlo's pricer interface: the closed forms of
# FinancialClosedForms, FinancialFFT, Monte Carlo)
include("02_pricing/pricer.jl")
# 03: the volatility errors, their loss, the variables of the search, the default AD backend
include("03_loss/loss.jl")
include("03_loss/parametrization.jl")
include("03_loss/backends.jl")
# 04: the optimizer and the Levenberg-Marquardt polish
include("04_calibration/calibrate.jl")
include("04_calibration/settings.jl")
# 05: the derivatives of the calibration in the market (implicit function theorem)
include("05_sensitivities/sensitivities.jl")
# what no back-end differentiates, in one list for their rules
include("03_loss/constants.jl")

export CalibrationID, IOFileInputStrategy, CboeInputStrategy, CboeWebInputStrategy, cboe_snapshot, retriever, adapter, RawMarketData
export calibrate, CalibrationSettings, Parametrization, default_parametrization, reliable_quotes, implied_vols, flatview

end # module
