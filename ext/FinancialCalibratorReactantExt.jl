# Reactant (XLA): the closed-form prices, the loss and its Enzyme gradient compile with the calibrated parameters traced
# (FinancialToolbox ≥ 0.8.3 for a traced call/put flag, FinancialMonteCarlo's Reactant extension for the models). A traced
# number has no value while Reactant traces the loss: the checks on values would branch on it, which XLA cannot compile,
# so they are skipped (as FinancialToolbox, FinancialMonteCarlo and FinancialClosedForms do); prices that cannot be priced give NaN in the loss,
# not Inf (the try of `loss` sees no exception while tracing).
module FinancialCalibratorReactantExt

using Reactant: AnyTracedRArray
import FinancialCalibrator: check_prices

check_prices(::AnyTracedRArray) = nothing

end # module
