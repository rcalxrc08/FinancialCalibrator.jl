# The method the smiles of `Strikes` are priced with: the pricing method as given for strikes on the host; the CUDA
# extension moves it to CudaMode for a CuArray (FinancialMonteCarlo.with_mode), so that the smiles are priced where the
# strikes live. A method already in CudaMode moves host strikes to the device by itself.
calibration_method(method::FinancialMonteCarlo.AbstractMethod, ::AbstractArray) = method

# The plan that prices the smiles of the loss (FinancialMonteCarlo.jl#94): the method set up at `model`. It keeps what the
# method can reuse when the parameters change (FinancialFFT: the grids, the exponent of a Lévy model shared by the maturities, the
# sizes that a tolerance needs at each maturity). Its sizes are chosen here, at `model`: the loss prices with them until
# widen_plan! changes them.
function calibration_plan(method::FinancialMonteCarlo.AbstractMethod, model, underlyings, zero_rates, smiles)
    plan = init(method, model, first(underlyings), first(zero_rates))
    foreach((und, zero_rate, smile) -> widen_sizes!(plan, model, und, zero_rate, smile), underlyings, zero_rates, smiles)
    return plan
end
# The sizes that price `smile` widened where they no longer meet the tolerance of the method at `model`, and chosen where
# none was yet. Returns whether a size of before changed; false for a method without a tolerance.
widen_sizes!(plan, model, und, zero_rate, smile) = FinancialMonteCarlo.widen!(model, und, zero_rate, plan.method, plan.structure, smile)
ChainRulesCore.@non_differentiable calibration_plan(::Any, ::Any, ::Any, ::Any, ::Any)
