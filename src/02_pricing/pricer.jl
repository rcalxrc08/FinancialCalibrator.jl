# The method the smiles of `Strikes` are priced with: the pricing method as given for strikes on the host; the CUDA
# extension moves it to CudaMode for a CuArray (FinancialMonteCarlo.with_mode), so that the smiles are priced where the
# strikes live. A method already in CudaMode moves host strikes to the device by itself.
calibration_method(method::FinancialMonteCarlo.AbstractMethod, ::AbstractArray) = method

# The plan that prices the surface of the loss (FinancialMonteCarlo.jl#94): the method set up at `model`, on the underlying and the rate curve. It
# keeps what the method can reuse when the parameters change (FinancialFFT: the grids, the exponent of a Lévy model shared by the maturities, the
# sizes that a tolerance needs at each maturity). Its sizes are chosen here, at `model`: the loss prices with them until
# widen_plan! changes them.
function calibration_plan(method::FinancialMonteCarlo.AbstractMethod, model, und, zero_rate, surface)
    plan = init(method, model, und, zero_rate)
    FinancialMonteCarlo.widen!(plan, surface)
    return plan
end
ChainRulesCore.@non_differentiable calibration_plan(::Any, ::Any, ::Any, ::Any, ::Any)
