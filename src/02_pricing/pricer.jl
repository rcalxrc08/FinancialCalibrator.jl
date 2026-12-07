# The method the smiles of `Strikes` are priced with: the pricing method as given for strikes on the host; the CUDA
# extension moves it to CudaMode for a CuArray (FinancialMonteCarlo.with_mode), so that the smiles are priced where the
# strikes live. A method already in CudaMode moves host strikes to the device by itself.
calibration_method(method::FinancialMonteCarlo.AbstractMethod, ::AbstractArray) = method

# The method that prices the smile of one maturity in the loss (#47): the method as given. A method that chooses its
# size from a tolerance at every pricing (FinancialFFT's LewisMethod(ε): about one and a half prices each time) gets
# its size here, once per maturity, at the parameters of the model the cache is built with (the extension for
# FinancialFFT); the loss then prices with fixed sizes, constants for every AD back-end.
maturity_method(method::FinancialMonteCarlo.AbstractMethod, model, und, zero_rate, smile) = method
# Whether the fixed method of a maturity is at least as accurate as the one its tolerance gives at other parameters (see
# resize_methods!): always for a method without a tolerance. If not, the method that covers both replaces it.
method_covers(fixed, required) = true
method_union(fixed, required) = fixed
ChainRulesCore.@non_differentiable maturity_method(::Any, ::Any, ::Any, ::Any, ::Any)
