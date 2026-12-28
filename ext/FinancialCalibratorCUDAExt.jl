module FinancialCalibratorCUDAExt

using CUDA, FinancialCalibrator, FinancialMonteCarlo
using FinancialCalibrator: innermost_value, throw_domain_error

# Strikes stored on the GPU are priced in CudaMode.
FinancialCalibrator.calibration_method(method::FinancialMonteCarlo.AbstractMethod, ::CUDA.CuArray) = FinancialMonteCarlo.with_mode(method, FinancialMonteCarlo.CudaMode())

# The distance of a price from the nearer of its two bounds, zero and the forward (call) or the strike (put): what blsimpv checks, in its
# arithmetic (no muladd here, so that both decide alike at the bound), on the values of dual numbers.
function price_margin(S0, price, K, r, T, d, is_call)
    growth = exp(innermost_value(r) * T)
    forward = innermost_value(S0) * growth * exp(-innermost_value(d) * T)
    forward_price = innermost_value(price) * growth
    return min(forward_price, ifelse(is_call, forward, oftype(forward, K)) - forward_price)
end

# One reduction, as the check of the sign alone: a second one would be a second synchronization.
function FinancialCalibrator.check_prices(prices::CUDA.CuArray, S0, flat)
    margin = mapreduce((args...) -> price_margin(S0, args...), min, prices, flat.strikes, flat.rates, flat.maturities, flat.dividends, flat.is_call)
    return margin > 0 ? nothing : throw_domain_error(margin, "a model price is not between zero and the discounted forward (call) or strike (put)")
end

end
