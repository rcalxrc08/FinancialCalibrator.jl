module FinancialCalibratorCUDAExt

using CUDA, FinancialCalibrator, FinancialMonteCarlo
using FinancialCalibrator: innermost_value, throw_domain_error

# Strikes stored on the GPU are priced in CudaMode.
FinancialCalibrator.calibration_method(method::FinancialMonteCarlo.AbstractMethod, ::CUDA.CuArray) = FinancialMonteCarlo.with_mode(method, FinancialMonteCarlo.CudaMode())

# The distance of a price from the nearest of its bounds: zero, the forward (call) or the strike (put), and its value for a volatility of zero less 16 eps of
# the upper bound, for rounding. What blsimpv checks, in its arithmetic (no muladd here, so that both decide alike at a bound), on the values of dual numbers.
function price_margin(S0, price, K, r, T, d, is_call)
    growth = exp(innermost_value(r) * T)
    forward = innermost_value(S0) * growth * exp(-innermost_value(d) * T)
    forward_price = innermost_value(price) * growth
    strike = oftype(forward, K)
    upper = ifelse(is_call, forward, strike)
    lower = ifelse(is_call, forward - strike, strike - forward)
    return min(forward_price, upper - forward_price, (forward_price - lower) + 16 * eps(typeof(forward_price)) * upper)
end

# One reduction, as the check of the sign alone: a second one would be a second synchronization.
function FinancialCalibrator.check_prices(prices::CUDA.CuArray, S0, flat)
    margin = mapreduce((args...) -> price_margin(S0, args...), min, prices, flat.strikes, flat.rates, flat.maturities, flat.dividends, flat.is_call)
    return margin > 0 ? nothing : throw_domain_error(margin, "a model price is outside of its bounds: zero or the price for a volatility of zero, and the discounted forward (call) or strike (put)")
end

end
