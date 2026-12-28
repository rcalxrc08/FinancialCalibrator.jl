# The constants for differentiation (#114, D-032): one list for the three rule systems, which do not read each other's marks (as FinancialFFT's,
# rcalxrc08/FinancialFFT.jl#166). Included last, since it names functions of every stage. ChainRules (Zygote) reads the @non_differentiable next
# to each function; the extensions of Enzyme and Mooncake define their rules in a loop over this list. What a back-end leaves out is below, with
# the reason. test/constants.jl compares the list with the marks and with the rules of the extensions: a function missing here is slow or wrong
# there without an error. The rules are for any number and type of arguments: a function of the list has no method to be differentiated.
const CONSTANTS = (
    # the sizes of the method and the cache of the loss: which quotes enter is a selection
    calibration_plan,
    loss_cache,
    widen_plan!,
    # the parts of the cache that the errors read
    loss_spot,
    loss_plan,
    loss_quotes,
    active_count,
    active_market,
    # the quotes and the strikes as data: a derivative with respect to the quotes passes them
    quoted_volatilities,
    quoted_strike_values,
    # validations and decisions
    check_surface_size,
    check_prices,
    priceable,
    check_differentiable,
    check_market_inputs,
    reuse_gradient,
    deprecated_form,
    # the result of a calibration, the market it holds and the implicit function built from it
    market_numbers,
    market_at,
    implicit_calibration
)

# Not marked @non_differentiable: the rules of loss call it outside of what they differentiate.
const NOT_CHAINRULES = (priceable,)
# Not inactive for Enzyme, which finds them constant by itself, inlined: a rule keeps a call of each, with its result boxed. With rules for the parts of
# the cache the reverse gradient of the loss of Black-Scholes takes 79 us instead of 30 and allocates twice as much (Julia 1.13.4, Enzyme 0.13.222).
const NOT_ENZYME = (loss_spot, loss_plan, loss_quotes, active_count, active_market, calibration_plan, loss_cache, quoted_volatilities, quoted_strike_values, check_surface_size, check_prices, check_differentiable, check_market_inputs, reuse_gradient, deprecated_form, market_numbers, implicit_calibration)
# Not a primitive of Mooncake: the rule of loss calls it on the primal values, outside of what it differentiates, and it returns a Bool.
const NOT_MOONCAKE = (priceable,)
