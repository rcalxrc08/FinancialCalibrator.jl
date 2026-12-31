"""
    Parametrization(to_params = identity, from_params = identity)

The variables a calibration searches over. `to_params(x)` gives the parameters of the model as a flat vector, in the
order of `FinancialMonteCarlo.parameter_vector(FinancialMonteCarlo.get_parameters(model))`, from the variables `x`;
`from_params(p)` is its inverse: it takes `p = FinancialMonteCarlo.get_parameters(model)`, a `NamedTuple` (the
parameters by name, FinancialMonteCarlo 0.12), and gives the starting point of the search. `Parametrization()` searches over the parameters themselves (`from_params` flattens them with `parameter_vector`); the
default of [`calibrate`](@ref) is [`default_parametrization`](@ref) of the model.

A change of variables keeps every step of the search on a valid model (a positive volatility, a correlation in
``(-1, 1)``), and fixes the parameters that the quotes cannot determine. For Heston, whose parameters are
``(\\sigma, \\sigma_0, \\lambda, \\kappa, \\rho, \\theta)``, with no market price of volatility risk:

```julia
heston_variables = Parametrization(x -> [exp(x[1]), exp(x[2]), zero(x[1]), exp(x[3]), tanh(x[4]), exp(x[5])],
                                   p -> [log(p.σ), log(p.σ₀), log(p.κ), atanh(p.ρ), log(p.θ)])
```

`to_params` must be generic in the number type of `x`: the calibration differentiates through it. To differentiate `calibrate` with Enzyme, return an `SVector` (StaticArrays.jl) in place
of a small literal `[...]`, which can crash the process ([EnzymeAD/Enzyme.jl#3698](https://github.com/EnzymeAD/Enzyme.jl/issues/3698)); the default parametrizations do.
"""
struct Parametrization{F, G}
    to_params::F
    from_params::G
end
Parametrization() = Parametrization(identity, FinancialMonteCarlo.parameter_vector)

@doc raw"""
    default_parametrization(model)

The [`Parametrization`](@ref) a calibration of `model` uses by default: unconstrained variables, so that every point the
optimizer tries is a valid model, constraints between the parameters included. `to_params` gives the parameters in
the order of `FinancialMonteCarlo.parameter_vector(FinancialMonteCarlo.get_parameters(model))`; `from_params` reads them
by name:

| Model | Parameters | Variables |
|:--|:--|:--|
| `BlackScholesProcess` | ``\sigma`` | ``\sigma = e^{x}`` |
| `MertonProcess` | ``\sigma, \lambda, \mu_J, \sigma_J`` | ``e^{x_1}, e^{x_2}, x_3, e^{x_4}`` |
| `KouProcess` | ``\sigma, \lambda, p, \lambda_+, \lambda_-`` | ``e^{x_1}, e^{x_2}, 1/(1 + e^{-x_3}), 1 + e^{x_4}, e^{x_5}`` |
| `VarianceGammaProcess` | ``\sigma, \theta, \kappa`` | ``e^{x_1}``, ``1/\kappa - \sigma^2/2 - e^{x_2}``, ``e^{x_3}`` |
| `NormalInverseGaussianProcess` | ``\sigma, \theta, \kappa`` | ``e^{x_1}``, ``(1/\kappa - \sigma^2)/2 - e^{x_2}``, ``e^{x_3}`` |
| `HestonProcess` | ``\sigma, \sigma_0, \lambda, \kappa, \rho, \theta`` | ``e^{x_1}, e^{x_2}, 0, e^{x_3}, \tanh x_4, e^{x_5}`` |
| `LogNormalMixture` | ``\eta_1 \dots \eta_n, \lambda_1 \dots \lambda_{n-1}`` | ``\eta_i = e^{x_i}``, ``\lambda_i = e^{y_i} / (1 + \sum_j e^{y_j})`` |
| `ShiftedProcess(model, α)` | those of `model`, then ``\alpha`` | those of `model`, then ``\alpha = 1 - e^{-x}`` |

The ``\theta`` of Variance Gamma and NIG is bounded above by the other two parameters (the martingale correction must
exist), and the weights of a mixture sum to less than one. Heston's market price of volatility risk ``\lambda`` is
fixed at zero: the quotes cannot separate it from ``\kappa`` (the Hessian of the loss is singular, and so is the implicit
derivative), so it is not calibrated. Any other model searches over its parameters
(`Parametrization()`).

The starting point must satisfy the constraints strictly: a parameter on the boundary has no finite variable.
"""
# The parameters are an SVector, never a literal [...]: Julia allocates such a small array inline, and Enzyme lets the garbage collector see its shadow before the length and the address of the data are
# written (EnzymeAD/Enzyme.jl#3698). The gradient of an exotic through a Heston calibration crashed the process, now and then (D-042).
default_parametrization(::FinancialMonteCarlo.BaseProcess) = Parametrization()
default_parametrization(::FinancialMonteCarlo.BlackScholesProcess) = Parametrization(x -> exp.(x), p -> [log(p.σ)])
default_parametrization(::FinancialMonteCarlo.MertonProcess) = Parametrization(x -> SVector(exp(x[1]), exp(x[2]), x[3], exp(x[4])), p -> [log(p.σ), log(p.λ), p.μ_jump, log(p.σ_jump)])
default_parametrization(::FinancialMonteCarlo.KouProcess) = Parametrization(x -> SVector(exp(x[1]), exp(x[2]), inv(1 + exp(-x[3])), 1 + exp(x[4]), exp(x[5])), p -> [log(p.σ), log(p.λ), log(p.p / (1 - p.p)), log(p.λ₊ - 1), log(p.λ₋)])

# Variance Gamma and NIG: θ below the bound that σ and κ set, 1/κ - σ²/2 (VG) or (1/κ - σ²)/2 (NIG)
vg_theta_bound(σ, κ) = inv(κ) - σ^2 / 2
nig_theta_bound(σ, κ) = (inv(κ) - σ^2) / 2
bounded_theta(bound) = Parametrization(x -> SVector(exp(x[1]), bound(exp(x[1]), exp(x[3])) - exp(x[2]), exp(x[3])), p -> [log(p.σ), log(bound(p.σ, p.κ) - p.θ), log(p.κ)])
default_parametrization(::FinancialMonteCarlo.VarianceGammaProcess) = bounded_theta(vg_theta_bound)
default_parametrization(::FinancialMonteCarlo.NormalInverseGaussianProcess) = bounded_theta(nig_theta_bound)

default_parametrization(::FinancialMonteCarlo.HestonProcess) = Parametrization(x -> SVector(exp(x[1]), exp(x[2]), zero(x[1]), exp(x[3]), tanh(x[4]), exp(x[5])), p -> [log(p.σ), log(p.σ₀), log(p.κ), atanh(p.ρ), log(p.θ)])

# Mixtures: n positive volatilities, then n - 1 weights that are positive and sum to less than one (the last weight is
# what is left), as a softmax with the remainder as one more class.
# One exp broadcast, then the weights (the variables after the n-th) divided by 1 + Σ e^y: no slices, no vcat (6
# allocations instead of 20 with the shift, 2-4x faster under ForwardDiff, Enzyme and Mooncake, Zygote unchanged; #44).
function mixture_params(x)
    n = (length(x) + 1) ÷ 2
    e = exp.(x)
    total = 1 + sum(@view(e[(n+1):end]))
    return e ./ muladd.(eachindex(x) .> n, total - 1, 1)
end
mixture_variables(λ) = log.(λ ./ (1 - sum(λ)))
default_parametrization(::FinancialMonteCarlo.LogNormalMixture) = Parametrization(mixture_params, p -> [log.(p.η)..., mixture_variables(p.λ)...])
# A shifted model (FinancialMonteCarlo's ShiftedProcess: the parameters of the model, then α): the variables of the
# model, then α = 1 - e^{-x}, below 1 as the model requires (A0 = (1 - α) S0 is the spot of the shifted model) and
# unbounded below; x = 0 is no shift, and near it the map is the identity.
shift_from_variable(x) = -expm1(-x)
shift_variable(α) = -log1p(-α)
function default_parametrization(model::FinancialMonteCarlo.ShiftedProcess)
    inner = default_parametrization(model.model)
    return Parametrization(x -> vcat(inner.to_params(@view(x[1:(end-1)])), shift_from_variable(x[end])), p -> vcat(inner.from_params(Base.structdiff(p, NamedTuple{(:α,)})), shift_variable(p.α)))
end
