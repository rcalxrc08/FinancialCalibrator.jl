# The mathematics

This page defines what `calibrate` minimizes, and derives the derivatives it returns. You do not need it to use the package.

## The loss

The market quotes the implied volatilities ``v_1, \dots, v_n`` of European options with strikes ``K_i`` and maturities ``T_i``. A model with parameters ``p`` gives the prices ``C_i(p)``. The model volatility ``\sigma_i(p)`` is the volatility that gives the same price in the formula of Black and Scholes ``C_{bs}``:

```math
C_{bs}(S_0, K_i, r_i, T_i, \sigma_i(p), d_i) = C_i(p) .
```

The calibration minimizes half the sum of the squared errors in volatility:

```math
p^*(v) = \arg\min_p L(p, v), \qquad L(p, v) = \frac12 \sum_{i=1}^n e_i(p)^2, \qquad e_i(p) = \sigma_i(p) - v_i .
```

Volatilities put all the quotes on one scale. The price of an option far out of the money is small, so an error in price that is small at the money is a large error in volatility there.

The derivative of a model volatility is the derivative of the price divided by the vega ``\nu_i = \partial C_{bs} / \partial \sigma`` at ``\sigma_i``:

```math
\frac{\partial \sigma_i}{\partial p_j} = \frac{1}{\nu_i} \frac{\partial C_i}{\partial p_j} .
```

A small vega makes this derivative, and any error of the pricing method, large. This is why [`reliable_quotes`](@ref) leaves out the quotes with a small vega.

## The search

The parameters of a model have constraints: a volatility is positive, a correlation is between ``-1`` and ``1``. The search runs over unconstrained variables ``x``, with ``p = p(x)`` valid for every ``x``. In the example of Heston, ``\sigma = e^{x_1}`` and ``\rho = \tanh x_4``. [`default_parametrization`](@ref) lists the variables of each model.

An optimizer, LBFGS by default, first finds the region of the minimum. The Levenberg–Marquardt method then goes to the point where the gradient of ``L`` vanishes. With the Jacobian ``J = \partial e / \partial x``, each of its steps ``\delta`` solves

```math
\left(J^\top J + \mu D\right) \delta = -J^\top e, \qquad D = \operatorname{diag}\left(J^\top J\right) .
```

For a small damping ``\mu`` this is the step of Gauss and Newton. For a large ``\mu`` it is a short step down the gradient, scaled by ``D``. The method accepts a step that decreases the loss and then divides ``\mu``. It rejects any other step and multiplies ``\mu``.

## [What the quotes determine](@id identifiability-mathematics)

Near the minimum, a move ``\delta`` of the variables changes the model volatilities by about ``J \delta``. Take the singular value decomposition ``J = U S V^\top``. A move of length one along the column ``V_k`` changes the volatilities by the singular value ``s_k``. If ``s_k`` is small, the quotes hardly see that combination of parameters.

The figure shows such a case, for the Heston model and the DAX quotes of the [first example](tutorial.md). The loss changes little along the valley: the quotes accept a faster mean reversion ``\kappa`` if the volatility of the variance ``\sigma`` is higher too.

![Level sets of the loss in the plane of kappa and sigma: a long valley, with the optimum inside](assets/figures/landscape-light.svg)![Level sets of the loss in the plane of kappa and sigma: a long valley, with the optimum inside](assets/figures/landscape-dark.svg)

[Adjust the calibration](calibration.md#See-what-the-quotes-determine) computes the singular values for your own market.

## The derivatives of the calibration

At the minimum ``x^*`` the gradient of the loss is zero. This is the optimality condition:

```math
g(x^*, v) = \frac{\partial L}{\partial x}(x^*, v) = J^\top e(x^*) = 0 .
```

It defines ``x^*`` as a function of the quotes. The implicit function theorem ([Dini's theorem](references.md#Implicit-function-theorem)) gives the derivative of this function where ``L`` is twice continuously differentiable and its Hessian ``H`` is invertible:

```math
\frac{\partial x^*}{\partial v} = -\left(\frac{\partial g}{\partial x}\right)^{-1} \frac{\partial g}{\partial v} = H^{-1} J^\top,
\qquad H = \frac{\partial^2 L}{\partial x^2} = J^\top J + \sum_{i=1}^n e_i \, \frac{\partial^2 e_i}{\partial x^2} ,
```

since ``\partial g / \partial v = -J^\top``. The chain rule gives the parameters: ``\partial p^* / \partial v = (\partial p / \partial x) \, H^{-1} J^\top``.

Three facts follow:

- The path of the optimizer does not enter. Only the solution does, so no package differentiates the iterations.
- The condition ``g = 0`` must hold. This is the reason for the Levenberg–Marquardt stage: an optimizer that stops at its own tolerance is not close enough.
- ``H`` contains second derivatives of the prices. They converge later than the prices as the pricing method gets more accurate, so sensitivities need a tighter method than parameters do.

### The spot, the dividends and the rates

The same theorem holds for any other number ``m`` of the market: the spot, a dividend or a rate. It moves the model volatilities at fixed strikes and fixed quotes, so ``\partial g / \partial m`` is a mixed derivative of the loss:

```math
\frac{\partial x^*}{\partial m} = -H^{-1} \frac{\partial^2 L}{\partial x \, \partial m},
\qquad \frac{\partial^2 L}{\partial x \, \partial m} = J^\top \frac{\partial e}{\partial m} + \sum_{i=1}^n e_i \, \frac{\partial^2 e_i}{\partial x \, \partial m} .
```

### Quotes given as prices

A quoted volatility depends on the quoted price ``c_i`` through the inverse of the vega at the quote, ``\partial v_i / \partial c_i = 1 / \nu_i``. The sensitivities to the prices are therefore

```math
\frac{\partial p^*}{\partial c} = \frac{\partial p^*}{\partial v} \operatorname{diag}\left(\frac{1}{\nu_1}, \dots, \frac{1}{\nu_n}\right) .
```

## The sensitivities of a contract

Let ``V(p, m)`` be the value of a contract priced with the calibrated model. It depends on the quotes only through the parameters:

```math
\frac{\partial}{\partial v} V\big(p^*(v), m\big) = \left(\frac{\partial V}{\partial p}\right)^{\!\top} \frac{\partial p^*}{\partial v} .
```

It depends on the spot, a dividend or a rate twice, directly and through the calibration:

```math
\frac{d}{d m} V\big(p^*(m), m\big) = \frac{\partial V}{\partial m} + \left(\frac{\partial V}{\partial p}\right)^{\!\top} \frac{\partial p^*}{\partial m} .
```

A forward mode carries ``H^{-1} J^\top`` times a direction for each input. A reverse mode solves one linear system with ``H^\top`` for each output and multiplies the solution by ``J``, however many quotes there are.

## The sizes of the methods

A Fourier method computes a price from the characteristic function ``\varphi`` of the log-price. Two sources of error decide its size.

**`CosMethod`** expands the density of ``y = \log(S_T / K)`` in cosines on an interval ``[a, b]``:

```math
C \approx e^{-r T} \sum_{k=0}^{N}{}^{'} \operatorname{Re}\left[\varphi\left(\frac{k \pi}{b - a}\right) e^{-i k \pi \frac{a}{b - a}}\right] V_k ,
```

where the ``V_k`` are the cosine coefficients of the payoff and the prime halves the first term. The error comes from the mass of the density outside ``[a, b]``, and from the terms after ``N``. The first asks for a wide interval, and heavy tails make it wider. The second asks for more terms when the interval is wide or when ``\varphi`` decays slowly, as for Variance Gamma at a short maturity.

**`LewisMethod`** integrates along a line of the complex plane, with ``k = \log(S_0 / K) + (r - d) T``:

```math
C = S_0 e^{-d T} - \frac{\sqrt{S_0 K}}{\pi} e^{-(r + d) T / 2} \int_0^\infty \operatorname{Re}\left[e^{i u k} \varphi\left(u - \frac{i}{2}\right)\right] \frac{du}{u^2 + \frac14} .
```

Here ``\varphi`` is the characteristic function of ``\log(S_T / S_0) - (r - d) T``. The error comes from the frequencies after the largest one, ``A``, and from the distance between the ``N`` nodes. A slow decay of ``\varphi`` asks for a large ``A``, and more nodes do not replace it.

A tolerance, as in `CosMethod(1e-6)`, chooses both sizes for the model and the maturity. A fixed size, as in `CosMethod(512)`, must be large enough along the whole calibration: the optimum can need more terms than the starting point. [Choose a pricing method](methods.md) compares them on market data.

## When the theorem does not hold

- **The loss is not smooth.** A quote with a very small vega, or a pricing method with a large error, makes the loss noisy.
- **The Hessian is singular.** The quotes do not determine a combination of the parameters at all. In the Heston model, ``\kappa``, ``\lambda`` and ``\theta`` enter the prices only as ``\kappa + \lambda`` and ``\kappa \theta``, so the default search keeps ``\lambda = 0``.
- **The point is not a minimum.** `calibrate` warns when the Hessian has a negative eigenvalue. Use a tighter method or another starting point.

The sources of the theorem and of the methods are in the [References](references.md).
