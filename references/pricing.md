# Pricing: the pricing plan of the loss

_Stage 02 reference._ (Layer 3 reference: stable facts, loaded only when a stage CONTEXT.md lists it.)

Files of `src/02_pricing/`: `pricer.jl` (`calibration_method`; `calibration_plan`,
the pricing plan of the loss, with the sizes of a method from a tolerance chosen for the surface, through FinancialMonteCarlo's `init` and
`widen!`, which FinancialFFT implements for its methods; D-011, D-020).

The closed forms (`AnalyticMethod`, the kernels of Black and Scholes, of the lognormal mixture and of the shifted
models, the Mooncake rule on the device and the Reactant check) are in FinancialClosedForms.jl since 0.5 (#19, D-013);
`AnalyticMethod` is exported there only (#112).
