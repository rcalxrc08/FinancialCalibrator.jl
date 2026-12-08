# Pricing: AnalyticMethod and the pricer hook

_Stage 02 reference._ (Layer 3 reference: stable facts, loaded only when a stage CONTEXT.md lists it.)

Files of `src/02_pricing/`: `pricer.jl` (`calibration_method`; `maturity_method`, `method_covers` and `method_union`,
the per-maturity sizing of a method from a tolerance, implemented for `LewisMethod(ε)` by
`ext/FinancialCalibratorFinancialFFTExt.jl`, #47, D-011).

The closed forms (`AnalyticMethod`, the kernels of Black and Scholes, of the lognormal mixture and of the shifted
models, the Mooncake rule on the device and the Reactant check) are in FinancialClosedForms.jl since 0.5 (#19, D-013);
FinancialCalibrator re-exports `AnalyticMethod`.
