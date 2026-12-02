# B2.2a — Domain Favre velocity statistics

## Scope and input contract

The standalone favre_velocity_report(snapshot) requires the canonical SI fields rho, rhou, rhov and rhow on common node or cell support with explicit positive volume/area quadrature. It deliberately does not require rhoE, an EOS or any particular mesh topology. It does not derive velocity from independent auxiliary fields. It is a domain diagnostic, not a local Favre filter or SGS closure. This step does not modify the B1 integrated runner, earlier observable definitions or the case EOS declarations.

Let w_i be the physical quadrature weight, V=sum(w_i), m_i=w_i*rho_i, M=sum(m_i), and rho_bar=M/V. In 3D V is in m^3 and M is in kg; for a 2D area measure they are in m^2 and kg/m (per unit out-of-plane length). The Reynolds average uses w_i/V; the Favre average uses m_i/M.

## Physical observables

For each realization, report the three velocity means and full 3x3 covariance/correlation matrices under both measures, population component moments (mean, variance, standard deviation, standardized skewness, non-excess kurtosis, min/max) and half the covariance trace. Write u_bar for the Reynolds mean and u_tilde for the Favre mean:

    C_R = sum_i (w_i/V) (u_i-u_bar) (u_i-u_bar)^T
    C_F = sum_i (m_i/M) (u_i-u_tilde) (u_i-u_tilde)^T
    k_R = tr(C_R)/2
    k_F = tr(C_F)/2

These are domain velocity covariance tensors, in m^2/s^2, not local filtered stresses. The B1.3 weighted moments and covariance implementations are reused; an exactly constant component has zero variance, undefined standardized skewness/kurtosis and undefined correlations with that component.

The reported mass-weighted mean of u-u_tilde should be zero up to floating-point rounding. Compute the turbulent mass flux directly as

    a = <rho (u-u_bar)> = <rho' u'> = rho_bar*(u_tilde-u_bar)

in kg/(m^2*s). Constant density gives identical Reynolds and Favre moments and zero turbulent mass flux up to rounding.

## Direct kinetic-energy decomposition

In specific-energy units (m^2/s^2), evaluate

    total = sum_i (m_i/M) |u_i|^2/2
    bulk = |u_tilde|^2/2
    fluctuation = k_F
    closure_error = (total-bulk)-fluctuation.

The total is evaluated using square-root mass fractions, and the fluctuation term comes directly from the centered covariance, not the difference total-bulk. This is independent of the B1.7 algebraic remainder. The B1.7 historical zero-mode quantities remain unchanged. The direct computation preserves small fluctuation energy when subtracting two large floating-point energies would lose it. The signed closure error is retained without clipping; it is a numerical residual and may be nonzero due to cancellation. Report closure_error/total only for positive total energy. Its smallness does not guarantee accurate recovery of a very small fluctuation from an algebraic subtraction.

Multiply each specific energy (including its residual) by rho_bar to obtain mean volumetric energy density (J/m^3), and by M to obtain integrated energy (J) in 3D. In 2D integrated_J is None; do not silently assume unit thickness or relabel an area integral as joules.

## Validity and API

Require finite strictly positive rho, all three finite co-located momentum densities, explicitly qualified spatial weights and finite positive representable mass and normalized measures. All reductions use float64. Undefined or nonrepresentable results make the full velocity report unavailable with a reason, rather than dropping invalid points or repairing fields. This is deliberately separate from conservative or thermodynamic admissibility. Do not interpret unavailable values as zero. The report operates on the supplied mesh support; for periodic fields supply the already qualified native or unique view explicitly. It does not remove duplicate endpoints or qualify mesh topology itself.

~~~python
from cfdbenchmark.metrics import favre_velocity_report

report = favre_velocity_report(snapshot)
if report["status"] == "ok":
    print(report["reynolds"]["tke_m2_s2"])
    print(report["favre"]["tke_m2_s2"])
    print(report["favre"]["covariance"])
    print(report["kinetic_energy"]["integrated_J"])
~~~

The report protocol is favre_velocity_si_v1. Keys include support, physical_measure, measure_unit, mass_measure, mass_measure_unit, mean_density_kg_m3, reynolds, favre, turbulent_mass_flux_kg_m2_s, mass_weighted_fluctuation_mean_m_per_s, and kinetic_energy. Each of the latter energy representations contains total, bulk, fluctuation, closure_error. The relative closure residual is recorded separately.

B2.2b implements the spectrum of sqrt(rho)*(u-u_tilde) on a qualified periodic grid, using the same domain Favre mean without subtracting the transformed field's own spatial mean. The complete spectral sum reproduces rho_bar*k_F. See [Favre spectra](FAVRE_SPECTRA.md). Joint PDFs and population integration remain subsequent milestones.

## Verification

The 16 new focused tests cover analytical nonuniform density/measure statistics, full covariance and component moments, energy closure, uniform-density equivalence, constant velocity, Galilean invariance, density and quadrature scaling, permutation invariance, strong-bulk/weak-fluctuation cancellation, node/cell support and area units, missing/invalid conservative fields and weights, numerical mass overflow/underflow and zero energy. The 41 previously tested EOS tests also pass in the isolated verification tree. An additional independent 100-field quadrature regression checks the covariance, TKE, integrated kinetic energy, mass flux and closure. See TRACEABILITY.md for verification scope and limits. Run the complete supported-environment suite (209 expected tests with optional dependencies); no new model assessment or native solver validation is needed for the manufactured Favre checks.

## Population integration

B2.2d uses this direct Favre report on the qualified unique periodic view of every realization. Its component statistics, covariance/correlation, TKE, mass flux and specific/volumetric/integrated energy quantities receive separate unpaired scalar comparisons. The direct B2 kinetic energy is not a replacement of B1.7's historical algebraic remainder. See [integrated B2](INTEGRATED_B2.md).
