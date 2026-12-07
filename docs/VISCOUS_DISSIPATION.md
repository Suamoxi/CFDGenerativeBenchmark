# B3.3 — Molecular transport and viscous dissipation

## 1. Physical definition

Using the B3.1 convention A_ij = partial_j u_i, define theta=tr(A), S=(A+A^T)/2 and S_star=S-theta*I/3. For an isotropic Newtonian fluid with shear (dynamic) viscosity mu and bulk viscosity zeta,

    tau_visc = 2*mu*S_star + zeta*theta*I
    Phi = tau_visc:A = 2*mu*(S_star:S_star) + zeta*theta^2.

Both viscosities have units Pa*s, gradients are in s^-1 and the volumetric dissipation rate is W/m^3. Phi is a nonnegative kinetic-energy sink and internal-energy source for nonnegative coefficients. It differs from signed pressure–dilatation. The bulk coefficient zeta is not the second viscosity coefficient lambda in the alternative representation tau_visc=2*mu*S+lambda*theta*I; lambda=zeta-2*mu/3. Stokes' hypothesis is zeta=0, not lambda=0. A compressible deformation can produce deviatoric dissipation even under Stokes' hypothesis.

No molecular-transport law is inferred from density, Reynolds number, an EOS or nondimensional reference scales. Eddy viscosity, SGS work, numerical dissipation, heat conduction, entropy production due to heat conduction and native solver energy balance are outside the scope of this step.

## 2. Transport declarations

Attach a case-specific declaration through configure_case_transport(case, configuration). The validated declaration is stored under Case.metadata["transport"], preserving other metadata. Exactly four top-level keys are required: case_id, model, parameters and provenance. The case ID must match and provenance must be nonempty. An identical existing declaration is allowed; conflicting declarations are rejected.

Two restricted molecular models are implemented:

| model | Required parameters |
| --- | --- |
| constant_dynamic_viscosity | dynamic_viscosity_Pa_s, bulk_viscosity_Pa_s |
| sutherland_dynamic_viscosity | reference_dynamic_viscosity_Pa_s, reference_temperature_K, sutherland_temperature_K, bulk_viscosity_Pa_s |

For the constant model, shear and bulk coefficients must be finite nonnegative real numbers. For Sutherland, the reference viscosity and temperature must be strictly positive, the Sutherland temperature nonnegative, and the bulk coefficient explicitly nonnegative. It uses

    mu(T) = mu_ref*(T/T_ref)^(3/2)*(T_ref+C_S)/(T+C_S).

The numerical implementation uses an algebraically equivalent expression with a square root and dimensionless ratios. All local temperatures must be positive finite; nonrepresentable viscosity results are rejected. No invalid point is clipped or omitted. In both declared model families the bulk viscosity is spatially constant. The array-level dissipation kernel independently accepts supplied co-located fields for either viscosity. A temperature-dependent or more general bulk transport model would require an explicitly qualified additional declaration.

Example declaration for a manufactured constant-transport case (not an AVBP preset):

~~~python
from cfdbenchmark.metrics import configure_case_transport

case = configure_case_transport(case, {
    "case_id": case.case_id,
    "model": "constant_dynamic_viscosity",
    "parameters": {
        "dynamic_viscosity_Pa_s": 1.8e-5,
        "bulk_viscosity_Pa_s": 0.0,
    },
    "provenance": "manufactured test; explicit Stokes assumption",
})
~~~

The example's zero bulk viscosity is a deliberate modeling assumption, not an inferred physical property.

A publicly documented CERFACS AVBP AIR example (https://cerfacs.fr/coop/WFC) uses a Sutherland law with mu_ref=1.716e-5 Pa*s, T_ref=273.15 K and coefficient 110.6 K. These values also serve as a manufactured numerical fixture in the tests. They do not prove which molecular transport coefficients or stress law the active M49 AVBP executable uses. At 300 K the stated law yields 1.8459791938944402e-5 Pa*s. For M49, qualify the actual active AIR mixture and AVBP version/viscous stress convention, verify the molecular viscosity against native fields if available, and explicitly establish the bulk coefficient or document a Stokes assumption. No case-specific transport preset is supplied in this milestone.

## 3. Array-level API and statistics

~~~python
from cfdbenchmark.operators import periodic_velocity_gradient
from cfdbenchmark.metrics import (
    dynamic_viscosities, viscous_dissipation, viscous_dissipation_statistics,
)

A = periodic_velocity_gradient(velocity, spacing)
mu, zeta = dynamic_viscosities(case, temperature=temperature)
rates = viscous_dissipation(A, shear_viscosity=mu, bulk_viscosity=zeta)
report = viscous_dissipation_statistics(
    A, shear_viscosity=mu, bulk_viscosity=zeta, volume_weights=volume_weights,
)
~~~

The gradient is a finite real array with trailing [3,3] axes. The two coefficients may be scalars or arrays matching the leading support exactly; arbitrary broadcasting between unequal supports is rejected. No mutation of input arrays. The implementation uses the existing strain_rate(..., deviatoric=True), scales the owned strain tensor by sqrt(mu) before squaring and scales theta by sqrt(zeta) before squaring. This directly computes nonnegative terms, rather than subtracting two positive squared norms. The result contains shear, bulk and total arrays in W/m^3. Nonfinite intermediate/result states are rejected.

Statistics require explicit finite positive volume weights in m^3 with the exact leading shape. The existing B1.3 weighted moment kernel is used for each contribution. Report separate means, integrated instantaneous power in W, signed numerical closure error (total minus shear plus bulk), RMS total dissipation, the bulk fraction of mean total dissipation (undefined at zero total), and volume-weighted viscosity means/minima/maxima. Variance has squared rate units and standardized skewness/kurtosis are dimensionless. Missing/invalid values are not dropped or replaced; a failed prerequisite makes the full diagnostic unavailable in the snapshot wrapper.

For constant spatial mu and zeta on the full uniform periodic grid, the B3.1 discrete identities yield

    <Phi> = mu*<|omega|^2> + (4*mu/3+zeta)*<theta^2>.

This is a numerical integral identity for the commuting skew-adjoint centered derivatives, not a local formula. It does not generally hold with variable coefficients, arbitrary weights or trimmed domains. The production calculation always evaluates the local strain-based expression; the identity is a manufactured verification check. The centered stencil attenuates high-wavenumber derivatives and is blind to alternating Nyquist modes. Thus agreement with the identity does not establish a native AVBP dissipation estimate.

The full gradient and its strain tensor each require 72 bytes per node in float64. The strain array is temporary and reused for the scaled contraction. The snapshot wrapper also requires velocity and local scalar arrays. Large-mesh memory/runtime qualification is still open; do not infer production scalability from the small manufactured cases.

## 4. Snapshot API

~~~python
from dataclasses import replace
from cfdbenchmark.metrics import snapshot_viscous_dissipation

# case is explicitly configured with molecular transport and,
# for Sutherland, a qualified EOS.
s = replace(snapshot, case=case)
result = snapshot_viscous_dissipation(s, grid, policy="periodic_quotient")
if result["status"] == "ok":
    print(result["mean_dissipation_W_m3"])
    print(result["mass_specific_dissipation_m2_s3"])
~~~

The wrapper uses the existing qualified unique uniform periodic Cartesian support, reconstructs velocity from density and three momenta, and reconstructs EOS temperature from all five conservative fields only for Sutherland. It does not substitute stored auxiliary velocity, temperature or viscosity. The constant model needs no EOS or total energy. Native keep input retains the raw endpoint audits of present scalar nodal dependencies (four conservative fields for constant, five for Sutherland). Retained unique values are used for diagnostics, without repairing invalid duplicates. For temperature-dependent transport, native EOS reconstruction is pointwise before selecting retained values, so a defective duplicate cannot affect a different unique node's temperature. Reduced policies have no independent duplicate observations.

The qualified uniform nodal quadrature supplies the physical volume. The snapshot result additionally reports mean density and the mass-specific mean dissipation of each contribution, <Phi>/<rho> in m^2/s^3, equal to a mass-weighted mean of local Phi/rho. It is not the unweighted volume average of Phi/rho. The report retains the actual transport declaration and EOS provenance when required. Missing transport, absent EOS for Sutherland, invalid temperature/density/velocity or missing/mixed fields produce status=unavailable with reason. Wrong geometry/order or endpoint policy is a structural error. Protocol viscous_dissipation_si_v1. No B1/B2 integrated runner or case presets are modified; B3.4 will integrate already computed gradients and reconstructed fields without retaining full tensors across the population.

## 5. Numerical verification and remaining qualification

The 50 focused transport and numerical tests in tests/test_viscous_dissipation.py passed in an isolated source tree. They verify explicit case configuration, refusal of missing bulk parameters and conflicts, Sutherland against an independent expression, analytic shear, deviatoric deformation, rotation and isotropic expansion/compression, local stress contraction with variable coefficients, weighted and integrated statistics, constant-viscosity periodic identity on odd/even grids, zero-rate undefined quantities, invalid input and overflow behavior. Independent deterministic checks on 100 manufactured periodic fields gave maximum discrepancies of 4.10e-16 for the local stress contraction (maximum absolute difference normalized by maximum direct dissipation), 5.64e-16 for weighted mean dissipation, 4.78e-16 for the constant-viscosity periodic identity, and 7.69e-16 for Sutherland viscosity. The code used the exact pinned contracts.py and differential.py; the necessary B1.3 statistical helper bodies were reproduced from pinned source. See TRACEABILITY.md for hashes and environment.

The 20 additional snapshot regression cases cover both transport models, both EOS models for Sutherland, all three periodic endpoint policies, storage permutation and ignored auxiliary fields, analytic dissipation and mass-specific normalization, native duplicate defects, missing/invalid prerequisites, constant transport without EOS/energy and geometry/policy rejection. They have been added but not executed locally because direct GitHub checkout was blocked by DNS. Run the complete supported-environment regression (449 expected with all optional dependencies). No native M49 viscosity/gradient comparison, active bulk-viscosity qualification, real-artifact evaluation, model assessment or production-scale resource measurement was performed. The user reports all B3.2 tests passed. B3.4 integration and the M49 transport qualification remain next; the earlier B2 report-integrity and maximum individual Favre-closure checks are separate open qualification items.

## Population integration

The user reports the complete B3.3 cluster regression passed. B3.4 shares EOS fields and a full gradient within each B3 realization, reusing local rate arrays for the original dissipation reduction. The M49 B3 preset deliberately omits transport_file pending native qualification. Without transport, dissipation is unavailable and kinematics/pressure diagnostics remain independently available. See [integrated B3](INTEGRATED_B3.md).
