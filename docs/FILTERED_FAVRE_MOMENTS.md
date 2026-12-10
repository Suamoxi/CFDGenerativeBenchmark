# B4.2 — Favre-filtered moments, SGS stress and EOS pressure commutator

## 1. Scope

This milestone evaluates local moments at one explicitly selected filter width on the qualified unique uniform periodic Cartesian lattice. It reuses the positive same-grid PeriodicSpatialFilter from B4.1 and the B2.1 EOS backends. It does not construct a coarse mesh, apply grid restriction, identify the implicit AVBP LES filter, calculate transfer rates or evaluate a population. It describes the scales represented in the input; for an LES input the resulting subfilter quantities are not the missing DNS-to-LES closure.

The scientific precedents are the pinned dnstoles same-grid filters and directly accumulated conservative/primitive/second moments in analysis/hit_sgs_ensemble.py at commit 834ac70469671bb78e962f0ac66f0cbc819b68d7 (see FILTER_OPERATORS.md). Do not use the older constant-gamma recovery of stress from an inviscid momentum correction with the tabulated AIR EOS. No upstream or B1–B3 implementation is changed.

## 2. Local filtered moments

For G=G_Delta, density rho>0 and momentum m=rho*u, define

    r = G(rho)
    m_bar = G(m)
    u_tilde = m_bar/r
    u_bar = G(u)
    b = m_bar - r*u_bar
    tau_ij = G(rho*u_i*u_j) - m_bar_i*m_bar_j/r.

All moments use one filter. Here tau has units Pa and is a density-weighted, unnormalized covariance, not specific stress or viscous stress. With normalized nonnegative geometric weights w(x,y), in exact arithmetic

    tau_ij(x) = sum_y w(x,y)*rho(y)*(u_i(y)-u_tilde_i(x))*(u_j(y)-u_tilde_j(x)).

The normalized local Favre probability weights are w*rho/r, so tau/r is their covariance. Consequently tau is positive semidefinite for positive density and the B4.1 filters. No such claim is made for signed Galerkin or spectral projections.

The numerical implementation chooses a spatially constant velocity anchor c=u[0,0,0] in Cartesian order and sets v=u-c. The equivalent shifted expression

    tau_ij = G(rho*v_i*v_j) - G(rho*v_i)*G(rho*v_j)/r

reduces cancellation of large bulk kinetic-energy terms. The six independent symmetric components are filtered separately, and the off-diagonal entries are reflected exactly. Compute b=G(rho*v)-r*G(v) and u_bar=c+G(v). The returned conservative r and m_bar are directly filtered, and u_tilde is their ratio. The shifted and unshifted identities agree algebraically; at finite precision their independently computed quantities need not be bitwise equivalent. Shifting does not restore fluctuations already lost in the represented input momentum.

If the actual implemented filter is the exact identity (each axis is skipped by B4.1), tau and b vanish analytically and the returned covariance, SGS energy and partition residuals are exactly zero. This explicit identity case is not clipping computed stress eigenvalues. All nontrivial filters retain the raw computed stress, including finite roundoff-induced negative eigenvalues.

The retained kinetic-energy fields in J/m^3 are

    K_bar = G(0.5*rho*|u|^2)
    K_res = 0.5*m_bar dot u_tilde
    K_sgs = 0.5*tr(tau)
    E_closure = K_bar-K_res-K_sgs.

Compute the first two energies independently, not by defining K_bar as the sum of resolved and subfilter energy. Also retain the same partition residual in the shifted frame to diagnose cancellation at high bulk velocities. The snapshot report records each mean in J/m^3, integrated J using the qualified uniform cell-volume quadrature, the maximum absolute original/shifted closure errors, the raw minimum eigenvalue and the raw fractions of negative stress eigenvalues and negative SGS kinetic energy. A node is counted in the negative-eigenvalue fraction if its smallest eigenvalue is strictly negative. These raw fractions are numerical diagnostics, not acceptance thresholds; tiny cancellation-induced negative values do not imply a nonphysical exact covariance. No PSD projection or clipping is performed.

The density-velocity covariance b in kg/(m^2*s) is essential for baropycnal work in B4.3. It cannot be computed by substituting the Favre velocity for u_bar. The covariance and stress are Galilean invariant in exact arithmetic. The filter preserves uniform-volume density/momentum means up to roundoff.

## 3. Filtered pressure and the pressure commutator

Independently filter total energy:

    U_bar = (r, m_bar, G(rho E)).

The B2 EOS applied to U_bar recovers a thermodynamic state whose specific internal energy is

    e_res = (G(rho E) - K_res)/r
          = G(rho e)/r + K_sgs/r.

This is different from the filtered fine internal energy per unit mass. Define two pressures:

    p_bar = G(p(U))
    p_res = p(U_bar)
    delta_p = p_bar - p_res.

For a calorically perfect ideal gas with constant gamma and constant datum e0,

    p(U) = (gamma-1)*(rho E - K - rho*e0),

and linear filtering yields exactly

    delta_p = -(gamma-1)*K_sgs.

This relation is a numerical check for that backend only. A tabulated caloric law is nonlinear in internal energy; no global gamma or inferred pressure correction is imposed. Reconstruct the two pressures independently from the declared EOS. The actual pressure commutator can therefore reflect nonlinear thermodynamic averaging as well as subfilter kinetic energy. The future physical Euler momentum-flux correction is tau_ij+delta_p*delta_ij, not tau alone.

Positive filtering and fine thermodynamic admissibility do not imply that the filtered conservative state belongs to a bounded EOS table: the filtered-state internal energy includes subfilter kinetic energy. Retain fine and filtered-state B2 admissibility reports separately. The kinematic moments do not require total energy or EOS. A finite available total energy is filtered even when the EOS is absent. The filtered fine pressure requires finite positive reconstructed pressure throughout the unique source support; never filter an invalid pressure using a finite-subset mask. Reconstructed pressure_fine, pressure_resolved and temperature_resolved retain their signed invalid values or NaNs when present. Valid p_bar may remain available even if p_res cannot be used. The pressure commutator requires both pressures to be finite and positive throughout. The constant-gamma residual field in the report is null for a tabulated EOS. Neither positivity of a filtered state nor reconstruction from a filtered field can erase invalid fine-state observations.

## 4. API and resource implications

~~~python
from cfdbenchmark.operators import PeriodicSpatialFilter
from cfdbenchmark.metrics import filtered_favre_moments, snapshot_filtered_favre_moments

# Array-level API: density has spatial shape, momentum has trailing size 3.
g = PeriodicSpatialFilter(grid.shape, grid.spacing, width_m=delta, kind="top_hat")
fields = filtered_favre_moments(density, momentum, g)
tau = fields["tau"]
ksgs = fields["kinetic_sgs"]

# Snapshot API includes the separately reconstructed/filter pressure fields.
result = snapshot_filtered_favre_moments(
    snapshot, grid, policy="periodic_quotient", width_m=delta, kind="top_hat",
)
report = result["report"]
local_fields = result["fields"]
~~~

The array-level API accepts the positive B4.1 filter type, not arbitrary signed or unknown callable restrictions. All fields are float64 on the exact declared shape; invalid/nonrepresentable inputs and moment outputs raise ValueError. Geometry qualification and physical spacing are caller prerequisites. The snapshot wrapper verifies qualified order, lengths and weights through the existing B1.4 helper, records filter kind/width/width-over-spacing, retains raw endpoint dependency audits for native keep support and uses only retained unique nodal fields. It does not repair duplicates. A lightweight unique nodal mesh is used for the native EOS views, avoiding rebuilding wrapped cell connectivity. Derived pressure uses the conservative fields, never independently supplied p/T/u.

Protocol filtered_favre_si_v1. The returned fields are in Cartesian order, not original exporter order; the separate report contains explicit field units, family availability and no full local arrays. A caller may use the report for strict JSON. In-memory fields may contain invalid EOS values and should not be serialized as the JSON report. Reuse these moments for B4.3 and later B4.4; do not retain full fields for all realizations and scales. The full stress output alone requires 72 bytes per node in float64. The shifted velocity, filtered momentum, pressure and energy arrays and transient EOS calculations add to this cost. The six symmetric components are evaluated one at a time; the eigenvalue diagnostic uses blocks of at most 65536 tensors. No production memory or runtime claim is made, and the standalone wrapper does not yet reuse B2 reconstruction from the integrated runner.

## 5. Verification

The 24 focused tests in tests/test_filtered_favre.py passed in an isolated source tree with the exact B4.1 filtering.py source blob f181726281a49ac7ee7a77dde5f26ce7d6ac17a2. Tests cover two filters, odd/even and rectangular grids, comparison with direct raw second moments and independent explicitly centered local covariance, exact two-state density-weighted partition, symmetry/PSD, large representable Galilean shifts, uniform velocity with variable density, exact identity filter, invalid/nonrepresentable input and preservation of negative numerical diagnostics. The identity case was made explicit after the initial subtraction-based identity test exhibited a 3.55e-15 Pa rounding difference.

For the independent 100-case regression (seed 42, shapes 3–13, spacings 0.08–0.4 m, random physical width between min(h) and min(L), alternating positive kernels, density 0.2–3 kg/m^3 and manufactured velocity with a constant bulk component), maximum local covariance discrepancy at three independently summed nodes per field divided by max(1 Pa,max|tau|) was 2.8221659701477266e-15. Maximum original energy closure normalized by max(K_bar) was 7.966232882795311e-16; shifted closure normalized by max(1 J/m^3,max|tau|) was 7.119974277627597e-15. Maximum b discrepancy and momentum mean error normalized by max(1,max|m|) in SI were 7.590920201851492e-16 and 6.569681847620565e-16. The minimum normalized stress eigenvalue was -4.451349827899433e-15. These are manufactured float64 numerical tests, not native or production-scale qualification.

Sixteen additional snapshot regressions in tests/test_filtered_favre_snapshot.py cover both EOS models with a nonzero energy datum and different caloric intervals, all three periodic endpoint policies, storage permutation, preservation of filtered energy, auxiliary-field exclusion, analytic pressure commutator, invalid fine pressure, a fine-admissible but filtered-out-of-table state, missing EOS/energy, mixed support and nonfinite energy, defective native duplicates, invalid unique kinematics and structural geometry/width errors. They have been syntax checked but not executed because direct GitHub checkout was blocked by DNS. Run the complete supported cluster suite (550 expected with optional dependencies). The separate B4.1 cross-repository parity-script output has not been supplied. No new real M49 evaluation or native AVBP qualification occurred. B4.3 will compute deformation work, baropycnal work and filtered pressure conversion using these moments and the existing centered gradient; B4.4 will integrate selected explicit scales. B2 report integrity, maximum individual Favre closure, molecular transport and production resource qualification remain separate items.

## Subsequent transfer diagnostics

The user reports the complete B4.2 cluster regression passed. B4.3 now reuses the B4.2 moments and fine-filtered pressure for signed deformation work, baropycnal work, their sum, resolved/Favre pressure conversion and the filtered fine/subfilter pressure conversion. An invalid EOS of the filtered state does not by itself invalidate these pressure-dependent diagnostics. See [interscale transfer](SGS_TRANSFER.md). No B4.2 moment definition or EOS backend is changed.

## Multiscale population integration

B4.4 factors the existing qualified snapshot wrapper into a shared private helper, allowing reuse of the B2 fine EOS fields/report. The standalone public API continues to reconstruct its own fine state. Each filtered state is reconstructed independently. The six symmetric stress components and three density-velocity covariances are compared as scalar distributions at each explicit scale; raw negative stress/energy diagnostics are retained. See [integrated B4](INTEGRATED_B4.md).

## Nested positive restriction

B4.5a factors the existing centered Favre-moment algebra into a private shared helper accepting explicit source/target shapes. The public same-grid filter API and B4.4 use the original definitions. Nested volume restriction reuses the same covariance, energy partition and raw negativity conventions. All 24 original array-level Favre tests passed after the extraction. See [nested restriction and Euler flux](NESTED_EULER_FLUX.md).
