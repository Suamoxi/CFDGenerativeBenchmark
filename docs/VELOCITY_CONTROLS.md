# B5.1a — Controlled velocity defects

## Purpose and qualification

The user reports the B4.5c.3b cluster regression passed (887 expected, actual count not supplied). B5 moves from numerical verification to physical discrimination. This first checkpoint defines four source-derived velocity controls with known invariants and deliberate changes, reusing the qualified periodic Cartesian operators. No real reference or generated artifact is evaluated here. The control families isolate different kinematic mechanisms but are not generally single-observable interventions in compressible flow.

## Definitions

Write u = mean(u) + u', with the uniform physical volume mean on unique periodic support. Let a(k) be the Fourier coefficient of u', using the B1.5 signed wave-vector convention. The array interface accepts finite real velocity [Nx,Ny,Nz,3] in m/s and physical spacing in m.

| Control kind | Required parameter | Preserved by construction in exact arithmetic | Intended perturbation |
| --- | --- | --- | --- |
| shared_phase | seed | Mean and every modal velocity cross-product a_i conj(a_j), including each component power, all Reynolds second-order velocity correlations and Helmholtz energies | Common mode phases and generally higher-order spatial organization, velocity coupling to unchanged thermodynamic fields |
| independent_phase | seed | Mean and each component's modal power | Relative phases and cross-component coherence, which can change longitudinal energy |
| helmholtz_fraction | dilatational_fraction in [0,1] | Mean, retained total Reynolds fluctuation energy and excluded Nyquist content | Prescribed solenoidal/dilatational repartition on the Hermitian-safe support |
| top_hat | width_m | Mean, same mesh | Scale-dependent attenuation using the existing positive B4.1 filter; no energy renormalization |

For both phase controls, multiply each velocity coefficient by a unit-modulus random phase. Obtain the phase from the normalized FFT of real standard-normal noise, ensuring Hermitian compatibility (including real signs on self-conjugate modes); set the zero-mode multiplier to one. The independent control uses a separately drawn phase field for each component; the shared control uses the same phase field for all three. No Gaussian velocity amplitude distribution or preservation of nonlinear statistics is claimed. Independent phases need not attain any predetermined longitudinal fraction. A common phase preserves the full modal spectral tensor, including the cross terms responsible for longitudinal cancellation. Mean-preserving inverse reconstruction is qualified using the existing real-inverse absolute/relative roundoff convention.

For Helmholtz targeting, reuse the existing B1.5 real-inverse decomposition. On the safe nonzero support (excluding all even-grid Nyquist planes), let s,d be the transverse and longitudinal fields and Es,Ed their spatial Reynolds energies 0.5*mean(|s|^2), 0.5*mean(|d|^2), E=Es+Ed. For target chi, form

    v = (u - s - d) + sqrt((1-chi)*E/Es) s + sqrt(chi*E/Ed) d.

Use zero weight for an exactly zero requested share. Reject requests requiring a component at or below 1e-14 of retained total energy, or retained energy at or below 1e-14 of original Reynolds energy. Do not invent modes or amplify roundoff to create a missing component. The threshold is a numerical representability convention, not a physical tolerance. Retain the source mean and excluded modes instead of silently deleting them. In particular chi=1/3 denotes the specific retained unweighted Reynolds velocity fraction, not the all-mode raw fraction, Favre TKE fraction, or a prescribed dilatation/vorticity RMS ratio. Reweighting changes component spectra in general and does not guarantee per-shell fractions. No FD2 divergence constraint is claimed.

Top-hat smoothing uses PeriodicSpatialFilter with the explicit width and unchanged kernel, not a new filter. Small widths can produce the identity, so the caller must select a nontrivial control scale; no universal severity inference.

## Conservative reconstruction and physical audits

For a complete finite conservative input with positive density, compute internal energy density I = rhoE - |m|^2/(2*rho), using the existing scaled kinetic-density kernel. For controlled velocity v, reconstruct

    rho_control = rho
    m_control = rho v
    rhoE_control = I + |m_control|^2/(2*rho).

Thus density and internal-energy density are preserved in exact arithmetic; pressure and temperature are unchanged for the existing fixed-composition ideal-gas EOS at a representable admissible source state. The independent EOS audit verifies the actual floating-point state rather than presuming validity. This design does not preserve pointwise total energy, integrated momentum, total energy or Favre energy in general at variable density. Constant-density phase and Helmholtz controls preserve integrated momentum and total energy in exact arithmetic. Smoothing deliberately reduces Reynolds fluctuation energy without converting the removed energy to heat. This is a synthetic intervention, not an evolution satisfying the compressible Navier–Stokes equations. Do not use it as physical data augmentation without further justification.

Array interfaces:

    from cfdbenchmark.controls import velocity_control, conservative_velocity_control
    v = velocity_control(u, spacing, kind="independent_phase", seed=42)
    V = conservative_velocity_control(U, spacing, kind="helmholtz_fraction",
                                     dilatational_fraction=1/3)

Both return arrays, not mutation of the input. The array conservative kernel does not infer a caloric law or check thermal admissibility.

The qualified snapshot adapter requires finite five-channel conservative data with an explicit admissible B2 EOS on unique support; missing/invalid prerequisites raise, with no silent skip or repair. Validate actual mesh order and weights, record original duplicate endpoint audit for keep, and return synthetic data only on periodic_quotient support. Do not fabricate observed duplicate endpoints or carry stale native auxiliary fields into synthetic snapshots. Retain the original case and provenance with a separate control report. The report (velocity_defect_control_si_v1) contains source/control EOS audits, density/internal-energy changes, dimensional conservative integral changes, and independent source/control Reynolds energies, velocity means, Hermitian-safe budgets and excluded Nyquist energy. The direct snapshot view retains the source sample ID for the associated audit. The population wrapper gives explicit synthetic identities.

    from cfdbenchmark.controls import snapshot_velocity_control, velocity_control_population
    result = snapshot_velocity_control(snapshot, grid, policy="periodic_quotient",
                                       kind="independent_phase", seed=42)
    controls = velocity_control_population(reference, grid,
                    population_id="independent_phase_42",
                    policy="periodic_quotient",
                    kind="independent_phase", seed=42)

The lazy generated-role control Population retains the source split, derives synthetic IDs from the explicit control population ID and source IDs, records source population and sample provenance, and generates a deterministic per-source seed from SHA-256 of the base seed, source population ID and source sample ID. The same source population identity and seed reproduce the same control irrespective of traversal order. Each load recomputes one synthetic snapshot; no caching or whole-ensemble fields. The output policy is always periodic_quotient. The ordinary evaluate_periodic_hit or evaluate_b45_campaign API can accept this population as the generated argument with generated_policy="periodic_quotient" and the explicit reference policy. These source-derived populations are correlated with their references and are not independent reference uncertainty samples. The standalone control report is in snapshot provenance; a complete persisted negative-control discrimination campaign and its source audit tables follow in B5.1b. No actual discrimination against sampling variability is yet measured.

## Verification

47 focused array tests passed in 0.14 s (Python 3.13.5, NumPy 2.3.5, pytest 9.0.2) in an isolated numerical tree. Exact pinned filtering.py blob f181726281a49ac7ee7a77dde5f26ce7d6ac17a2; original numerical Fourier/decomposition, velocity validation and kinetic-density helper bodies reproduced in reduced modules. No full package installation. Independent FFT and dense wave-vector oracle checks include odd/even/rectangular lattices, Hermitian compatibility, full modal component power, shared cross-products, deterministic seed and input immutability, pure-mode absence rejection, Helmholtz endpoints and 1/3 target, unchanged excluded modes, analytic top-hat multiplier, internal energy at constant/variable density and invalid input rejection. 32 additional qualified snapshot/population cases were added and syntax checked but not executed locally; they exercise all four controls on two EOS backends and three endpoint policies, raw duplicate audit, missing/invalid prerequisites and lazy per-source reproducibility. Direct GitHub checkout still fails DNS. Full supported Python 3.11/3.12 regression expected 966 (887+79).

Manufactured solenoidal example on 9^3, unit spacing, w = sin(x+y)+0.8 cos(2x+2y)+0.6 sin(x+y+z), u=(w,-w,0), x,y,z the lattice angular coordinates. Seed 42:

| Variant | Safe Reynolds energy (m^2/s^2) | Safe longitudinal fraction |
| --- | ---: | ---: |
| Source | 0.9999999999999991 | 8.296068432981354e-32 |
| Shared phase | 0.9999999999999976 | 1.2271861569034229e-31 |
| Independent phase | 0.9999999999999977 | 0.29852941492077095 |

The independent phase example changes velocity coupling without changing modal component power. This fraction is a manufactured result, not a universal compressibility relationship or a result from M49.

50 additional seeded random fields (seed 42, dimensions 4–9, spacings .08–.4 m, independent standard normal velocities plus bulk [1,2,-3] m/s, densities uniform .5–3 kg/m^3 and specific internal energies uniform 5e4–2e5 J/kg) evaluated all four controls with independent modal oracle. Phase seeds 0–49; target fraction uniform [0,1); top-hat width twice minimum spacing. Maximum discrepancies:

| Check | Maximum |
| --- | ---: |
| Component modal power | 4.85722573273506e-17 |
| Shared modal cross-products | 4.861037294643755e-17 |
| Prescribed safe Helmholtz fraction (absolute) | 3.3306690738754696e-16 |
| Safe energy (relative) | 6.416474721159478e-16 |
| Excluded Fourier coefficients | 5.7749049106276634e-15 |
| Reconstructed internal-energy density | 1.0449577465733308e-16 |
| Velocity mean | 1.2354404730687229e-15 |

Modal power/cross-product errors normalized by max(1 m^2/s^2,max modal component power); excluded-coefficient error by max(1 m/s,max coefficient amplitude); internal-energy error by max(1 J/m^3,max absolute source internal-energy density); mean error by max(1 m/s,max absolute velocity). Energy relative error uses original safe energy. These are manufactured float64 consistency checks, not acceptance thresholds or physical accuracy.

## Next stages

B5.1b adds additional negative controls and an explicit discrimination campaign. B5.2 calibrates independent reference variability at matched sample counts with justified block/trajectory separation; B5.3 addresses coverage and conditional calibration. The current controls must not be used to claim reference independence or model acceptance. Real M49 B4.5 artifact evaluation and native/production qualification gates remain open.
