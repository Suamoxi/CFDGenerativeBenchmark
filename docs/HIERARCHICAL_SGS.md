# B4.5c.2a — Three-level geometric SGS and Euler-flux diagnostics

## Scope and provenance

The user reports the B4.5c.1 cluster regression passed (749 expected; exact count not supplied). This is the numerical array-level checkpoint of B4.5c.2; qualified snapshots and hierarchy population statistics follow in B4.5c.2b. The reference is the pinned dnstoles commit 834ac70469671bb78e962f0ac66f0cbc819b68d7, analysis/hierarchical_sgs.py blob be7600e21e236f13be6cab36a8a83de37bbaeb39 and docs/HIERARCHICAL_SGS_AUDIT.md blob eaf6692b538bbf466f8ad184d58768b4e1545860. Their nested density-weighted stress, kinetic-energy and full physical Euler telescoping definitions were inspected. The present extension independently uses the B4.5a/b and B4.2 implementations, additionally distinguishing direct and composed nonnested maps. No upstream change or runtime parity claim. No spectral-derivative work or residual prolongation introduced here.

## Geometry and mathematical definitions

Let A=Q_fm and B=Q_mc be two qualified positive restrictions of the same family. Their ordered intermediate lattices must match in shape, accumulated spacing and origin modulo a whole periodic box translation. The hierarchy uses a dimensionless alignment tolerance of 1e-8 intermediate spacings and common periodic lengths to relative 1e-12. Reject a cyclic shift by an intermediate node, incompatible geometry and mixed operator families. Independently construct D=Q_fc with composed integer factors for nested block restriction, or direct dual-volume overlap to the final target for nonnested restriction. The composed map S=B A is positive and normalized. It is not inferred to equal D. Define U_m=A(U), U_s=S(U), U_d=D(U).

For any such positive map T, tau_T(U)=T(rho u tensor u)-T(rho u) tensor T(rho u)/T(rho). The density-weighted SGS kinetic-energy density is K_T=trace(tau_T)/2. On the final coarse lattice define:

    tau_fine_band = B(tau_A(U))
    tau_middle_band = tau_B(U_m)
    tau_composed = tau_S(U)
    tau_direct = tau_D(U)
    tau_composed = tau_fine_band + tau_middle_band

The same law of total density-weighted covariance holds for any two positive normalized maps. Compute tau_composed independently using the B4.2 shifted covariance with the callable S; it is not constructed by summing the bands. Compute tau_direct separately. Report composed_closure_error=(composed-fine_band)-middle_band and direct_minus_composed=direct-composed. Only truly nested aligned block geometry guarantees D=S; a nonnested direct overlap may coincide in a particular aligned case but is not assumed to. Raw PSD and negativity diagnostics apply only to the actual positive-map covariances and their bands, not the signed operator defects. Kinetic-energy fractions use integrated composed SGS energy as denominator, only when it is positive; do not clip raw band values. These are geometric resolution bands, not disjoint Fourier bands or dissipated energy.

For a common explicit physical Euler flux F, define the correction C_T(U)=T(F(U))-F(T(U)). The composed partition and independent direct correction are

    C_fine_band = B(A(F(U))-F(U_m))
    C_middle_band = B(F(U_m))-F(U_s)
    C_composed = S(F(U))-F(U_s)
    C_direct = D(F(U))-F(U_d)
    C_composed = C_fine_band + C_middle_band.

Signed flux corrections may cancel; their RMS values are not additive. The same partition applies to the pressure commutator T(p(U))-p(T(U)), with independently reconstructed pressures. For nonnested geometry, retain the exact nonlinear defect identity

    C_direct - C_composed = (D-S)(F(U)) - (F(U_d)-F(U_s)).

The first term is a signed linear operator defect applied to the fine physical flux; the second is a nonlinear resolved-state flux difference. Both are evaluated separately, and the local identity residual is retained. The conservative-state defect U_d-U_s and (D-S)(F(U)) have zero global integral per channel in exact arithmetic, but the nonlinear resolved flux and SGS differences need not. No positivity is attributed to D-S.

## Interfaces

    from cfdbenchmark.metrics import hierarchical_favre_moments, hierarchical_euler_flux

    kinematics = hierarchical_favre_moments(rho, momentum, Q_fm, Q_mc)
    complete = hierarchical_euler_flux(U, Q_fm, Q_mc, pressure=eos_pressure)

Here the arrays use Cartesian C order, with scalar density and three-component momentum in SI. U has the five conservative channels. The explicit callable eos_pressure accepts a conservative state array and returns its pressure field; it is called on fine, middle, composed coarse and direct coarse states, must not mutate inputs, and has no default law. The strict array flux API requires finite positive pressures on all four states; the independent kinematics API does not require energy or EOS. A subsequent qualified snapshot wrapper will connect the declared B2 EOS, retaining individual availability. This API does not itself verify EOS provenance.

Both return a report (protocol hierarchical_sgs_si_v1) and local fields. Every partition has fine_band, middle_band, composed, direct, composed_closure_error and direct_minus_composed, on the same final coarse lattice. Density and momentum defects are also retained, and the flux path adds all five conservative-state channels and the three flux-defect arrays. The report retains the three operator definitions, canonical order, physical volume, signed dimensional means, RMS, maxima, six stress-component summaries, raw covariance negativity diagnostics, integrated SGS energy and band fractions. Full Euler flux axes are direction then conservative channel; use the existing B4.5 mass, momentum, total-energy groups separately. No mixed-unit norm, fitted acceptance threshold, derivative commutation, Pi/Lambda telescoping, conditional SR pairing or native LES inference. The implementation uses streamed fine flux directions through existing kernels; it retains middle/coarse arrays and recomputes fine-to-middle/direct fluxes separately. Production resource use remains unmeasured.

## Verification

The 26 new analytical/numerical hierarchy cases and 73 previous B4.5b/c.1 cases passed in a reduced numerical tree (99 passed in 1.36 s, Python 3.13.5, NumPy 2.3.5, pytest 9.0.2). The reduced tree retains the previous hash-checked restriction, contracts, complete Euler module and population sources/tests and reproduced dependency bodies from B4.5c.1. The tested hierarchy/test blobs match the staged files; local metrics exports are reduced, not a full package installation. The direct full checkout attempt failed DNS. Tests cover independent dense overlap and raw-stress/flux references, both manufactured constant/nonlinear caloric laws, identity, nested aligned overlap parity, nonnested composition, Galilean invariance of the stress, invalid inputs, wrong hierarchy/order and whole-box translations, strict JSON and dimensional reductions. The analytic two-band case with rho=2 kg/m^3 and one varying velocity component gives K_fine_band=4 and K_middle_band=1 J/m^3, hence 80/20 percent and total 160 J over the manufactured 32 m^3 volume.

A separate deterministic random check (seed 42, 50 nested and 50 direct-overlap cases; nested factors independently 1–3, fine dimensions twice their products; direct fine dimensions 3–13, target dimensions 2 through source dimensions, each target shifted uniformly by -1 to 1 box lengths; spacings 0.08–0.4 m, origins -1 to 1 m; manufactured state seeds 100–149, alternating constant/nonlinear laws as in NESTED_EULER_FLUX.md) used indexed block averages or independent dense interval overlaps and tensor contractions as reference. Maximum errors:

| Check | Nested | Direct/composed nonnested |
| --- | ---: | ---: |
| Stress vs independent oracle | 1.2725544579389498e-14 | 4.866868241816662e-15 |
| Composed stress band closure | 1.975907930809836e-15 | 2.092198093990831e-15 |
| Composed SGS kinetic-energy band closure | 8.972974022956808e-16 | 8.211107660703505e-16 |
| Mass flux vs oracle | 0 | 2.1856656322582069e-16 |
| Momentum flux vs oracle | 4.8232102376783475e-20 | 8.982215741745247e-16 |
| Energy flux vs oracle | 0 | 1.210250198545325e-15 |
| Mass flux band closure | 0 | 0 |
| Momentum flux band closure | 4.048175164155232e-16 | 3.8039728724780415e-16 |
| Energy flux band closure | 4.569927977164919e-16 | 3.325997402568567e-16 |
| Momentum nonlinear flux defect identity | 1.7961274757055358e-21 | 3.0259624145239836e-21 |
| Energy nonlinear flux defect identity | 0 | 1.5781172670354096e-17 |
| Conservative-state defect mean | 1.2953422739289464e-16 | 1.2960609053100973e-16 |
| Pressure band closure, absolute Pa | 3.152911265402736e-11 | 5.161382432561368e-11 |

Stress and kinetic normalizations use max(1 in the corresponding SI unit,max absolute composed oracle,max absolute direct oracle); flux uses max(1 in that group SI unit, max absolute independently restricted fine fluxes, max absolute resolved fluxes), separately by unit group. State defect mean is normalized by max(1 in corresponding SI unit,max absolute fine field) per conservative channel. These are manufactured float64 consistency checks, not native accuracy. The observed nested direct-composed momentum/energy flux defects were at most 1.8137712727364434e-15 / 1.9345284296224348e-15 with the same flux denominators. Nonnested direct-composed differences are not numerical errors.

Run the full supported Python 3.11/3.12 regression, 775 expected with all optional dependencies (749+26). B4.5c.2b will qualify snapshot/EOS availability, reference-calibrated hierarchical populations and scale-band reports. B4.5c.3 will address explicitly matched coarse conditions, nested residual consistency and campaign integration. No independent native LES or DNS evaluation, solver validation, upstream execution parity or production resource measurement occurred.


## B4.5c.2b — Qualified snapshots and operator-matched hierarchical populations

The user reports the B4.5c.2a cluster suite passed (775 expected; exact count not supplied). This checkpoint reuses the established numerical hierarchy and B1.3 population statistics. It does not change the array-level hierarchy, B2 EOS, restriction operators or integrated HIT runner.

### Snapshot API and geometry

    from cfdbenchmark.metrics import snapshot_hierarchical_sgs

    result = snapshot_hierarchical_sgs(
        snapshot, fine_grid, policy="periodic_quotient",
        factors=((2,2,2), (2,2,2)),
    )

Alternatively pass middle_grid and target_grid instead of factors to select direct-overlap geometry. All supplied grids must be qualified PeriodicCartesianGrid instances. Nested geometry is derived sequentially from the two integer factor triplets; direct geometry uses the same canonical intermediate support and separately prescribed final target. No mixed family, extra filter or native connectivity inference. Source coordinates, volume weights, lengths and declared endpoint policy are qualified using the existing mesh validation. Under keep, raw duplicate endpoints are audited without repair. All local bands and operator defects use the final canonical Cartesian C-order support. The returned composed and direct coarse snapshots carry separate hierarchy-level provenance and explicit target volume weights. They are restricted states, not independently solved LES states.

The conservative channels are restricted independently: missing/nonfinite energy cannot remove finite density and momentum or their available operator defects. Preserve invalid source values for the fine EOS audit. Kinematics reuses the existing independent composed and direct covariance kernel, without depending on energy or EOS. Independently reconstruct the B2 EOS on U_f, U_m, U_s and U_d. An EOS audit may complete with status ok while reporting thermodynamic_admissible=false; positive finite pressure is qualified separately. Auxiliary pressure/velocity fields are not used; no table extrapolation, clipping, repair or finite-node masking.

For either pressure or physical Euler flux, write X for the fine and state-consistent resolved quantity and retain:
- fine band B(A(X_f)-X_m), requiring fine and middle X;
- middle band B(X_m)-X_s, requiring middle and composed X;
- composed total S(X_f)-X_s, requiring fine and composed X;
- direct total D(X_f)-X_d, requiring fine and direct X.

The composed closure needs both bands and the composed total; the direct-minus-composed defect needs both totals. Independently retain the restricted fine flux operator defect (D-S)F(U_f) and the resolved flux difference F(U_d)-F(U_s); the nonlinear identity residual requires both. Available fields are returned even when other terms fail. For example, invalid fine pressure does not prevent a valid middle-band correction, and invalid middle pressure does not prevent otherwise valid direct/composed totals. Invalid thermodynamic states are not assigned zero corrections. Availability entries carry reasons; compact JSON report and local arrays remain separate. Snapshot protocol hierarchy_snapshot_si_v1.

### Population evaluation

    from cfdbenchmark.b45_hierarchy import evaluate_hierarchical_population

    report = evaluate_hierarchical_population(
        reference, generated, fine_grid,
        reference_policy="periodic_quotient",
        generated_policy="periodic_quotient",
        factors=((2,2,2), (2,2,2)),
        histogram_bins=200, histogram_sigma=10.,
        spatial_w1_points=256,
    )

The alternative middle_grid/target_grid path is identical to the snapshot API. A single qualified hierarchy is reused for reference and generated populations. Require explicit roles, common split, compatible source support and identical case physical/EOS metadata; sample IDs do not imply pairing. If marginal histograms are enabled, reference-only calibration adds one reference loading pass; main evaluation loads each realization once. Each snapshot is reduced before loading the next. No all-field ensemble retention, but descriptors still scale with realization and component counts.

Compare 150 local scalar fields: five parts (fine band, middle band, composed, direct and direct-minus-composed) times 23 components (SGS kinetic energy, pressure commutator, six stress and fifteen Euler correction components), five conservative-state defect channels, and thirty components of the two independent flux operator-defect terms. Retain the 85 scalar descriptors, including integrated SGS energy, composed band fractions, raw covariance negativity, four EOS admissibility/fraction audits, dimensional grouped flux RMS/maxima and numerical closure diagnostics. Closure is an audit rather than an extra local physical distribution target; no positivity interpretation of signed differences. Reuse equal-realization weighting, physical dual-volume quadrature, reference-only histogram calibration and tails, exact descriptor W1 and optional approximate spatial W1. Explicitly label comparisons as complete, available_subset or unavailable. No mixed-unit norm or aggregate acceptance score. Discard per-realization histogram arrays and quantile representatives after comparison, retaining aggregate histograms and per-realization descriptors. Protocol hierarchy_population_si_v1.

The default 256 spatial representatives is a new memory-conscious choice, not a physical tolerance or measured accuracy guarantee. For 360 total realizations, 150 components and 256 representatives the float64 representative arrays alone could occupy 360*150*256*8 = 110592000 bytes (about 105.5 MiB), before histograms and temporaries. 2048 representatives would multiply that estimate by eight; set the count explicitly or use zero to disable. Production resource and approximation-convergence tests remain open. No campaign CLI/report replay changes in this checkpoint.

### Verification

The 30 new cases in tests/test_hierarchy_snapshot_population.py passed in 1.55 s in a reduced numerical harness (Python 3.13.5, NumPy 2.3.5, pytest 9.0.2). Exact nested restriction, direct overlap and hierarchical array modules match the pinned B4.5c.2a blobs. The surrounding contracts, Cartesian qualification, EOS and fixture implementations are reduced reproductions, and the scalar statistics, Favre and Euler helpers reproduce the needed numerical functions, not the complete installed package. Therefore this is an isolated numerical/integration-path smoke test, not full B2, topology or package validation. Direct GitHub checkout and archive access failed; complete integration/regression must be run on the cluster. New source and test blob hashes match the executed files.

The tests cover 12 combinations of restriction family, calorically perfect/tabulated EOS and endpoint policy against the strict hierarchy array path; invalid fine pressure with available middle-band correction; missing EOS, missing/nonfinite energy and negative density; bounded-table out-of-range coarse energy; partial partition dependencies; duplicate endpoint audit; unpaired identical populations with common calibration; one-pass loading with calibration disabled; reference-only calibration under a large generated outlier; and six structural mismatch cases. The manufactured outlier check yields fine-band reference histogram edges 0.375 to 1.875 J/m^3 and generated upper-tail probability 1, total variation 1. These are manufactured tests, not M49 results.

Full regression expected 805 (775 preceding + 30 new cases) with supported Python 3.11/3.12 and optional dependencies. B4.5c.3 next: explicitly matched coarse conditions and conditional SR consistency, with signed projection controls separately and final campaign integration. Native solver qualification, real-artifact evaluation, upstream runtime parity and production performance remain open.
