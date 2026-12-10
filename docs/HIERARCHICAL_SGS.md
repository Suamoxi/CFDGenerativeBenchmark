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
