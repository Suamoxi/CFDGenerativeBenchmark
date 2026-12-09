# B4.3 — Interscale energy transfer and filtered pressure conversion

## 1. Scope and conventions

Use the B4.2 local moments computed with one explicitly specified B4.1 positive same-grid filter G=G_Delta. The numerical support is the qualified unique uniform three-dimensional periodic Cartesian lattice, with at least three points per direction. All derivatives use the existing second-order centered periodic difference D_j of B1.5/B3.1. In particular A_ij=D_j(u_tilde_i), not its transpose. These definitions are related to the audited dnstoles analysis/hit_sgs_ensemble.py and analysis/sgs_transfer.py at commit 834ac70469671bb78e962f0ac66f0cbc819b68d7; the derivative backend here is FD2 rather than the upstream default FD4. This is a separate numerical convention, not a claim of derivative parity. The positive same-grid filter is not a grid restriction, spectral projector or identification of the native implicit LES filter.

For an input LES field, the diagnostics describe transfers among the represented scales under an additional explicit filter. They do not reconstruct the unresolved DNS-to-LES closure of the original LES. No time derivatives, native numerical residual, molecular/SGS dissipation, transport divergence or complete filtered energy balance are calculated. No upstream or B1–B3 changes.

## 2. Deformation and baropycnal work

With density-weighted symmetric SGS stress tau in Pa, filtered density rho_bar, Favre velocity u_tilde and Reynolds-filtered velocity u_bar, define

    A_ij = D_j u_tilde_i
    theta_F = tr(A)
    S_F = (A+A^T)/2
    S_F_star = S_F-theta_F I/3
    tau_star = tau-tr(tau) I/3

    Pi = -tau:A = -tau:S_F
    Pi_dev = -tau_star:S_F_star
    Pi_dil = -tr(tau)*theta_F/3 = -(2/3)*K_sgs*theta_F
    Pi_closure_error = Pi-(Pi_dev+Pi_dil).

All rates are W/m^3. Compute the direct contraction independently of the two contributions. The deviatoric contraction uses diagonal deviations from the tensor traces and paired off-diagonal gradients, without allocating two full deviatoric tensors. The symmetric stress does not contract with rigid rotation. For nonnegative K_sgs, compression gives a positive dilatational contribution, and expansion a negative contribution. Neither fixes the total sign. Retain raw computed symmetric stress and signed transfer; do not project negative eigenvalues or clip negative transfer.

The baropycnal term uses the B4.2 centered density-velocity covariance b and the directly filtered fine EOS pressure p_bar:

    b = G(rho*u)-rho_bar*G(u)
    Lambda = D_j(p_bar)*b_j/rho_bar
    T = Pi+Lambda.

Use b/rho_bar directly rather than subtracting two potentially large velocities. It equals u_tilde-u_bar in exact arithmetic. Constant density gives b=0 in exact arithmetic. Positive Pi, Lambda or their sum is forward transfer by convention; negative is backscatter. The total is available only if both components are available. Do not equate p_bar=G(p(U)) with p_res=p(G(U)). The latter does not enter any of the B4.3 rates.

## 3. Pressure conversion

Use absolute positive fine/filtered fine pressure and the same centered derivatives:

    P_R = p_bar*D_j(u_bar_j)
    P_F = p_bar*D_j(u_tilde_j)
    P_G = G(p*D_j(u_j))
    P_sub = P_G-P_R.

P_R is the resolved Reynolds-velocity pressure conversion in the kinetic-energy budget with separate baropycnal transfer. P_F is retained as a distinct diagnostic. Positive P_R, P_F and P_G means kinetic-energy production, unlike positive Pi or Lambda. P_sub is the signed correction between filtered fine conversion and resolved conversion, not a forward/backscatter energy flux.

The same-grid convolution commutes with the centered derivative on the full periodic lattice, so in exact arithmetic P_sub=G(p*theta)-G(p)*G(theta). The implementation computes the direct difference of P_G and P_R rather than replacing it with a different discretization. In the exact identity-filter case, Pi, Lambda and P_sub vanish.

For uniform full-periodic volume averaging, centered derivatives are skew-adjoint. Therefore

    <P_F-P_R> = <p_bar D_j(u_tilde_j-u_bar_j)>
               = -<D_j(p_bar)*(u_tilde_j-u_bar_j)>
               = -<Lambda>.

The report retains the signed residual <P_F-P_R+Lambda> in W/m^3. Its expected value is zero up to the rounding in moments, derivatives and reductions. This is a global discrete summation-by-parts check, not a pointwise product rule or closure of the kinetic-energy equation. It need not hold on trimmed, arbitrarily weighted or nonperiodic domains. The uniform volume mean of P_G equals the fine pressure-dilatation mean up to filtering roundoff. Centered derivatives attenuate high-wavenumber modes and are blind to the Nyquist mode in the differentiation direction. These rates are defined by the declared numerical derivative, not verified native AVBP values.

## 4. APIs and output

~~~python
from cfdbenchmark.metrics import (
    deformation_work, baropycnal_work, filtered_transfer_fields,
    signed_rate_statistics, snapshot_sgs_transfers,
)

# Reuse B4.2 Cartesian moment fields and the same PeriodicSpatialFilter.
result = filtered_transfer_fields(moments, filter_op, fine_velocity=velocity)
local = result["fields"]
availability = result["availability"]

# Or evaluate one qualified canonical snapshot.
result = snapshot_sgs_transfers(
    snapshot, grid, policy="periodic_quotient", width_m=delta, kind="top_hat",
)
report = result["report"]
local = result["fields"]
~~~

The array-level API assumes the supplied moments and fine velocity refer to the same physical source and exact filter. It checks finite real arrays, expected support shapes, symmetry of stress and positive pressure/density where required. It cannot verify the provenance of independently supplied arrays. The snapshot API obtains those arrays through the existing qualified B4.2 snapshot adapter; it preserves the B4.2 report (including source/filtered EOS and endpoint audits) under filtered_favre. The wrapper computes the moments once and uses the same filter convention and fine conservative velocity for the fine product. It never uses auxiliary p, T or u. There is no new EOS or transport law.

Protocol sgs_transfer_si_v1. Local rates and family names:

| Family | Field names |
| --- | --- |
| deformation | pi, pi_deviatoric, pi_dilatational, pi_closure_error |
| baropycnal | lambda |
| total_transfer | pi_plus_lambda |
| resolved_pressure_conversion | pressure_dilatation_resolved |
| favre_pressure_conversion | pressure_dilatation_favre |
| filtered_fine_pressure_conversion | pressure_dilatation_filtered_fine |
| subfilter_pressure_conversion | pressure_dilatation_subfilter |

All local rate fields use W/m^3. pi_closure_error is a numerical residual, not an independent transfer mechanism. Kinematic deformation can remain available without EOS or total energy. Baropycnal and resolved/Favre conversion require p_bar; filtered fine conversion requires fine pressure and velocity. Subfilter conversion requires both filtered fine and resolved conversion. If fine pressure is valid but the EOS of the filtered state lies outside the table, the pressure-based transfers can remain available. No invalid point is omitted or replaced. Missing or invalid family prerequisites produce unavailable status/reason and absent rate fields. A malformed filter or unsupported derivative geometry is structural. The output also preserves all B4.2 local arrays, including any invalid EOS values; only report is intended for strict JSON.

For each available rate q, use explicit positive volume weights in m^3. The snapshot uses the qualified uniform cell volume; no arbitrary equal-weight assumption on an unstructured mesh. Keep population moments, RMS, sign fractions and

    positive = <max(q,0)>
    negative = <min(q,0)>
    net = <q>
    mean_absolute = positive-negative
    sign_split_closure_error = net-(positive+negative).

The negative contribution is signed. Multiply these means by physical volume for integrated instantaneous power in W. The ratio net/mean_absolute is undefined at zero gross rate. For Pi/Lambda interpret positive/negative as forward/backscatter; for resolved pressure conversion interpret them as expansion/compression contributions. Do not interpret the signs of numerical residuals as transfer physics. A small net may hide large opposing local rates. If a local field is representable but a statistical reduction is not, the statistics entry separately records unavailable. Per-field status and per-family array availability are distinct.

The full Favre gradient is formed once per call and released after the deformation calculation, while its trace is reused in P_F. Reynolds/fine divergence uses the same scalar centered stencil without allocating a curl. The baropycnal calculation holds a three-component pressure gradient temporarily. Local arrays and compact reports are returned separately. The current snapshot API is standalone; B4.4 will integrate explicit filter scales, shared EOS/velocity data, common reference calibration and lazy population summaries. No production memory or runtime claim is made.

## 5. Verification

The 44 new focused tests in tests/test_sgs_transfer.py passed in an isolated source tree with the exact pinned B4.1 filtering.py and B3.1 differential.py. The required B4.2 array-moment functions, B3.2 pressure product and B1.3 statistical helpers were reproduced from pinned source. Tests cover analytic shear, dilation, rotation and raw stress, independent deviatoric contraction, signed baropycnal work, a manufactured periodic wave with exact discrete wavenumber, independent indexed derivative comparisons using actual B4.2 moments for both filters, Galilean invariance, constant-density and identity/full-domain filter limits, independent availability, explicit quadrature, undefined zero-rate ratio and invalid/nonrepresentable inputs.

An additional deterministic regression on 100 manufactured periodic fields (NumPy seed 42, grid dimensions 3–13, steps 0.08–0.4 m, widths between min(h) and min(L), alternating positive kernels, density 0.2–3 kg/m^3, velocity with fixed bulk offset [1,2,-3] m/s, pressure baseline 100000 Pa with random 200 Pa standard-deviation fluctuations) used independent indexed centered derivatives. Maximum normalized errors:

- Direct deformation work: 3.124075997829747e-16.
- Deformation split: 3.8904241237545944e-16.
- Baropycnal work: 3.1018740029839496e-16.
- Subfilter pressure covariance using independently filtered divergence: 4.538876210140139e-15.
- Global pressure-work mean identity: 3.030658364432488e-17.
- Filtered fine conversion mean conservation: 7.485044603790533e-17.

For the first three errors, divide maximum absolute discrepancy by max(1 W/m^3, maximum absolute independently computed rate). For the covariance use max(1 W/m^3, max|P_G|+max|P_R|), avoiding a small difference denominator. For the global pressure-work identity use max(1 W/m^3, <|P_F|+|P_R|+|Lambda|>); for fine conversion mean preservation use max(1 W/m^3, <|p*theta|>). These are manufactured float64 checks, not physical accuracy or native solver validation.

The 12 new snapshot cases cover both EOS models, all three periodic endpoint policies, storage permutation and ignored auxiliary fields, independent signed rates and physical quadrature, absent EOS/energy or invalid fine pressure, fine-admissible but filtered-out-of-table EOS, raw duplicate defects, invalid unique kinematics and structural policy rejection. They have been syntax checked but not executed locally because direct GitHub checkout was blocked by DNS. Run the complete supported-environment regression (606 tests expected with optional dependencies: 550 prior + 44 numerical + 12 snapshot). B4.4 population evaluation is next. The separate pinned dnstoles filter-parity output, B2 report integrity, maximum individual Favre closure, native transport and production-scale qualification remain open.

## Population integration

The user reports the complete B4.3 cluster suite passed. B4.4 now reuses the same B4.3 array and signed rate definitions in an opt-in multiscale population extension. The standalone public API remains; its report-reduction body is factored for reuse with the B2 fine EOS and B4.2 moments. See [integrated B4](INTEGRATED_B4.md). No new physical transfer formula, derivative backend or molecular transport assumption is introduced.
