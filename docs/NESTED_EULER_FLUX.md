# B4.5a — Exact nested volume restriction and conservative Euler-flux correction

## 1. Scope and provenance

The user reports the complete B4.4 cluster suite passed (628 tests expected). This milestone starts B4.5 with the exact nested uniform periodic nodal-dual-volume representation, not a generic projection or an implicit LES filter. The independent NumPy implementation follows the audited dnstoles commit 834ac70469671bb78e962f0ac66f0cbc819b68d7:

- src/dnstoles/operators/periodic_agglomeration.py (blob 9bd782fa7ad62534bb39af9c228144e7e8762d33): exact parent-volume averages and parent-constant prolongation;
- src/dnstoles/physics/fluxes.py (blob 702826e604df8d7408de4c633adfdca5694c0cc6): direction-first physical Euler flux, here with explicit pressure instead of a default calorically perfect gas;
- src/dnstoles/analysis/hierarchical_sgs.py (blob be7600e21e236f13be6cab36a8a83de37bbaeb39) and docs/HIERARCHICAL_SGS_AUDIT.md (blob eaf6692b538bbf466f8ad184d58768b4e1545860): nested stress, SGS kinetic-energy and full Euler-flux telescoping and conservative SR residuals.

The source and documentation were inspected at the pinned revision. No upstream change or direct execution/parity claim. This is a separate numerical representation from B4.1 same-grid filters, dnstoles same-origin dual-volume overlap or signed Galerkin/spectral projectors. B4.5b will address direct nonnested target-matched restriction; B4.5c will integrate hierarchical and matched SGS/SR population diagnostics.

## 2. Restriction, geometry and conservative residual

Treat each unique periodic nodal sample as a representative value on a piecewise-constant nodal dual cell with physical volume v_f=h_x*h_y*h_z. This is a reconstruction convention, not a claim that the source value is an exact continuous-cell integral. Let integer factors r_j divide the fine unique dimensions n_j, with n_j/r_j>=2. Each parent volume is a disjoint union of r_x*r_y*r_z complete child volumes. The coarse volume is v_c=prod(r_j)*v_f. Since the fine volumes are uniform, the physically weighted restriction reduces to an arithmetic block average:

    Q U = sum_children(v_f U)/v_c.

The fine origin is the center of child dual cell zero. The first parent begins at its left boundary, so its derived center and spacing are

    x_c0,j = x_f0,j + (r_j-1)*h_j/2,
    H_j = r_j*h_j.

The periodic box lengths are unchanged. A same-origin independently generated coarse nodal grid will generally not match these aggregate centers. The restriction class requires explicit origin, spacing and integer factors. from_grid accepts only a qualified PeriodicCartesianGrid. require_target validates the ordered aggregate shape, spacing and origin modulo whole-box translations; the default dimensionless origin/end-spacing tolerance is 1e-6 in units of coarse spacing. A cyclic shift by a coarse node is rejected rather than silently realigning indices. Output remains Cartesian C order, not an input target exporter's storage order.

Parent-constant prolongation P replicates a parent value on every child, with no interpolation or new fluctuation information. In exact arithmetic

    Q 1 = 1,
    sum_c(v_c*Q U) = sum_f(v_f*U),
    Q P = I_c,
    G = P Q, G^2=G,
    R_f = U_f-P Q U_f, Q R_f=0.

For truly nested levels f,m,c with aligned parents and composed factors, Q_fc=Q_mc Q_fm and P_fc=P_fm P_mc. Hence

    R_fc = R_fm + P_fm R_mc.

These identities give a mathematically well-defined signed conservative residual for training a conditional generator. They do not prove that P is an accurate smooth interpolation, that an independently solved LES state equals Q(U_DNS), or that a generated residual has zero restriction unless that constraint is enforced or tested. General unstructured dual volumes need not form nested partitions.

The class operates on finite real Cartesian arrays with the declared first three dimensions and arbitrary trailing component axes. Invalid/nonrepresentable inputs/results are rejected rather than clipped. A factor-one identity returns an independent copy. The reshape/mean restriction is O(N_f) per scalar channel and stores no dense operator matrix; prolongation allocates a fine-grid field. Floating-point identities are verified to appropriate roundoff rather than claimed bit-exact for arbitrary inputs.

~~~python
from cfdbenchmark.operators import PeriodicBlockRestriction

q = PeriodicBlockRestriction.from_grid(grid, factors=(2,2,2))
U_c = q(U_f)             # Cartesian unique SI conservative state
U_base = q.prolong(U_c)
R_f = q.residual(U_f)
# q(R_f) is zero in exact arithmetic.
~~~

## 3. Favre moments and full Euler flux

Reuse the B4.2 positive covariance algebra with Q and separate fine/coarse shapes:

    rho_c = Q(rho)
    m_c = Q(rho*u)
    u_tilde = m_c/rho_c
    tau = Q(rho*u tensor u)-m_c tensor m_c/rho_c
    K_sgs = tr(tau)/2.

As in B4.2, compute centered second moments using a constant velocity shift to reduce bulk cancellation. Preserve raw stress, negative eigenvalue/energy diagnostics and independent original/shifted-frame kinetic-energy partition residuals. No change to public B4.2 same-grid definitions.

For U=(rho,rhou,rhov,rhow,rhoE), the physical inviscid flux in direction j is

    F_j^rho = rho*u_j
    F_j^(m_i) = rho*u_i*u_j+p*delta_ij
    F_j^E = (rhoE+p)*u_j.

Use independent, state-consistent EOS pressure for U_f and U_c=Q(U_f). The correction

    C_j = Q(F_j(U_f))-F_j(U_c)

is computed directly, not reconstructed from stress. The mass correction vanishes in exact arithmetic because the mass flux is a conservative momentum channel and Q is linear. The momentum correction obeys

    C_j^(m_i) = tau_ij + (Q(p_f)-p_c)*delta_ij.

Retain the independent momentum split residual in Pa and direct mass correction. The energy flux is the complete advective plus pressure-work flux correction; it is not recoverable solely from the momentum stress. Do not equate p_c with Q(p_f). For the calorically perfect gas with a constant energy datum, Q(p_f)-p_c=-(gamma-1)*K_sgs; the snapshot reports its numerical residual as a check only in that backend. No such identity is assumed for the tabulated EOS.

For exactly nested Q, the telescoping identities hold independently of EOS nonlinearity:

    tau_fc = Q_mc(tau_fm)+tau_mc
    K_sgs_fc = Q_mc(K_sgs_fm)+K_sgs_mc
    C_fc = Q_mc(C_fm)+C_mc.

The last identity follows by adding and subtracting Q_mc(F(U_m)), and is valid for a common EOS and matched intermediate state, not for independently solved middle or coarse fields. Signed flux corrections can cancel between bands. Do not assume Pi, Lambda or other gradient contractions telescope.

Euler flux arrays have trailing shape (3,5), direction then conserved channel. The mass, momentum and total-energy units are respectively kg/(m^2*s), Pa and W/m^2. The grouped RMS averages squared magnitudes over the spatial support and the components of that same unit group; component-wise mean and RMS are also retained. Never form a norm mixing these units. The reported fluxes are physical inviscid fluxes, not a spatial divergence, face-normal numerical flux, AVBP semi-discrete operator, viscous/SGS flux, temporal residual or a posteriori LES stability result. Grid restriction does not establish derivative commutation across meshes.

~~~python
from cfdbenchmark.metrics import restricted_euler_flux_correction, flux_correction_statistics

# Pressure arrays must use the same physical EOS on their respective states.
r = restricted_euler_flux_correction(
    U_f, q, pressure_fine=p_f, pressure_coarse=p_c,
)
C = r["flux_correction"]
report = flux_correction_statistics(C, q)
~~~

The array-level API rejects missing/nonpositive/nonfinite density or pressure and invalid/nonrepresentable fields; it cannot establish that the independently supplied pressure is actually from the specified EOS. The implementation streams one fine flux direction (5 channels) at a time, rather than retaining a complete fine (3,5) flux tensor. Full coarse flux arrays, stress and moment temporaries remain; production resource qualification is separate.

## 4. Qualified snapshot path

~~~python
from cfdbenchmark.metrics import snapshot_restricted_euler_flux

r = snapshot_restricted_euler_flux(
    snapshot, grid, policy="periodic_quotient", factors=(2,2,2),
)
coarse = r["coarse_snapshot"]
report = r["report"]
local = r["fields"]
~~~

The wrapper qualifies the original mesh/policy, audits native duplicate endpoints under keep, selects the unique physical support and uses only canonical conservative variables. Optional target_grid must be an independently qualified PeriodicCartesianGrid matching the derived aggregate centers and ordered geometry; an actual mismatching AVBP LES target is rejected. The returned coarse Snapshot has canonical C-order coordinates, explicit uniform parent nodal weights and periodic lengths; no native FE connectivity is invented. It is not automatically a qualified native mesh for the existing periodic runner.

The fine and coarse states are independently reconstructed with the existing B2 EOS. The report retains kinematic availability, total-energy restriction, per-channel integrated mass/momentum/energy and closure, separate fine/coarse EOS admissibility, filtered pressure, pressure commutator, fine/coarse flux and correction availability. Missing EOS or energy does not remove valid kinematics. A finite fine pressure can coexist with an inadmissible coarse EOS (for example a bounded tabulated caloric law with converted subfilter kinetic energy). In that case the restricted fine flux and Q(p_f) can remain available while the full correction is unavailable. Conversely, valid coarse pressure does not repair invalid fine pressure. Nonfinite fine energy remains in the fine EOS audit even if it cannot be restricted. No auxiliary p/u, invalid-point masking, clipping or table extrapolation.

Protocol nested_euler_flux_si_v1. Only report is intended for strict JSON; local arrays and the canonical coarse Snapshot are returned separately. No B1–B4.4 runner/configuration or generator changes. B4.5a is a standalone numerical and snapshot path, not a new ensemble campaign.

## 5. Verification

The 34 new numerical tests in tests/test_nested_euler_flux.py and all 24 original B4.2 array tests in tests/test_filtered_favre.py passed in an isolated numerical tree (58 passed in 0.23 s; Python 3.13.5, NumPy 2.3.5, pytest 9.0.2). The new tests cover rectangular anisotropic nested factors, identity/constant states, positive means and physical volume conservation, right inverse and residual nullspace, shifted centers and target rejection, direct independent block/flux reference, independent local centered covariance, Galilean invariance of the covariance, dimensional flux statistics, constant and nonlinear manufactured caloric laws, three-level stress/energy/flux/pressure commutator telescoping, invalid geometry and fields. The nonlinear manufactured law is e=5000+500*T+0.25*T^2 J/kg, p=rho*200*T, inverted independently for each state. It is not an AVBP calibration.

A deterministic independent regression on 100 manufactured three-level cases (seed 42, each of two factor triplets sampled from integers 1–3, fine dimensions twice the composed factors, random physical steps 0.08–0.4 m and origin -1–1 m, rho 0.5–3 kg/m^3, random velocity with fixed offset [1,2,-3] m/s, T 100–500 K, alternating the constant/nonlinear caloric laws) produced the following maximum discrepancies:

| Check | Maximum |
| --- | ---: |
| Restriction composition | 6.66939808354908e-16 |
| Right inverse | 5.921644433457636e-15 |
| Restricted residual (nullspace) | 5.040467899750035e-16 |
| Favre stress telescoping | 9.040874626760654e-15 |
| Kinetic-energy partition | 1.4450982032856858e-15 |
| Mass flux telescoping | 0.0 |
| Momentum flux telescoping | 2.0142329928681624e-15 |
| Energy flux telescoping | 2.29231261747313e-15 |
| Momentum split absolute residual | 1.637128210774108e-10 Pa |

For the first three use maximum absolute fine magnitude per conservative channel, not a norm mixing units. For stress use max(1 Pa,max|tau_fc|); kinetic closure uses max(1 J/m^3,max|Q(K)|). For flux telescoping use the maximum absolute direct restricted-fine and coarse physical flux magnitude per unit group (floor 1 in the corresponding SI unit), avoiding a singular denominator when SGS flux vanishes. The momentum split error is absolute. These are float64 manufactured consistency checks, not native solver accuracy.

The 14 additional snapshot tests in tests/test_nested_euler_flux_snapshot.py cover both EOS backends and all endpoint policies, storage permutation and ignored auxiliary fields, analytic two-state flux, explicit quadrature, matched and mismatched target lattice, outside-table coarse EOS, absent EOS/energy, nonfinite energy and invalid fine pressure, native duplicate defects and invalid unique density/policy. They are added but not executed locally: direct GitHub checkout was blocked by DNS. Run the complete supported-environment regression (676 tests expected with all optional dependencies: 628 prior + 34 numerical + 14 snapshot). See TRACEABILITY.md for source hashes and environment. No M49 rerun, native DNS/LES equivalence, pinned upstream runtime parity or production resource measurement occurred. Next qualify nonnested direct restriction onto a specified periodic coarse lattice, then hierarchical/SGS/SR population comparison. General unstructured support remains B6.
