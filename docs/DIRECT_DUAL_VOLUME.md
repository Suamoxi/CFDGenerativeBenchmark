# B4.5b — Direct target-matched periodic dual-volume restriction

## Scope and geometry

B4.5a remains the exact nested reference. The user reports its cluster suite passed; the exact count was not supplied (676 expected). B4.5b uses the same piecewise-constant nodal-dual-cell convention, now for separately prescribed uniform Cartesian periodic lattices. It follows the audited dnstoles commit 834ac70469671bb78e962f0ac66f0cbc819b68d7, src/dnstoles/operators/periodic.py blob e5a015fa2cfd5c7f8775a2bce93e44c3525f12a9 (PeriodicDualVolumeProjection and _box_stencil). The implementation is independent NumPy, without an upstream dependency.

For fine cells V_i and target cells W_I, Q_Ii = |W_I intersect V_i| / |W_I|, with intersections on the periodic torus. Q is separable in the three Cartesian directions. Each target dimension is >=2 and <= its source dimension. Noninteger ratios, rectangular domains, shifted origins, whole-period translations and same-size shifted lattices are allowed; refinement and incompatible periodic lengths are rejected. The supplied target spacing must yield the same box lengths within relative 1e-12; the working target spacing is L/m, and both declared and working spacing are recorded. Snapshot coordinates represent the qualified ideal lattice, not arbitrary coordinate deviations or exporter order.

The implementation constructs sparse 1D overlap rows in fine-cell units with periodic indices and no deliberate small-weight truncation. It normalizes rows by their computed total width and rejects raw-width, row-sum or weighted column-sum errors greater than 1e-12. Thus positivity, Q1=1 and weighted integral conservation are independently qualified, to numerical tolerance. No dense 3D operator or fine flux tensor is stored. Axiswise slice accumulation avoids a dense axis matrix; production performance remains unmeasured.

## Physics and interfaces

    from cfdbenchmark.operators import PeriodicDualVolumeRestriction
    from cfdbenchmark.metrics import snapshot_projected_euler_flux

    q = PeriodicDualVolumeRestriction.from_grids(fine_grid, target_grid)
    U_c = q(U_f)
    result = snapshot_projected_euler_flux(
        snapshot, fine_grid, policy="periodic_quotient", target_grid=target_grid
    )

The new snapshot API requires qualified fine and target PeriodicCartesianGrid instances; result contains report, fields and coarse_snapshot. The protocol is direct_dual_volume_euler_flux_si_v1. Output is canonical Cartesian C order, with uniform physical dual weights and no invented connectivity. The legacy nested wrapper and its protocol remain unchanged; both wrappers use the same internal physics path. Array-level restricted_favre_moments, restricted_euler_flux_correction and flux_correction_statistics accept either qualified restriction class. Fine and target EOS reconstruction remain independent. Missing or invalid pressure/energy does not invalidate available kinematics. Endpoint audits and flux-unit groups are retained.

For any positive normalized Q, tau = Q(rho u tensor u) - Q(rho u) tensor Q(rho u)/Q(rho) is positive semidefinite in exact arithmetic, and the kinetic partition and full physical Euler commutator Q(F(U))-F(Q(U)) retain the B4.5a definitions. The momentum split and constant-gamma-only pressure identity remain checks, not assumptions about tabulated EOS. When the target genuinely coincides with nested parent centers, direct overlap recovers block restriction to numerical tolerance.

No general right inverse, prolongation, nullspace residual, nesting, derivative commutation or native LES filter is inferred. Direct and sequential restriction need not coincide: a one-dimensional fine impulse at index 1 on an 8-node same-origin periodic grid gives [0.25,0] under direct 8-to-2 restriction and [0.1875,0.0625] under 8-to-4-to-2 restriction. These are conservative but different operators. No general direct stress/flux telescoping follows; an explicitly composed operator is a distinct case. Additional same-grid filtering G is separate from direct Q; QG is not silently selected.

## Verification

36 focused array tests passed in an isolated numerical tree (30 geometry and 6 physical flux cases, 0.20 s, Python 3.13.5). The exact restriction.py baseline blob a17b448cb227c629fb952513fefe1aa7e16fbbe1 was hash-checked. The existing Favre _array and _positive_favre_moments and nested test fixtures were reproduced from pinned source; the tested Euler array prefix blob 214ba88c4d12a73b360134c6158130379ff82ae8 matches the staged prefix. This is not a full package execution.

Independent dense physical interval intersection plus tensor-product contraction provides the oracle. On 100 deterministic random cases (seed 42, dimensions 3–13, target dimensions 2 through corresponding fine dimension, spacings .08–.4 m, origins -1 to 1 m, target shifts -2 to 2 box lengths, random normal 3-component fields, alternating constant/nonlinear manufactured EOS), maxima were:

| Check | Maximum |
| --- | ---: |
| Overlap absolute discrepancy (dimensionless manufactured field) | 8.770761894538737e-15 |
| Constant absolute discrepancy | 4.440892098500626e-16 |
| Component mean absolute discrepancy | 2.0122792321330962e-16 |
| Weighted axis column relative error | 3.9968028886505635e-15 |
| Kinetic partition relative error | 6.727709813468302e-16 |
| Mass flux relative discrepancy | 2.6934291887056863e-16 |
| Momentum flux relative discrepancy | 8.028650564556811e-16 |
| Energy flux relative discrepancy | 9.139961427052243e-16 |
| Momentum split absolute residual (Pa) | 7.881717500879404e-11 |

Kinetic closure is normalized by max(1 J/m^3,max|Q(K)|). Flux discrepancies use max(1 in the corresponding SI unit, max absolute independently restricted fine flux, max absolute coarse physical flux), separately for each channel group. These are float64 manufactured consistency checks, not native accuracy.

16 additional snapshot cases cover both EOS and all endpoint policies, storage permutation, geometry, nested parity, missing EOS/energy, invalid fine pressure, outside-table coarse EOS, duplicate audit and identity. They were syntax checked but not executed locally because direct checkout was blocked by DNS. Run the full supported Python 3.11/3.12 regression (728 expected with optional dependencies). The separate examples/verify_dnstoles_restriction.py checks the imported upstream blob before 100 randomized runtime comparisons. It is not executed locally. The earlier B4.1 filter parity remains independent.

B4.5c is next after the complete regression: operator-specific reference populations, matched coarse states, hierarchical diagnostics and SR consistency. No native LES equivalence, real-artifact evaluation, production measurement or upstream change in B4.5b.
