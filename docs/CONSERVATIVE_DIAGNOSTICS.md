# B1.2 — Conservative-state admissibility and global integrals

## Scope and scientific definitions

The SI protocol conservative_si_v1 uses five complete co-located scalar fields rho, rhou, rhov, rhow, rhoE on node or cell support. The conservative admissibility criterion follows the historical M47 convention: all five values finite, rho > 0, and reconstructed rho_e = rhoE - |rho u|^2/(2 rho) finite and > 0. This presumes the historical energy-zero convention. For other thermodynamic models or reference energy conventions, this is a diagnostic rather than a universal physical admissibility theorem. No EOS is inferred; stored pressure/temperature and thermodynamic reconstruction will be handled in B2.

Compute the kinetic energy density where density is finite and strictly positive and all momentum components are finite. Internal energy density additionally requires finite total energy. FP64 arithmetic uses the ordinary quadratic formula with a scaled fallback for problematic intermediates; unreconstructable results are reported as undefined rather than clipped. Near-zero sign classification remains subject to floating-point and stored-field precision.

## Output

Each report contains identifiers, protocol, support, spatial dimension, measure unit, a diagnostic execution status and a conservative_admissible flag. Missing fields or mixed support make the complete-state diagnostic unavailable with a reason. Status ok does not mean physically admissible.

The fractions mapping contains nonfinite_state, nonfinite_density, nonpositive_density (finite only), density_invalid (union), nonpositive_total_energy_density (finite only), conservative_state_invalid, and three internal-energy diagnostics conditional on finite conservative state and positive density (invalid, nonfinite, and finite nonpositive). Each fraction records count, denominator_count, stored_fraction, physical_measure, denominator_measure and weighted_fraction. An empty conditional denominator yields null. Missing explicit quadrature yields null weighted fractions, never equal-node weights by default. A weighted invalid fraction is a discrete quadrature estimate, not the exact geometric volume of all invalid subelement states. Finite minima report both value and finite count.

legacy_m47_stored retains the four historical M47 count-based names and denominators; the historical conditional nonpositive-internal-energy label includes nonfinite derived values. Numerical arithmetic is not guaranteed identical at floating-point extremes. On periodic native meshes, the legacy values of the unique view are comparable with the upstream unique-grid diagnostic.

integrals_si contains mass_kg, Px_kg_m_s, Py_kg_m_s, Pz_kg_m_s, energy_J, kinetic_energy_J, and internal_energy_J, each as a value/reason pair. They are full-domain quadrature integrals. Finite raw channels are integrated even if the state is inadmissible. Nonfinite raw channels disable their own integral. Derived totals require the relevant field to be defined and finite at every point; negative finite internal energy remains in its algebraic integral. No invalid point is dropped from the integral. The bulk_velocity_m_per_s entry gives the algebraic P/M when all components and the positive total mass are finite, even if local density is invalid; consult the admissibility flag before giving this ratio a physical interpretation. A 2D area measure supports weighted fractions but not 3D totals in kg or J. No solver-in-loop conservation claims are made.

## Periodic HIT

The periodic wrapper requires a qualified B1.1 mesh order, nodal weights and box lengths, and an explicitly specified saved-artifact endpoint policy. For keep it computes both stored (native quadrature) and unique (retained periodic quadrature) reports, the duplicate endpoint audit for every conservative field, and native-minus-unique integral differences. The unique analysis view is an explicit selection even when the duplicate planes disagree; never use it to erase the stored report or present it as a repaired field. A discrepancy too large for FP64 is represented as unavailable, with the endpoint difference overflow flag. Reduced drop_max and periodic_quotient artifacts have only the unique values; stored and unique reports refer to the same data and the independent endpoint audit and difference are null, not zero.

## API

~~~python
from cfdbenchmark.metrics import conservative_report, periodic_conservative_report

# snapshot is a dimensional Snapshot, with a qualified mesh for physical integrals.
report = conservative_report(snapshot)
mass = report["integrals_si"]["mass_kg"]
invalid_volume_fraction = report["fractions"]["conservative_state_invalid"]["weighted_fraction"]

# For an existing periodic Population loaded on grid.mesh_for(policy):
for snapshot in generated:
    report = periodic_conservative_report(snapshot, grid, policy=policy)
    # Use report["stored"], report["unique"], and report["endpoint_audit"] together.
~~~

Reports are JSON serializable with allow_nan=False. They contain scalars and small descriptors, not full field arrays. Populations can be processed one snapshot at a time; production memory has not been measured. No universal scalar benchmark score, automatic per-sample pairing or aggregate distributions are introduced here. B1.3 will add population statistical descriptors, reference comparisons and Wasserstein distances without discarding missing/invalid observation counts.

## Verification

Run the full test suite with the optional readers installed:

~~~bash
python -m pytest -q
~~~

The manufactured tests and isolated M47/M49 regression results are documented in [traceability](TRACEABILITY.md). Frozen cluster artifacts, full upstream execution, and supported-version/installation qualification remain distinct gates.
