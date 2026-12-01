"""B1.2: conservative-state admissibility and global integrals in SI."""

from dataclasses import replace

import numpy as np

from ..contracts import CONSERVATIVE_UNITS, Field, Mesh, Snapshot
from ..operators import PeriodicCartesianGrid


_NAMES = tuple(CONSERVATIVE_UNITS)
_INTEGRALS = ("mass_kg", "Px_kg_m_s", "Py_kg_m_s", "Pz_kg_m_s", "energy_J")


def _fraction(mask, weights, eligible=None):
    """Count and physical-measure fractions with explicit denominators."""
    if eligible is None:
        count, denominator = int(np.count_nonzero(mask)), len(mask)
        measure = float(weights[mask].sum()) if weights is not None else None
        total = float(weights.sum()) if weights is not None else None
    else:
        selected = mask & eligible
        count, denominator = int(np.count_nonzero(selected)), int(np.count_nonzero(eligible))
        measure = float(weights[selected].sum()) if weights is not None else None
        total = float(weights[eligible].sum()) if weights is not None else None
    return {
        "count": count, "denominator_count": denominator,
        "stored_fraction": count / denominator if denominator else None,
        "physical_measure": measure, "denominator_measure": total,
        "weighted_fraction": measure / total if total else None,
    }


def _integral(values, weights):
    if weights is None:
        return {"value": None, "reason": "physical volume weights unavailable"}
    if not np.isfinite(values).all():
        return {"value": None, "reason": "nonfinite or undefined field on integration support"}
    with np.errstate(over="ignore", invalid="ignore"):
        value = float(weights @ values)
    if not np.isfinite(value):
        return {"value": None, "reason": "nonfinite integral"}
    return {"value": value, "reason": None}


def _kinetic_density(rho, momentum, eligible):
    """Evaluate the usual formula, with a scaled fallback for FP64 overflow."""
    result = np.full(rho.shape, np.nan, dtype=np.float64)
    r = rho[eligible]
    m = [component[eligible] for component in momentum]
    with np.errstate(over="ignore", invalid="ignore", divide="ignore", under="ignore"):
        numerator = m[0]**2 + m[1]**2 + m[2]**2
        denominator = 2*r
        k = numerator / denominator
        fallback = (~np.isfinite(numerator) | ~np.isfinite(denominator) | ~np.isfinite(k)
                    | (numerator < np.finfo(np.float64).tiny))
        if fallback.any():
            root = np.sqrt(r[fallback])
            k[fallback] = sum((component[fallback] / root / np.sqrt(2.0))**2
                              for component in m)
    result[eligible] = k
    return result


def conservative_report(snapshot: Snapshot) -> dict:
    """Evaluate complete, co-located conservative fields without clipping.

    'status=ok' means the diagnostic was evaluated, not that the state is valid.
    Stored fractions are always available on a complete state; weighted fractions
    require explicit qualified measures. Raw integrals are channel-wise, not
    suppressed by other invalid channels. No EOS is assumed.
    """
    report = {"sample_id": snapshot.sample_id, "case_id": snapshot.case.case_id,
              "mesh_id": snapshot.mesh.mesh_id, "protocol": "conservative_si_v1"}
    missing = [name for name in _NAMES if name not in snapshot.fields]
    if missing:
        return {**report, "status": "unavailable", "reason": f"missing fields: {missing}"}
    fields = [snapshot.fields[name] for name in _NAMES]
    support = fields[0].support
    if any(field.support != support for field in fields):
        return {**report, "status": "unavailable", "reason": "mixed conservative field support"}
    values = [np.asarray(field.values, dtype=np.float64) for field in fields]
    rho, mx, my, mz, energy = values
    weights = snapshot.mesh.node_weights if support == "node" else snapshot.mesh.cell_weights
    dimension = snapshot.mesh.coordinates.shape[1]
    finite_density = np.isfinite(rho)
    positive_density = finite_density & (rho > 0)
    finite_momentum = np.isfinite(mx) & np.isfinite(my) & np.isfinite(mz)
    finite = finite_density & finite_momentum & np.isfinite(energy)
    eligible = finite & positive_density
    kinetic = _kinetic_density(rho, (mx, my, mz), positive_density & finite_momentum)
    with np.errstate(over="ignore", invalid="ignore"):
        internal = energy - kinetic
    internal_ok = eligible & np.isfinite(internal) & (internal > 0)
    masks = {
        "nonfinite_state": ~finite,
        "nonfinite_density": ~finite_density,
        "nonpositive_density": finite_density & (rho <= 0),
        "density_invalid": ~positive_density,
        "nonpositive_total_energy_density": np.isfinite(energy) & (energy <= 0),
        "conservative_state_invalid": ~internal_ok,
    }
    fractions = {name: _fraction(mask, weights) for name, mask in masks.items()}
    fractions["internal_energy_invalid_given_finite_state_positive_density"] = _fraction(
        ~internal_ok, weights, eligible)
    fractions["nonfinite_internal_energy_given_finite_state_positive_density"] = _fraction(
        ~np.isfinite(internal), weights, eligible)
    fractions["nonpositive_internal_energy_given_finite_state_positive_density"] = _fraction(
        np.isfinite(internal) & (internal <= 0), weights, eligible)
    # Preserve the M47 names and count-based denominators. The historical last
    # name includes nonfinite derived internal energy as well as nonpositivity.
    legacy = {key: fractions[name]["stored_fraction"] for key, name in (
        ("nonfinite_state_fraction", "nonfinite_state"),
        ("nonpositive_or_nonfinite_density_fraction", "density_invalid"),
        ("density_or_internal_energy_invalid_fraction", "conservative_state_invalid"),
        ("nonpositive_internal_energy_given_finite_positive_density_fraction",
         "internal_energy_invalid_given_finite_state_positive_density"),
    )}
    # 2D measures are areas, not volumes. Do not label per-depth integrals as kg/J.
    volume_weights = weights if dimension == 3 else None
    integrals = {name: _integral(value, volume_weights)
                 for name, value in zip(_INTEGRALS, values, strict=True)}
    integrals["kinetic_energy_J"] = _integral(kinetic, volume_weights)
    integrals["internal_energy_J"] = _integral(internal, volume_weights)
    if dimension != 3:
        for entry in integrals.values():
            entry["reason"] = "three-dimensional volume required for SI total"
    mass = integrals["mass_kg"]["value"]
    momentum = [integrals[name]["value"] for name in _INTEGRALS[1:4]]
    bulk = None
    if mass is not None and mass > 0 and all(value is not None for value in momentum):
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            candidate = np.asarray(momentum) / mass
        if np.isfinite(candidate).all():
            bulk = candidate.tolist()
    minima = {}
    for name, value in (("rho_kg_m3", rho), ("rhoE_J_m3", energy),
                        ("rho_e_J_m3", internal)):
        defined = value[np.isfinite(value)]
        minima[name] = {"value": float(defined.min()) if defined.size else None,
                        "finite_count": int(defined.size)}
    return {**report, "status": "ok", "support": support, "spatial_dimension": dimension,
            "stored_count": len(rho), "measure_unit": "m^3" if dimension == 3 else "m^2",
            "physical_measure": float(weights.sum()) if weights is not None else None,
            "conservative_admissible": bool(internal_ok.all()),
            "fractions": fractions, "legacy_m47_stored": legacy, "finite_minima": minima,
            "integrals_si": integrals,
            "bulk_velocity_m_per_s": {"value": bulk, "reason": None if bulk is not None else
                                       "requires finite momentum and finite positive total mass"}}


def periodic_conservative_report(snapshot: Snapshot, grid: PeriodicCartesianGrid, *,
                                 policy: str) -> dict:
    """Keep the stored and retained views separate; explicitly expose endpoint defects.

    The reduced view is a diagnostic selection, not a correction. For a reduced
    artifact no independent duplicate planes exist, so the endpoint audit is None.
    """
    if policy not in ("keep", "drop_max", "periodic_quotient"):
        raise ValueError("unknown endpoint policy")
    native = grid.native_mesh
    expected_coords = native.coordinates if policy == "keep" else native.coordinates[grid.retained]
    expected_weights = native.node_weights if policy == "keep" else grid.cell_volume
    if (not np.array_equal(snapshot.mesh.coordinates, expected_coords)
            or snapshot.mesh.periodic_lengths != native.periodic_lengths
            or snapshot.mesh.node_weights is None
            or not np.allclose(snapshot.mesh.node_weights, expected_weights, rtol=1e-12, atol=0)):
        raise ValueError("snapshot must use the qualified mesh order, lengths and nodal weights")
    if any(snapshot.fields[name].support != "node" for name in _NAMES if name in snapshot.fields):
        raise ValueError("periodic conservative diagnostic requires node-based fields")
    stored = conservative_report(snapshot)
    result = {"endpoint_policy": policy, "stored": stored, "unique": stored,
              "endpoint_audit": None, "native_minus_unique_integrals_si": None}
    if policy != "keep" or stored["status"] != "ok":
        return result
    # No cell operations in this view; use only the qualified periodic nodal measure.
    unique_mesh = Mesh(f"{native.mesh_id}:unique_view", native.coordinates[grid.retained],
                       node_weights=np.full(len(grid.retained), grid.cell_volume),
                       periodic_lengths=native.periodic_lengths)
    fields = {name: Field(grid.unique_values(snapshot.fields[name].values,
                                             require_matching_endpoints=False),
                          CONSERVATIVE_UNITS[name], "node") for name in _NAMES}
    unique = conservative_report(replace(snapshot, mesh=unique_mesh, fields=fields))
    with np.errstate(over="ignore", invalid="ignore"):
        audit = {name: grid.endpoint_audit(snapshot.fields[name].values) for name in _NAMES}
    for entry in audit.values():
        maximum = entry["max_abs_finite_difference"]
        if maximum is not None and not np.isfinite(maximum):
            entry["max_abs_finite_difference"] = None
            entry["max_abs_finite_difference_overflow"] = True
    difference = {}
    for name, entry in stored["integrals_si"].items():
        a, b = entry["value"], unique["integrals_si"][name]["value"]
        delta = a-b if a is not None and b is not None else None
        difference[name] = delta if delta is not None and np.isfinite(delta) else None
    return {**result, "unique": unique, "endpoint_audit": audit,
            "native_minus_unique_integrals_si": difference}
