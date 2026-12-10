"""B4.5c.1: operator-matched population statistics on periodic coarse volumes."""

from dataclasses import replace
from numbers import Real

import numpy as np

from .contracts import Field, CONSERVATIVE_UNITS, Population
from .metrics.euler_flux import FLUX_CHANNELS, FLUX_UNITS
from .metrics.statistics import (
    snapshot_statistics, _summarize_statistics, compare_population_statistics,
    compare_scalar_observations,
)
from .operators.restriction import PeriodicBlockRestriction
from .operators.dual_volume import PeriodicDualVolumeRestriction


# Scalar fields on the canonical target lattice; direction precedes flux channel.
COMPONENTS = {f"tau_{a}{b}": ("tau", (i, j), "Pa")
              for i, a in enumerate("xyz") for j, b in enumerate("xyz") if i <= j}
for name, source, unit in (("b", "density_velocity_covariance", "kg/(m^2*s)"),
                           ("momentum_bar", "momentum_bar", "kg/(m^2*s)"),
                           ("velocity_favre", "velocity_favre", "m/s")):
    COMPONENTS.update({f"{name}_{a}": (source, (i,), unit) for i, a in enumerate("xyz")})
COMPONENTS.update({f"flux_correction_{a}_{name}": ("flux_correction", (i, j), FLUX_UNITS[j])
                   for i, a in enumerate("xyz") for j, name in enumerate(FLUX_CHANNELS)})
FIELD_UNITS = {
    "rho_bar": "kg/m^3", "rhoE_bar": "J/m^3",
    **{f"kinetic_{k}": "J/m^3" for k in ("filtered", "resolved", "sgs")},
    **{k: "Pa" for k in ("pressure_bar", "pressure_resolved", "pressure_commutator")},
    **{name: v[2] for name, v in COMPONENTS.items()},
}
FIELDS = tuple(FIELD_UNITS)
FAMILIES = ("kinematics", "filtered_energy", "fine_thermodynamics", "coarse_thermodynamics",
            "filtered_pressure", "pressure_commutator", "fine_flux", "coarse_flux", "correction")
SCALAR_UNITS = {
    **{f"kinematics/{k}": unit for k, unit in (
        ("minimum_stress_eigenvalue_Pa", "Pa"), ("raw_negative_eigenvalue_fraction", "1"),
        ("raw_negative_sgs_energy_fraction", "1"), ("max_abs_kinetic_closure_error_J_m3", "J/m^3"),
        ("max_abs_shifted_kinetic_closure_error_J_m3", "J/m^3"))},
    **{f"kinematics/integrated_kinetic_energy_J/{k}": "J" for k in ("filtered", "resolved", "sgs")},
    **{f"{family}/{k}": "1" for family in ("fine_thermodynamics", "coarse_thermodynamics")
       for k in ("thermodynamic_admissible", "fractions/thermodynamic_state_invalid/weighted_fraction",
                 "fractions/outside_table_energy_range/weighted_fraction")},
    "pressure_commutator/constant_gamma_identity_max_abs_Pa": "Pa",
    **{f"conservative_integrals/{name}/{k}": unit
       for name, unit in zip(CONSERVATIVE_UNITS, ("kg", "kg*m/s", "kg*m/s", "kg*m/s", "J"), strict=True)
       for k in ("fine", "coarse", "closure_error")},
    **{f"correction/groups/{group}/{k}": unit
       for group, unit in (("mass", FLUX_UNITS[0]), ("momentum", FLUX_UNITS[1]),
                           ("total_energy", FLUX_UNITS[4])) for k in ("rms", "max_abs")},
    "correction/max_abs_mass_correction_kg_m2_s": FLUX_UNITS[0],
    "correction/max_abs_momentum_split_error_Pa": "Pa",
}


def _get(report, path):
    value = report
    for key in path.split("/"):
        if not isinstance(value, dict):
            return None
        value = value.get(key)
    return value


def _row(result, *, bins=None, spatial_w1_points=0, calibrating=False):
    """Reduce one B4.5a/b result; never substitute auxiliary source fields."""
    report, fields, coarse = (result[k] for k in ("report", "fields", "coarse_snapshot"))
    scalar = {name: fields[name] for name in FIELDS if name in fields and name not in COMPONENTS}
    for name, (source, indices, _) in COMPONENTS.items():
        if source in fields:
            scalar[name] = fields[source][(..., *indices)]
    # Invalid coarse EOS values are audited below but not treated as valid pressure.
    for name in ("pressure_bar", "pressure_resolved"):
        if name in scalar and (not np.isfinite(scalar[name]).all() or np.any(scalar[name] <= 0)):
            del scalar[name]
    if coarse is None or not scalar:
        stats = dict(sample_id=report["sample_id"], case_id=report["case_id"],
                     mesh_id=report["mesh_id"], covariance=None,
                     variables={name: dict(status="unavailable", reason="no available restricted field")
                                for name in FIELDS})
    else:
        derived = {name: Field(value.reshape(-1), FIELD_UNITS[name], "node")
                   for name, value in scalar.items()}
        stats = snapshot_statistics(replace(coarse, fields=derived), FIELDS, bins=bins,
                                    quantile_probabilities=() if calibrating else (.05, .5, .95),
                                    spatial_w1_points=spatial_w1_points, covariance=False)
        for entry in stats["variables"].values():
            if entry["status"] == "ok":
                entry["spatial_w1_representatives"] = np.asarray(entry["spatial_w1_representatives"], dtype=np.float64)
    if calibrating:
        return stats
    availability = {name: {k: v for k, v in report[name].items() if k in ("status", "reason")}
                    for name in FAMILIES}
    values = {name: _get(report, name) for name in SCALAR_UNITS}
    return dict(sample_id=report["sample_id"], source_mesh_id=report["mesh_id"],
                endpoint_audit=report["endpoint_audit"], availability=availability,
                scalars={k: float(v) if v is not None else None for k, v in values.items()},
                statistics=stats)


def _summarize(population, rows):
    if tuple(r["sample_id"] for r in rows) != population.sample_ids:
        raise ValueError("restriction population sample identity mismatch")
    stats = _summarize_statistics(population, FIELDS, [r["statistics"] for r in rows], covariance=False)
    availability = {}
    for name in FAMILIES:
        count = sum(r["availability"][name]["status"] == "ok" for r in rows)
        availability[name] = dict(total_count=len(rows), available_count=count, unavailable_count=len(rows)-count)
    return dict(population_id=population.population_id, count=len(rows), availability=availability,
                statistics=stats, per_sample=rows)


def _finalize(reference, generated, ref_rows, gen_rows):
    """Unpaired equal-realization comparisons; compact only after W1 reduction."""
    ref, gen = _summarize(reference, ref_rows), _summarize(generated, gen_rows)
    comparisons = dict(statistics=compare_population_statistics(ref["statistics"], gen["statistics"]),
                       scalars={name: dict(unit=unit, **compare_scalar_observations(
                           [r["scalars"][name] for r in ref_rows], [r["scalars"][name] for r in gen_rows]))
                           for name, unit in SCALAR_UNITS.items()})
    for pop in (ref, gen):
        pop["statistics"].pop("per_sample")
        for row in pop["per_sample"]:
            for entry in row["statistics"]["variables"].values():
                entry.pop("spatial_w1_representatives", None)
                entry.pop("histogram", None)
    return dict(reference=ref, generated=gen, comparisons=comparisons)


def evaluate_restricted_population(reference: Population, generated: Population, grid, *,
                                   reference_policy, generated_policy, factors=None, target_grid=None,
                                   histogram_bins=200, histogram_sigma=10., spatial_w1_points=2048):
    """Compare fine ensembles under one identical, explicitly selected positive Q.

    Exactly one of factors (nested) or target_grid (direct overlap) is required.
    Reference calibration is an optional additional pass. No implicit pairing,
    independent native LES coarse state, hierarchy or extra filter is inferred.
    """
    from .evaluation import _case_signature, _calibrated_bins
    from .b2 import case_eos_metadata
    from .metrics.euler_flux import _snapshot_volume_euler_flux
    from .metrics.multiscale import _validate_mesh
    from .operators.cartesian import PeriodicCartesianGrid

    if reference.role != "reference" or generated.role != "generated" or reference.split != generated.split:
        raise ValueError("expected independent reference/generated populations on a common split")
    if (factors is None) == (target_grid is None):
        raise ValueError("specify exactly one of nested factors or direct target_grid")
    if not isinstance(grid, PeriodicCartesianGrid):
        raise ValueError("qualified source PeriodicCartesianGrid required")
    if any(p not in ("keep", "drop_max", "periodic_quotient") for p in (reference_policy, generated_policy)):
        raise ValueError("unknown endpoint policy")
    if any(type(n) is not int or n < 0 for n in (histogram_bins, spatial_w1_points)):
        raise ValueError("histogram_bins and spatial_w1_points must be nonnegative integers")
    if (isinstance(histogram_sigma, (bool, np.bool_)) or not isinstance(histogram_sigma, Real)
            or not np.isfinite(histogram_sigma) or histogram_sigma <= 0):
        raise ValueError("histogram_sigma must be positive and finite")
    if factors is not None:
        q = PeriodicBlockRestriction.from_grid(grid, factors=factors)
        label, protocol = "nested", "nested_euler_flux_si_v1"
    else:
        q = PeriodicDualVolumeRestriction.from_grids(grid, target_grid)
        label, protocol = "dual_volume", "direct_dual_volume_euler_flux_si_v1"
    case = None

    def collect(pop, policy, *, bins=None, calibrating=False):
        nonlocal case
        rows = []
        for snapshot in pop:
            _validate_mesh(snapshot, grid, policy)
            signature = _case_signature(snapshot)
            signature.update(case_eos_metadata(snapshot.case))
            if case is None:
                case = signature
            elif signature != case:
                raise ValueError("incompatible case physical metadata")
            result = _snapshot_volume_euler_flux(snapshot, grid, policy=policy, q=q, target_grid=target_grid,
                                                  label=label, protocol=protocol)
            rows.append(_row(result, bins=bins, spatial_w1_points=0 if calibrating else spatial_w1_points,
                             calibrating=calibrating))
            del result
        return rows

    baseline = None
    if histogram_bins:
        baseline = _summarize_statistics(reference, FIELDS,
                    collect(reference, reference_policy, calibrating=True), covariance=False)
    bins, skipped = _calibrated_bins(baseline, FIELDS, histogram_bins, histogram_sigma)
    del baseline
    ref_rows = collect(reference, reference_policy, bins=bins)
    gen_rows = collect(generated, generated_policy, bins=bins)
    return dict(protocol="restricted_population_si_v1", snapshot_protocol=protocol, case=case,
                source_mesh_id=grid.native_mesh.mesh_id,
                target_mesh_id=target_grid.native_mesh.mesh_id if target_grid is not None else None,
                restriction=q.metadata(), endpoint_policies=dict(reference=reference_policy, generated=generated_policy),
                field_units=FIELD_UNITS, scalar_units=SCALAR_UNITS, output_order="Cartesian_C",
                calibration=dict(edges_si=bins, skipped=skipped, histogram_bins=histogram_bins,
                                 histogram_sigma=float(histogram_sigma), spatial_w1_points=spatial_w1_points),
                interpretation="operator-matched unpaired fine populations; not an independent native LES or conditional SR test",
                **_finalize(reference, generated, ref_rows, gen_rows))
