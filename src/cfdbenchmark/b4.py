"""Opt-in B4 population diagnostics at explicit physical filter scales."""

from dataclasses import replace
from numbers import Real

import numpy as np

from .contracts import Field
from .b2 import THERMODYNAMIC_FIELDS
from .metrics.filtered_favre import _snapshot_filtered_favre, FIELD_UNITS as MOMENT_UNITS
from .metrics.sgs_transfer import (
    FAMILIES, TRANSFER_UNITS, filtered_transfer_fields, _snapshot_transfer_report,
)
from .metrics.multiscale import _scalar_grid
from .metrics.statistics import (
    _summarize_statistics, compare_population_statistics, compare_scalar_observations, snapshot_statistics,
)
from .metrics.thermodynamics import _thermodynamic_report
from .operators.filtering import PeriodicSpatialFilter


_COMPONENTS = {f"tau_{i}{j}": ("tau", (m, n), "Pa")
               for m, i in enumerate("xyz") for n, j in enumerate("xyz") if m <= n}
_COMPONENTS.update({f"b_{i}": ("density_velocity_covariance", (m,), "kg/(m^2*s)")
                    for m, i in enumerate("xyz")})
FIELD_UNITS = {
    **{name: MOMENT_UNITS[name] for name in (
        "rho_bar", "rhoE_bar", "kinetic_filtered", "kinetic_resolved", "kinetic_sgs",
        "pressure_bar", "pressure_resolved", "pressure_commutator", "temperature_resolved")},
    **{name: value[2] for name, value in _COMPONENTS.items()},
    **{name: unit for name, unit in TRANSFER_UNITS.items() if name != "pi_closure_error"},
}
FIELDS = tuple(FIELD_UNITS)

_MOMENT_FAMILIES = ("kinematics", "filtered_energy", "fine_thermodynamics",
                    "filtered_thermodynamics", "filtered_pressure", "pressure_commutator")
FAMILY_NAMES = (*_MOMENT_FAMILIES, *FAMILIES)
_RATE_NAMES = tuple(name for name in TRANSFER_UNITS if name != "pi_closure_error")
SCALAR_UNITS = {
    **{f"kinematics/{k}": unit for k, unit in (
        ("minimum_stress_eigenvalue_Pa", "Pa"), ("raw_negative_eigenvalue_fraction", "1"),
        ("raw_negative_sgs_energy_fraction", "1"), ("max_abs_kinetic_closure_error_J_m3", "J/m^3"),
        ("max_abs_shifted_kinetic_closure_error_J_m3", "J/m^3"))},
    **{f"kinematics/integrated_kinetic_energy_J/{k}": "J" for k in ("filtered", "resolved", "sgs")},
    "pressure_commutator/constant_gamma_identity_max_abs_Pa": "Pa",
    **{f"{family}/{k}": "1" for family in ("fine_thermodynamics", "filtered_thermodynamics")
       for k in ("admissible", "invalid_fraction", "outside_table_fraction")},
    **{f"{name}/{group}/{k}": unit for name in _RATE_NAMES
       for group, unit in (("mean_rate_W_m3", "W/m^3"), ("integrated_rate_W", "W"))
       for k in ("net", "positive", "negative", "mean_absolute", "sign_split_closure_error")},
    **{f"{name}/volume_fractions/{k}": "1" for name in _RATE_NAMES for k in ("positive", "negative", "zero")},
    **{f"{name}/rms_W_m3": "W/m^3" for name in _RATE_NAMES},
    **{f"{name}/net_over_absolute": "1" for name in _RATE_NAMES},
    "pi_closure_error/rms_W_m3": "W/m^3",
    "periodic_pressure_work_mean_closure_error_W_m3": "W/m^3",
}


def validate_filters(filters):
    """Canonical ordered (kernel, physical width in m) pairs; no inferred widths."""
    if not isinstance(filters, (list, tuple)):
        raise ValueError("b4_filters must be a sequence of (kind, width_m) pairs")
    result = []
    for entry in filters:
        if not isinstance(entry, (list, tuple)) or len(entry) != 2:
            raise ValueError("b4_filters requires (kind, width_m) pairs")
        kind, width = entry
        if not isinstance(kind, str) or kind not in ("top_hat", "gaussian"):
            raise ValueError("unknown B4 filter kind")
        if (isinstance(width, (bool, np.bool_)) or not isinstance(width, Real)
                or not np.isfinite(width) or width <= 0):
            raise ValueError("B4 filter width_m must be finite and positive")
        result.append((kind, float(width)))
    if len(set(result)) != len(result):
        raise ValueError("duplicate B4 filter scales")
    return tuple(result)


def prepare_filters(grid, filters):
    if filters and min(grid.shape) < 3:
        raise ValueError("B4 centered derivatives require three unique points per direction")
    return {f"scale_{i:03d}": PeriodicSpatialFilter(grid.shape, grid.spacing, kind=kind, width_m=width)
            for i, (kind, width) in enumerate(validate_filters(filters))}


def filter_metadata(g):
    return dict(kind=g.kind, width_m=g.width_m, shape=list(g.shape), spacing_m=list(g.spacing),
                width_over_spacing=[g.width_m/h for h in g.spacing])


def validate_source_fields(snapshot):
    overlap = set(FIELDS) & set(snapshot.fields)
    if overlap:
        raise ValueError(f"B4 reserves derived field names: {sorted(overlap)}")


def _lookup(mapping, path):
    value = mapping
    for name in path.split("/"):
        if not isinstance(value, dict):
            return None
        value = value.get(name)
    return value


def _compact(report):
    base = report["filtered_favre"]
    availability = {name: {k: v for k, v in base[name].items() if k in ("status", "reason")}
                    for name in _MOMENT_FAMILIES}
    availability.update(report["availability"])
    values = {}
    for name in SCALAR_UNITS:
        if name.startswith(("kinematics/", "pressure_commutator/")):
            values[name] = _lookup(base, name)
        elif name.startswith(("fine_thermodynamics/", "filtered_thermodynamics/")):
            family, key = name.split("/")
            section = base[family]
            path = {"admissible": "thermodynamic_admissible",
                    "invalid_fraction": "fractions/thermodynamic_state_invalid/weighted_fraction",
                    "outside_table_fraction": "fractions/outside_table_energy_range/weighted_fraction"}[key]
            values[name] = _lookup(section, path)
        elif name == "periodic_pressure_work_mean_closure_error_W_m3":
            values[name] = report[name]
        else:
            values[name] = _lookup(report["statistics"], name)
    return availability, {name: float(value) if value is not None else None for name, value in values.items()}


def _statistics(unique, grid, fields, *, bins, spatial_w1_points, calibrating):
    scalar = {name: fields[name] for name in FIELDS if name in fields}
    for name, (source, indices, _) in _COMPONENTS.items():
        if source in fields:
            scalar[name] = fields[source][(..., *indices)]
    # Invalid EOS values are still audited in B4.2, never compared as valid pressure/T.
    for name in ("pressure_resolved", "temperature_resolved"):
        if name in scalar and (not np.isfinite(scalar[name]).all() or np.any(scalar[name] <= 0)):
            del scalar[name]
    derived = {name: Field(value.reshape(-1)[grid.unique_linear], FIELD_UNITS[name], "node")
               for name, value in scalar.items()}
    snapshot = replace(unique, fields={**unique.fields, **derived})
    stats = snapshot_statistics(snapshot, FIELDS, bins=bins, covariance=False,
                                quantile_probabilities=() if calibrating else (.05, .5, .95),
                                spatial_w1_points=spatial_w1_points)
    # Retain fixed-count compact NumPy representatives until the common W1 reduction.
    # These are removed before serialization; full spatial fields are not retained.
    for entry in stats["variables"].values():
        if entry["status"] == "ok":
            entry["spatial_w1_representatives"] = np.asarray(entry["spatial_w1_representatives"], dtype=np.float64)
    return stats


def snapshot_b4(unique, augmented, grid, filters, *, calibration=None,
                spatial_w1_points=0, calibrating=False, fine_report=None):
    """Yield one compact descriptor row per scale; share fine EOS and velocity.

    unique and augmented are the same already-qualified unique snapshot; only
    the existing B2 reconstruction may supply its derived thermodynamic fields.
    The filtered-state EOS must still be reconstructed separately at each scale.
    """
    validate_source_fields(unique)
    source = {name: augmented.fields[name] for name in THERMODYNAMIC_FIELDS if name in augmented.fields} or None
    if fine_report is None:
        fine_report = _thermodynamic_report(unique, fields=source)
    fine_eos = (source, fine_report)
    weights = np.full(grid.shape, grid.cell_volume)
    fine_velocity = None
    # Compute once, and only if a scale can use valid fine pressure.
    if source is not None and "pressure_eos" in source:
        p = source["pressure_eos"].values
        if np.isfinite(p).all() and np.all(p > 0):
            try:
                fine_velocity = np.stack([_scalar_grid(unique, grid, "periodic_quotient", name, None)[0]
                                          for name in "uvw"], axis=-1)
            except ValueError:
                # A nonrepresentable velocity is independently rejected by B4.2.
                pass
    for key, g in filters.items():
        base = _snapshot_filtered_favre(unique, grid, policy="periodic_quotient", g=g, fine_eos=fine_eos)
        if calibrating:
            transfers = filtered_transfer_fields(base["fields"], g, fine_velocity=fine_velocity)
            stats = _statistics(unique, grid, {**base["fields"], **transfers["fields"]},
                                bins=None, spatial_w1_points=0, calibrating=True)
            del base, transfers
            yield key, stats
        else:
            result = _snapshot_transfer_report(base, g, fine_velocity, weights)
            availability, scalars = _compact(result["report"])
            stats = _statistics(unique, grid, result["fields"],
                                bins=calibration[key]["edges_si"], spatial_w1_points=spatial_w1_points,
                                calibrating=False)
            del base, result
            yield key, dict(sample_id=unique.sample_id, availability=availability, scalars=scalars, statistics=stats)


def _summarize(population, rows):
    if tuple(row["sample_id"] for row in rows) != population.sample_ids:
        raise ValueError("B4 sample identity mismatch")
    stats = _summarize_statistics(population, FIELDS, [r["statistics"] for r in rows], covariance=False)
    availability = {}
    for family in FAMILY_NAMES:
        count = sum(r["availability"][family]["status"] == "ok" for r in rows)
        availability[family] = dict(total_count=len(rows), available_count=count, unavailable_count=len(rows)-count)
    return dict(population_id=population.population_id, count=len(rows), availability=availability,
                statistics=stats, per_sample=rows)


def finalize_b4(reference, generated, ref_rows, gen_rows, case, filters, calibration):
    """Compare each scale separately with equal realization weighting."""
    scales = {}
    for key, g in filters.items():
        rr, gg = ref_rows[key], gen_rows[key]
        ref, gen = _summarize(reference, rr), _summarize(generated, gg)
        comparisons = dict(statistics=compare_population_statistics(ref["statistics"], gen["statistics"]),
                           scalars={name: dict(unit=unit, **compare_scalar_observations(
                               [row["scalars"][name] for row in rr], [row["scalars"][name] for row in gg]))
                               for name, unit in SCALAR_UNITS.items()})
        for pop in (ref, gen):
            pop["statistics"].pop("per_sample")
            for row in pop["per_sample"]:
                for entry in row["statistics"]["variables"].values():
                    entry.pop("spatial_w1_representatives", None)
                    entry.pop("histogram", None)
        scales[key] = dict(filter=filter_metadata(g), calibration=calibration[key],
                           reference=ref, generated=gen, comparisons=comparisons)
    return dict(protocol="integrated_b4_si_v1", case=case, field_units=FIELD_UNITS,
                derivative="centered_periodic_order2", support="qualified_unique_periodic_uniform_volume",
                sign_conventions=dict(inter_scale="positive_forward_transfer", pressure="positive_kinetic_energy_source"),
                scales=scales, interpretation="explicit same-grid scale diagnostics; not the native implicit LES filter or DNS-to-LES closure")
