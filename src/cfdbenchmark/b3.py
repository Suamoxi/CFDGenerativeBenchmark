"""Opt-in B3 spatial diagnostics on the shared qualified unique periodic view."""

from dataclasses import replace

import numpy as np

from .contracts import Field
from .metrics.dissipation import viscous_dissipation, _summarize_dissipation
from .metrics.gradient_statistics import GRADIENT_UNITS, periodic_gradient_budget, velocity_gradient_fields
from .metrics.multiscale import _scalar_grid
from .metrics.pressure_dilatation import pressure_dilatation, _summarize_pressure_dilatation
from .metrics.statistics import (
    _finite, _summarize_statistics, compare_population_statistics, compare_scalar_observations, snapshot_statistics,
)
from .metrics.transport import SUTHERLAND_VISCOSITY, _transport, dynamic_viscosities
from .operators import periodic_velocity_gradient


DISSIPATION_FIELDS = {f"dissipation_{k}": "W/m^3" for k in ("shear", "bulk", "total")}
FIELD_UNITS = {**GRADIENT_UNITS, "pressure_dilatation": "W/m^3", **DISSIPATION_FIELDS}
FIELDS = tuple(FIELD_UNITS)


def case_transport(case):
    """Absence is unknown; an explicitly malformed declaration is structural."""
    return _transport(case) if "transport" in case.metadata else None


def validate_source_fields(snapshot):
    overlap = set(FIELDS) & set(snapshot.fields)
    if overlap:
        raise ValueError(f"B3 reserves derived field names: {sorted(overlap)}")


def _unavailable(exc):
    return dict(status="unavailable", reason=str(exc))


def snapshot_b3(unique, augmented, grid, *, bins=None, spatial_w1_points=0, calibrating=False):
    """Evaluate one realization; reuse its EOS and form its full gradient once.

    unique and augmented are the same already-qualified, uniformly weighted
    unique view, with the latter carrying only B2-reconstructed EOS fields.
    No local arrays or full gradient are returned.
    """
    validate_source_fields(unique)
    local, sections = {}, {}
    weights = np.full(grid.shape, grid.cell_volume)

    def field(name, source=unique):
        return _scalar_grid(source, grid, "periodic_quotient", name, None)[0]

    try:
        u = np.empty((*grid.shape, 3), dtype=np.float64)
        for i, name in enumerate("uvw"):
            u[..., i] = field(name)
        a = periodic_velocity_gradient(u, grid.spacing)
        local.update(velocity_gradient_fields(a))
        sections["kinematics"] = dict(status="ok")
        if not calibrating:
            sections["kinematics"]["periodic_budget_s_minus_2"] = periodic_gradient_budget(local)
    except ValueError as exc:
        local.clear()
        sections["kinematics"] = _unavailable(exc)

    if sections["kinematics"]["status"] != "ok":
        for name in ("pressure_dilatation", "dissipation"):
            sections[name] = _unavailable("velocity-gradient prerequisites unavailable")
    else:
        theta = local["divergence"]
        try:
            p = field("pressure_eos", augmented)
            conversion = pressure_dilatation(p, theta)
            section = dict(status="ok")
            if not calibrating:
                section.update(_summarize_pressure_dilatation(p, theta, conversion, weights))
            local["pressure_dilatation"] = conversion
            sections["pressure_dilatation"] = section
        except ValueError as exc:
            sections["pressure_dilatation"] = _unavailable(exc)

        try:
            transport = case_transport(unique.case)
            if transport is None:
                raise ValueError("explicit molecular transport not declared")
            temperature = field("temperature_eos", augmented) if transport["model"] == SUTHERLAND_VISCOSITY else None
            mu, zeta = dynamic_viscosities(unique.case, temperature=temperature)
            rates = viscous_dissipation(a, shear_viscosity=mu, bulk_viscosity=zeta)
            section = dict(status="ok")
            if not calibrating:
                section.update(_summarize_dissipation(rates, mu, zeta, weights))
                rho_mean = float(_finite(np.mean(field("rho"))))
                if rho_mean <= 0:
                    raise ValueError("nonrepresentable positive mean density")
                with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
                    section.update(mean_density_kg_m3=rho_mean, mass_specific_dissipation_m2_s3={
                        k: float(_finite(v/rho_mean)) for k, v in section["mean_dissipation_W_m3"].items()})
            local.update({f"dissipation_{k}": v for k, v in rates.items()})
            sections["dissipation"] = section
        except ValueError as exc:
            sections["dissipation"] = _unavailable(exc)

    # Convert Cartesian order back to the exact unique storage order.
    derived = {name: Field(np.asarray(value).reshape(-1)[grid.unique_linear], FIELD_UNITS[name], "node")
               for name, value in local.items()}
    snapshot = replace(unique, fields={**unique.fields, **derived})
    stats = snapshot_statistics(snapshot, FIELDS, bins=bins, covariance=False,
                                quantile_probabilities=() if calibrating else (.05, .5, .95),
                                spatial_w1_points=spatial_w1_points)
    for name in FIELDS:
        if name not in derived:
            family = ("kinematics" if name in GRADIENT_UNITS else
                      "pressure_dilatation" if name == "pressure_dilatation" else "dissipation")
            stats["variables"][name]["reason"] = sections[family]["reason"]
    return dict(sample_id=unique.sample_id, **sections, statistics=stats)


SCALAR_UNITS = {
    **{f"kinematics/periodic_budget_s_minus_2/{k}": "1/s^2" for k in (
        "gradient_norm", "divergence", "vorticity", "twice_deviatoric_strain",
        "gradient_closure_error", "strain_closure_error")},
    **{f"pressure_dilatation/{group}/{k}": unit for group, unit in (
        ("mean_conversion_W_m3", "W/m^3"), ("integrated_conversion_W", "W"))
        for k in ("net", "expansion", "compression", "mean_absolute", "sign_split_closure_error")},
    **{f"pressure_dilatation/volume_fractions/{k}": "1" for k in ("expansion", "compression", "zero")},
    **{f"pressure_dilatation/{k}": unit for k, unit in (
        ("rms_W_m3", "W/m^3"), ("net_over_absolute", "1"), ("mean_pressure_Pa", "Pa"),
        ("mean_divergence_s_minus_1", "1/s"), ("pressure_divergence_covariance_W_m3", "W/m^3"),
        ("pressure_divergence_correlation", "1"), ("product_of_means_W_m3", "W/m^3"),
        ("mean_decomposition_closure_error_W_m3", "W/m^3"))},
    **{f"dissipation/{group}/{k}": unit for group, unit in (
        ("mean_dissipation_W_m3", "W/m^3"), ("integrated_dissipation_W", "W"),
        ("mass_specific_dissipation_m2_s3", "m^2/s^3"))
        for k in ("shear", "bulk", "total", "closure_error")},
    "dissipation/rms_total_W_m3": "W/m^3",
    "dissipation/bulk_fraction": "1",
    "dissipation/mean_density_kg_m3": "kg/m^3",
    **{f"dissipation/viscosity/{name}/{stat}": "Pa*s" for name in ("shear", "bulk")
       for stat in ("mean", "min", "max")},
}


def _lookup(row, path):
    value = row
    for name in path.split("/"):
        value = value.get(name)
        if value is None:
            return None
    return value


def _summarize(population, rows):
    if tuple(r["sample_id"] for r in rows) != population.sample_ids:
        raise ValueError("B3 sample identity mismatch")
    stats = _summarize_statistics(population, FIELDS, [r["statistics"] for r in rows], covariance=False)
    availability = {}
    for family in ("kinematics", "pressure_dilatation", "dissipation"):
        count = sum(r[family]["status"] == "ok" for r in rows)
        availability[family] = dict(total_count=len(rows), available_count=count, unavailable_count=len(rows)-count)
    return dict(population_id=population.population_id, count=len(rows), availability=availability,
                statistics=stats, per_sample=rows)


def finalize_b3(reference, generated, ref_rows, gen_rows, case, calibration):
    """Equal-realization population comparisons, then discard large intermediates."""
    ref, gen = _summarize(reference, ref_rows), _summarize(generated, gen_rows)
    comparisons = dict(
        statistics=compare_population_statistics(ref["statistics"], gen["statistics"]),
        scalars={name: dict(unit=unit, **compare_scalar_observations(
            [_lookup(row, name) for row in ref_rows], [_lookup(row, name) for row in gen_rows]))
            for name, unit in SCALAR_UNITS.items()},
    )
    for pop in (ref, gen):
        pop["statistics"].pop("per_sample")
        # These arrays were needed for the computed comparisons, not replay.
        for row in pop["per_sample"]:
            for entry in row["statistics"]["variables"].values():
                entry.pop("spatial_w1_representatives", None)
                entry.pop("histogram", None)
    return dict(protocol="integrated_b3_si_v1", case=case, calibration=calibration, field_units=FIELD_UNITS,
                derivative="centered_periodic_order2", support="qualified_unique_periodic_uniform_volume",
                reference=ref, generated=gen, comparisons=comparisons,
                interpretation="separate physical diagnostics; no aggregate score or native solver energy balance")
