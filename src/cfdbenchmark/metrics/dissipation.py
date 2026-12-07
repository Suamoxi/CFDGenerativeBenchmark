"""B3.3: nonnegative Newtonian molecular viscous dissipation."""

import numpy as np

from ..operators.differential import _gradient_tensor, strain_rate
from .statistics import _finite, _sample, weighted_moments


_PROTOCOL = "viscous_dissipation_si_v1"


def _viscosity(value, shape, name):
    raw = np.asarray(value)
    if raw.dtype.kind not in "fiu":
        raise ValueError(f"{name} viscosity must be real numeric")
    v = np.asarray(raw, dtype=np.float64)
    if v.shape not in ((), shape) or not np.isfinite(v).all() or np.any(v < 0):
        raise ValueError(f"{name} viscosity must be finite nonnegative, scalar or co-located")
    return v


def _dissipation(a, mu, zeta):
    s = strain_rate(a, deviatoric=True)
    with np.errstate(over="ignore", invalid="ignore", under="ignore"):
        theta = a[..., 0, 0]+a[..., 1, 1]+a[..., 2, 2]
        # Reuse the owned strain array and scale before squaring.
        s *= np.sqrt(mu)[..., None, None]
        shear = 2.*np.einsum("...ij,...ij->...", s, s)
        bulk = (np.sqrt(zeta)*theta)**2
        total = shear+bulk
    _finite(total)
    return dict(shear=shear, bulk=bulk, total=total)


def viscous_dissipation(gradient, *, shear_viscosity, bulk_viscosity):
    """Return local shear, bulk and total molecular dissipation in W/m^3.

    Gradient A[...,i,j]=d_j u_i in s^-1. Both viscosities are explicit in
    Pa*s and are either scalars or arrays matching the full leading support.
    """
    a = _gradient_tensor(gradient)
    mu = _viscosity(shear_viscosity, a.shape[:-2], "shear")
    zeta = _viscosity(bulk_viscosity, a.shape[:-2], "bulk")
    return _dissipation(a, mu, zeta)


def viscous_dissipation_statistics(gradient, *, shear_viscosity, bulk_viscosity, volume_weights):
    """Full-support volume-weighted moments and power budgets, without masking."""
    a = _gradient_tensor(gradient)
    shape = a.shape[:-2]
    mu = _viscosity(shear_viscosity, shape, "shear")
    zeta = _viscosity(bulk_viscosity, shape, "bulk")
    return _summarize_dissipation(_dissipation(a, mu, zeta), mu, zeta, volume_weights)


def _summarize_dissipation(local, mu, zeta, volume_weights):
    """Summarize already validated co-located rates and coefficients."""
    shape = local["total"].shape
    weights = np.asarray(volume_weights)
    if weights.shape != shape:
        raise ValueError("volume weights must match the co-located gradient support")
    _, w = _sample(local["total"].ravel(), weights.ravel())
    if np.any(w <= 0):
        raise ValueError("nonrepresentable normalized volume weights")
    volume = float(np.asarray(weights, dtype=np.float64).sum())
    moments = {name: weighted_moments(value.ravel(), weights.ravel()) for name, value in local.items()}
    rates = {name: entry["mean"] for name, entry in moments.items()}
    rates["closure_error"] = rates["total"]-(rates["shear"]+rates["bulk"])
    with np.errstate(over="ignore", invalid="ignore", divide="ignore", under="ignore"):
        integrated = {name: float(volume*value) for name, value in rates.items()}
        rms = float(np.hypot(rates["total"], moments["total"]["std"]))
        fraction = rates["bulk"]/rates["total"] if rates["total"] > 0 else None
    _finite([*rates.values(), *integrated.values(), rms, fraction if fraction is not None else 0.])
    viscosity = {}
    for name, value in (("shear", mu), ("bulk", zeta)):
        stats = weighted_moments(np.broadcast_to(value, shape).ravel(), weights.ravel())
        viscosity[name] = {k: stats[k] for k in ("mean", "min", "max")}
    return dict(protocol=_PROTOCOL, sign_convention="nonnegative_kinetic_energy_sink",
                unit="W/m^3", viscosity_unit="Pa*s", physical_volume_m3=volume,
                point_count=int(local["total"].size), moments=moments, mean_dissipation_W_m3=rates,
                integrated_dissipation_W=integrated, rms_total_W_m3=rms, bulk_fraction=fraction,
                viscosity=viscosity)


def snapshot_viscous_dissipation(snapshot, grid, *, policy):
    """Use declared molecular transport and the qualified unique periodic grid."""
    from ..operators import periodic_velocity_gradient
    from .multiscale import _audit_endpoint, _scalar_grid, _validate_mesh
    from .thermodynamics import _eos_metadata, reconstruct_thermodynamics
    from .transport import SUTHERLAND_VISCOSITY, _transport, dynamic_viscosities

    _validate_mesh(snapshot, grid, policy)
    audit = {} if policy == "keep" else None
    report = dict(protocol=_PROTOCOL, sample_id=snapshot.sample_id, case_id=snapshot.case.case_id,
                  mesh_id=snapshot.mesh.mesh_id, endpoint_policy=policy, endpoint_audit=audit,
                  shape=list(grid.shape), spacing_m=list(grid.spacing), derivative="centered_periodic_order2",
                  transport=None, temperature_source=None)
    try:
        transport = _transport(snapshot.case)
    except ValueError as exc:
        transport, transport_error = None, str(exc)
    if audit is not None:
        names = ["rho", "rhou", "rhov", "rhow"]
        if transport is not None and transport["model"] == SUTHERLAND_VISCOSITY:
            names.append("rhoE")
        for name in names:
            field = snapshot.fields.get(name)
            if field is not None and field.support == "node" and field.values.ndim == 1:
                audit[name] = _audit_endpoint(grid, field.values)
    if transport is None:
        return dict(report, status="unavailable", reason=transport_error)
    report["transport"] = transport
    try:
        t = None
        if transport["model"] == SUTHERLAND_VISCOSITY:
            report.update(temperature_source="reconstructed_eos", eos=snapshot.case.eos,
                          eos_parameters=dict(snapshot.case.eos_parameters),
                          eos_provenance=snapshot.case.metadata.get("eos_provenance"), **_eos_metadata(snapshot.case))
            field = reconstruct_thermodynamics(snapshot)["temperature_eos"]
            if field.support != "node" or field.unit != "K" or field.values.ndim != 1:
                raise ValueError("Sutherland transport requires scalar EOS temperature in K on nodal support")
            values = field.values
            if policy == "keep":
                values = grid.unique_values(values, require_matching_endpoints=False)
            t = grid.to_grid(values, support="unique")
        mu, zeta = dynamic_viscosities(snapshot.case, temperature=t)
        u = np.empty((*grid.shape, 3), dtype=np.float64)
        for i, name in enumerate("uvw"):
            u[..., i] = _scalar_grid(snapshot, grid, policy, name, audit)[0]
        a = periodic_velocity_gradient(u, grid.spacing)
        weights = np.full(grid.shape, grid.cell_volume)
        result = viscous_dissipation_statistics(a, shear_viscosity=mu, bulk_viscosity=zeta, volume_weights=weights)
        rho = _scalar_grid(snapshot, grid, policy, "rho", audit)[0]
        mean_density = float(_finite(np.mean(rho)))
        if mean_density <= 0:
            raise ValueError("nonrepresentable positive mean density")
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            specific = {k: float(_finite(v/mean_density)) for k, v in result["mean_dissipation_W_m3"].items()}
    except ValueError as exc:
        return dict(report, status="unavailable", reason=str(exc))
    return {**report, "status": "ok", **result, "mean_density_kg_m3": mean_density,
            "mass_specific_dissipation_m2_s3": specific}
