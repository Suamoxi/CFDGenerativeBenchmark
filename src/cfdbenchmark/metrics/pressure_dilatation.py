"""B3.2: signed pressure-dilatation on co-located physical support."""

import numpy as np

from .statistics import _finite, _sample, weighted_covariance, weighted_moments


_PROTOCOL = "pressure_dilatation_si_v1"


def _pressure_inputs(pressure, divergence):
    p, theta = np.asarray(pressure), np.asarray(divergence)
    if p.dtype.kind not in "fiu" or theta.dtype.kind not in "fiu":
        raise ValueError("pressure and divergence must be real numeric")
    p, theta = p.astype(np.float64, copy=False), theta.astype(np.float64, copy=False)
    if (p.ndim < 1 or not p.size or p.shape != theta.shape or not np.isfinite(p).all()
            or not np.isfinite(theta).all() or np.any(p <= 0)):
        raise ValueError("expected co-located finite positive pressure and finite divergence")
    return p, theta


def _product(p, theta):
    with np.errstate(over="ignore", invalid="ignore", under="ignore"):
        return _finite(p*theta)


def pressure_dilatation(pressure, divergence):
    """Return p*div(u) in W/m^3; positive is a kinetic-energy source."""
    return _product(*_pressure_inputs(pressure, divergence))


def pressure_dilatation_statistics(pressure, divergence, *, volume_weights):
    """Full-support statistics with explicit positive 3D volume weights in m^3.

    All local conversion values are signed. Positive pressure is required;
    invalid states are not masked. The weights must have the field shape.
    """
    p, theta = _pressure_inputs(pressure, divergence)
    return _summarize_pressure_dilatation(p, theta, _product(p, theta), volume_weights)


def _summarize_pressure_dilatation(p, theta, local, volume_weights):
    """Summarize already validated co-located fields from the same snapshot."""
    local = local.ravel()
    weights = np.asarray(volume_weights)
    if weights.shape != p.shape:
        raise ValueError("volume weights must match the co-located fields")
    _, w = _sample(local, weights.ravel())
    if np.any(w <= 0):
        raise ValueError("nonrepresentable normalized volume weights")
    volume = float(np.asarray(weights, dtype=np.float64).sum())
    moments = weighted_moments(local, weights.ravel())
    coupling = weighted_covariance(np.column_stack((p.ravel(), theta.ravel())), weights.ravel())
    with np.errstate(over="ignore", invalid="ignore", divide="ignore", under="ignore"):
        net = moments["mean"]
        expansion = float(w @ np.maximum(local, 0.))
        compression = float(w @ np.minimum(local, 0.))
        absolute = expansion-compression
        rates = dict(net=net, expansion=expansion, compression=compression,
                     mean_absolute=absolute, sign_split_closure_error=net-(expansion+compression))
        integrated = {name: float(volume*value) for name, value in rates.items()}
        p_mean, theta_mean = coupling["mean"]
        covariance = coupling["covariance"][0][1]
        mean_product = p_mean*theta_mean
        decomposition_error = (net-mean_product)-covariance
        rms = float(np.hypot(net, moments["std"]))
        ratio = net/absolute if absolute > 0 else None
    _finite([*rates.values(), *integrated.values(), mean_product, decomposition_error, rms,
             ratio if ratio is not None else 0.])
    return dict(protocol=_PROTOCOL, sign_convention="positive_kinetic_energy_source",
                unit="W/m^3", point_count=local.size, physical_volume_m3=volume,
                moments=moments, rms_W_m3=rms, mean_conversion_W_m3=rates,
                integrated_conversion_W=integrated, net_over_absolute=ratio,
                volume_fractions=dict(expansion=float(w[local > 0].sum()),
                    compression=float(w[local < 0].sum()), zero=float(w[local == 0].sum())),
                mean_pressure_Pa=p_mean, mean_divergence_s_minus_1=theta_mean,
                pressure_divergence_covariance_W_m3=covariance,
                pressure_divergence_correlation=coupling["correlation"][0][1],
                product_of_means_W_m3=mean_product,
                mean_decomposition_closure_error_W_m3=decomposition_error)


def snapshot_pressure_dilatation(snapshot, grid, *, policy):
    """Evaluate on the qualified unique periodic grid using declared EOS pressure.

    Retain the raw native endpoint audit separately. No auxiliary pressure or
    velocity is substituted, and no invalid unique point is omitted.
    """
    from ..contracts import CONSERVATIVE_UNITS
    from ..operators import periodic_divcurl
    from .multiscale import _audit_endpoint, _scalar_grid, _validate_mesh
    from .thermodynamics import _eos_metadata, reconstruct_thermodynamics

    _validate_mesh(snapshot, grid, policy)
    audit = {} if policy == "keep" else None
    report = dict(protocol=_PROTOCOL, sample_id=snapshot.sample_id, case_id=snapshot.case.case_id,
                  mesh_id=snapshot.mesh.mesh_id, endpoint_policy=policy, endpoint_audit=audit,
                  shape=list(grid.shape), spacing_m=list(grid.spacing), derivative="centered_periodic_order2",
                  pressure_source="reconstructed_eos", eos=snapshot.case.eos,
                  eos_parameters=dict(snapshot.case.eos_parameters),
                  eos_provenance=snapshot.case.metadata.get("eos_provenance"), **_eos_metadata(snapshot.case))
    if audit is not None:
        for name in CONSERVATIVE_UNITS:
            field = snapshot.fields.get(name)
            if field is not None and field.support == "node" and field.values.ndim == 1:
                audit[name] = _audit_endpoint(grid, field.values)
    try:
        velocity = np.empty((*grid.shape, 3), dtype=np.float64)
        for i, name in enumerate("uvw"):
            velocity[..., i] = _scalar_grid(snapshot, grid, policy, name, audit)[0]
        theta = periodic_divcurl(velocity, grid.spacing)[0]
        pressure = reconstruct_thermodynamics(snapshot)["pressure_eos"]
        if pressure.support != "node" or pressure.unit != "Pa" or pressure.values.ndim != 1:
            raise ValueError("pressure-dilatation requires scalar EOS pressure in Pa on nodal support")
        values = pressure.values
        if policy == "keep":
            values = grid.unique_values(values, require_matching_endpoints=False)
        p = grid.to_grid(values, support="unique")
        result = pressure_dilatation_statistics(p, theta, volume_weights=np.full(grid.shape, grid.cell_volume))
    except ValueError as exc:
        return dict(report, status="unavailable", reason=str(exc))
    return {**report, "status": "ok", **result}
