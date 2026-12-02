"""B2.2b: volumetric Favre fluctuation energy spectra on periodic grids."""

import numpy as np

from ..contracts import Snapshot
from ..operators import PeriodicCartesianGrid
from .multiscale import (
    _audit_endpoint, _check_finite, _real_array, _scalar_grid, _shells,
    _spectrum, _validate_mesh,
)
from .statistics import weighted_covariance


_PROTOCOL = "favre_energy_spectrum_si_v1"


def _favre_spectrum(density, velocity, shells):
    rho, u = _real_array(density), _real_array(velocity)
    if rho.shape != shells.shape or u.shape != (*shells.shape, 3):
        raise ValueError("expected density and three-component velocity on the same 3D grid")
    if np.any(rho <= 0):
        raise ValueError("Favre spectrum requires strictly positive density")
    with np.errstate(over="ignore", invalid="ignore", divide="ignore", under="ignore"):
        density_sum = rho.sum()
        if not np.isfinite(density_sum) or density_sum <= 0 or np.any(rho/density_sum <= 0):
            raise ValueError("positive finite normalized mass measure required")
        mean_density = float(density_sum/rho.size)
        if mean_density <= 0:
            raise ValueError("nonrepresentable positive mean density")
        moments = weighted_covariance(u.reshape(-1, 3), rho.ravel())
        mean = np.asarray(moments["mean"])
        kf = float(np.sum(.5*np.diag(moments["covariance"])))
        direct = mean_density*kf
        q = np.sqrt(rho)[..., None]*(u-mean)
    _check_finite(kf, direct, q)
    # The transformed field need not have zero volume mean. Do NOT recenter it.
    result = _spectrum(q, shells, velocity=True, subtract_mean=False)
    error = result["accounting"]["fourier_total"]-direct
    relative = error/direct if direct > 0 else None
    _check_finite(error, relative if relative is not None else 0.)
    return dict(protocol=_PROTOCOL, field_definition="sqrt(rho)*(u-u_tilde)",
                field_unit="kg^(1/2)/(m^(1/2)*s)", energy_unit="J/m^3", density_unit="J/m^2",
                shape=list(shells.shape), spacing_m=list(shells.spacing),
                mean_density_kg_m3=mean_density, favre_mean_velocity_m_per_s=mean.tolist(),
                favre_tke_m2_s2=kf, direct_fluctuation_energy_J_m3=direct,
                favre_closure_error_J_m3=error, relative_favre_closure_error=relative, **result)


def favre_energy_spectrum(density, velocity, spacing, *, num_k_bins=32):
    """Spectrum of sqrt(rho)*(u-u_tilde) on a uniform periodic 3D array.

    Inputs are SI density [nx,ny,nz] and velocity [nx,ny,nz,3] on unique
    nodes with equal physical measure. The caller qualifies that geometry.
    Shell powers and all energy accounting are volumetric, not mass-specific.
    """
    return _favre_spectrum(density, velocity, _shells(np.shape(density), spacing, num_k_bins))


def snapshot_favre_energy_spectrum(snapshot: Snapshot, grid: PeriodicCartesianGrid, *,
                                   policy, num_k_bins=32):
    """Use the qualified unique periodic view, retaining a separate raw endpoint audit."""
    return _snapshot_favre_energy_spectrum(snapshot, grid, policy,
                                           _shells(grid.shape, grid.spacing, num_k_bins))


def _snapshot_favre_energy_spectrum(snapshot, grid, policy, shells):
    """Reuse the already resolved shell geometry during integrated evaluation."""
    _validate_mesh(snapshot, grid, policy)
    audit = {} if policy == "keep" else None
    report = dict(protocol=_PROTOCOL, sample_id=snapshot.sample_id, case_id=snapshot.case.case_id,
                  mesh_id=snapshot.mesh.mesh_id, endpoint_policy=policy, endpoint_audit=audit)
    if audit is not None:
        for name in ("rho", "rhou", "rhov", "rhow"):
            field = snapshot.fields.get(name)
            if field is not None and field.support == "node" and field.values.ndim == 1:
                audit[name] = _audit_endpoint(grid, field.values)
    try:
        rho = _scalar_grid(snapshot, grid, policy, "rho", audit)[0]
        u = np.empty((*grid.shape, 3), dtype=np.float64)
        for i, name in enumerate(("u", "v", "w")):
            u[..., i] = _scalar_grid(snapshot, grid, policy, name, audit)[0]
        result = _favre_spectrum(rho, u, shells)
    except ValueError as exc:
        return dict(report, status="unavailable", reason=str(exc))
    return {**report, "status": "ok", **result}
