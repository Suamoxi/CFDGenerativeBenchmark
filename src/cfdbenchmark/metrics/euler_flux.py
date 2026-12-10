"""Physical Euler flux correction on qualified periodic volume restrictions."""

import numpy as np

from ..operators.restriction import PeriodicBlockRestriction
from ..operators.dual_volume import PeriodicDualVolumeRestriction
from .filtered_favre import _array, _positive_favre_moments


FLUX_CHANNELS = ("rho", "rhou", "rhov", "rhow", "rhoE")
FLUX_UNITS = ("kg/(m^2*s)", "Pa", "Pa", "Pa", "W/m^2")


def _state_pressure(state, pressure):
    raw = np.asarray(state)
    if raw.ndim < 1 or raw.shape[-1] != 5 or not raw.size:
        raise ValueError("conservative state requires trailing five channels")
    u = _array(raw, raw.shape, "conservative state")
    p = _array(pressure, u.shape[:-1], "pressure")
    if np.any(u[..., 0] <= 0) or np.any(p <= 0):
        raise ValueError("Euler flux requires positive density and pressure")
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        velocity = _array(u[..., 1:4]/u[..., :1], (*u.shape[:-1], 3), "velocity")
    return u, p, velocity


def _direction(u, p, velocity, j):
    f = np.empty_like(u)
    with np.errstate(over="ignore", invalid="ignore"):
        f[..., 0] = u[..., 1+j]
        f[..., 1:4] = u[..., 1:4]*velocity[..., j, None]
        f[..., 1+j] += p
        f[..., 4] = (u[..., 4]+p)*velocity[..., j]
    return _array(f, u.shape, "Euler flux")


def euler_flux(state, pressure):
    """Physical inviscid flux, shape (..., direction j, conservative channel).

    Pressure must be explicitly supplied from the state-consistent EOS; this
    array API cannot verify provenance. No default gamma or energy datum.
    """
    u, p, v = _state_pressure(state, pressure)
    return np.stack([_direction(u, p, v, j) for j in range(3)], axis=-2)


def restricted_favre_moments(density, momentum, restriction):
    """Reuse B4.2 centered covariance on qualified coarse dual volumes."""
    if not isinstance(restriction, (PeriodicBlockRestriction, PeriodicDualVolumeRestriction)):
        raise ValueError("qualified positive periodic volume restriction required")
    q = restriction
    identity = q.factors == (1, 1, 1) if isinstance(q, PeriodicBlockRestriction) else q.is_identity
    return _positive_favre_moments(density, momentum, q, q.shape, q.coarse_shape,
                                   identity=identity)


def _restricted_flux(state, pressure, q):
    u, p, v = _state_pressure(state, pressure)
    # Stream directions; avoid a full fine-grid (...,3,5) allocation.
    f = np.empty((*q.coarse_shape, 3, 5), dtype=np.float64)
    for j in range(3):
        f[..., j, :] = q(_direction(u, p, v, j))
    return f


def _assemble_correction(restricted_flux, coarse_flux, tau, pressure_commutator):
    with np.errstate(over="ignore", invalid="ignore"):
        correction = restricted_flux-coarse_flux
        # First index of Euler flux is direction, second is conserved momentum.
        split = np.swapaxes(tau, -1, -2)+pressure_commutator[..., None, None]*np.eye(3)
        error = correction[..., :, 1:4]-split
    return dict(flux_correction=_array(correction, coarse_flux.shape, "Euler flux correction"),
                momentum_split_error=_array(error, tau.shape, "momentum flux split residual"))


def restricted_euler_flux_correction(state, restriction, *, pressure_fine, pressure_coarse):
    """Q(F(U))-F(Q(U)); pressure_coarse must be EOS pressure of Q(U), not Q(p).

    Return local coarse fields, including independently evaluated momentum
    split residual. Pressure arguments are strict finite positive SI arrays.
    """
    if not isinstance(restriction, (PeriodicBlockRestriction, PeriodicDualVolumeRestriction)):
        raise ValueError("qualified positive periodic volume restriction required")
    q = restriction
    u = _array(state, (*q.shape, 5), "conservative state")
    pc = _array(pressure_coarse, q.coarse_shape, "coarse EOS pressure")
    uc = q(u)
    moments = restricted_favre_moments(u[..., 0], u[..., 1:4], q)
    pf = _array(pressure_fine, q.shape, "fine EOS pressure")
    f = _restricted_flux(u, pf, q)
    fc = euler_flux(uc, pc)
    pb = q(pf)
    dp = pb-pc
    return {**moments, "coarse_state": uc, "pressure_bar": pb, "pressure_resolved": pc,
            "pressure_commutator": dp, "restricted_fine_flux": f, "coarse_flux": fc,
            **_assemble_correction(f, fc, moments["tau"], dp)}


def flux_correction_statistics(correction, restriction):
    """Uniform coarse-volume reductions; never mix different physical units."""
    if not isinstance(restriction, (PeriodicBlockRestriction, PeriodicDualVolumeRestriction)):
        raise ValueError("qualified positive periodic volume restriction required")
    x = _array(correction, (*restriction.coarse_shape, 3, 5), "Euler flux correction")
    groups = {}
    for name, sl, unit in (("mass", slice(0,1), FLUX_UNITS[0]),
                           ("momentum", slice(1,4), FLUX_UNITS[1]),
                           ("total_energy", slice(4,5), FLUX_UNITS[4])):
        a = x[..., sl]
        scale = float(np.max(np.abs(a)))
        # RMS per component, then all spatial points/components in this unit group.
        normalized = a/scale if scale else a
        mean = scale*np.mean(normalized, axis=(0,1,2))
        component_rms = scale*np.sqrt(np.mean(normalized**2, axis=(0,1,2)))
        rms = scale*np.sqrt(np.mean(normalized**2))
        if not np.isfinite([rms, *mean.ravel(), *component_rms.ravel()]).all():
            raise ValueError("nonrepresentable flux statistics")
        groups[name] = dict(unit=unit, rms=float(rms), max_abs=scale,
                            mean_by_direction_channel=mean.tolist(), rms_by_direction_channel=component_rms.tolist())
    return dict(physical_volume_m3=restriction.volume, coarse_point_count=int(np.prod(restriction.coarse_shape)),
                groups=groups)


def snapshot_restricted_euler_flux(snapshot, grid, *, policy, factors, target_grid=None):
    """Conservative restriction and physical Euler flux with the declared B2 EOS.

    A supplied target grid must match the derived aggregate centers. Returned
    local arrays and coarse_snapshot use canonical Cartesian order, not the
    target exporter's storage order. Only report is intended for strict JSON.
    """
    from ..operators.cartesian import PeriodicCartesianGrid
    from .multiscale import _validate_mesh

    _validate_mesh(snapshot, grid, policy)
    q = PeriodicBlockRestriction.from_grid(grid, factors=factors)
    if target_grid is not None:
        if not isinstance(target_grid, PeriodicCartesianGrid):
            raise ValueError("qualified target PeriodicCartesianGrid required")
        q.require_target(target_grid.shape, target_grid.spacing, target_grid.native_mesh.coordinates.min(axis=0))
    return _snapshot_volume_euler_flux(snapshot, grid, policy=policy, q=q, target_grid=target_grid,
                                       label="nested", protocol="nested_euler_flux_si_v1")


def snapshot_projected_euler_flux(snapshot, grid, *, policy, target_grid):
    """Direct conservative projection onto a separately qualified target lattice.

    No explicit additional filter, interpolation, prolongation or nesting is
    assumed. Local fields and the canonical coarse snapshot use Cartesian C order.
    """
    from .multiscale import _validate_mesh

    _validate_mesh(snapshot, grid, policy)
    q = PeriodicDualVolumeRestriction.from_grids(grid, target_grid)
    return _snapshot_volume_euler_flux(snapshot, grid, policy=policy, q=q, target_grid=target_grid,
                                       label="dual_volume", protocol="direct_dual_volume_euler_flux_si_v1")


def _snapshot_volume_euler_flux(snapshot, grid, *, policy, q, target_grid, label, protocol):
    """Shared conservative and EOS diagnostics after operator qualification."""
    from ..contracts import CONSERVATIVE_UNITS, Field, Mesh, Snapshot
    from .filtered_favre import FIELD_UNITS, _kinematic_report
    from .multiscale import _audit_endpoint, _scalar_grid
    from .thermodynamics import EOS_MODEL, _thermodynamic_report, reconstruct_thermodynamics

    audit = {} if policy == "keep" else None
    if audit is not None:
        for name in CONSERVATIVE_UNITS:
            f = snapshot.fields.get(name)
            if f is not None and f.support == "node":
                audit[name] = _audit_endpoint(grid, f.values)
    unavailable = lambda reason: dict(status="unavailable", reason=str(reason))
    report = dict(protocol=protocol, sample_id=snapshot.sample_id,
                  case_id=snapshot.case.case_id, mesh_id=snapshot.mesh.mesh_id, endpoint_policy=policy,
                  endpoint_audit=audit, restriction=q.metadata(), target_mesh_id=(target_grid.native_mesh.mesh_id
                  if target_grid is not None else None), output_order="Cartesian_C", flux_channels=list(FLUX_CHANNELS),
                  flux_units=list(FLUX_UNITS), flux_axes=["direction", "conservative_channel"],
                  field_units={**FIELD_UNITS, "coarse_state":list(CONSERVATIVE_UNITS.values()),
                      **{name:list(FLUX_UNITS) for name in ("restricted_fine_flux", "coarse_flux", "flux_correction")},
                      "momentum_split_error":"Pa"})
    for name in ("kinematics", "filtered_energy", "fine_thermodynamics", "coarse_thermodynamics",
                 "filtered_pressure", "pressure_commutator", "fine_flux", "coarse_flux", "correction"):
        report[name] = unavailable("prerequisites unavailable")
    try:
        rho = _scalar_grid(snapshot, grid, policy, "rho", audit)[0]
        momentum = np.stack([_scalar_grid(snapshot, grid, policy, name, audit)[0]
                             for name in FLUX_CHANNELS[1:4]], axis=-1)
        fields = restricted_favre_moments(rho, momentum, q)
        report["kinematics"] = _kinematic_report(fields, q)
    except ValueError as exc:
        report["kinematics"] = unavailable(exc)
        return dict(report=report, fields={}, coarse_snapshot=None)
    fine = dict(rho=rho, **{name:momentum[..., i] for i,name in enumerate(FLUX_CHANNELS[1:4])})
    coarse = dict(rho=fields["rho_bar"], **{name:fields["momentum_bar"][..., i]
                  for i,name in enumerate(FLUX_CHANNELS[1:4])})
    try:
        field = snapshot.fields.get("rhoE")
        if field is None or field.support != "node":
            raise ValueError("missing scalar node field rhoE")
        values = (grid.unique_values(field.values, require_matching_endpoints=False)
                  if policy == "keep" else field.values)
        energy = grid.to_grid(values, support="unique")
        # Preserve the invalid original energy for the fine EOS audit even if
        # the conservative restriction cannot be evaluated.
        fine["rhoE"] = energy
        fields["rhoE_bar"] = q(energy)
        coarse["rhoE"] = fields["rhoE_bar"]
        report["filtered_energy"] = dict(status="ok")
    except ValueError as exc:
        report["filtered_energy"] = unavailable(exc)

    def canonical(arrays, is_coarse):
        x = q.coordinates(coarse=is_coarse)
        mesh = Mesh(f"{snapshot.mesh.mesh_id}:{label}_{'coarse' if is_coarse else 'fine'}", x,
                    node_weights=np.full(len(x), q.coarse_cell_volume if is_coarse else q.fine_cell_volume),
                    periodic_lengths=q.lengths)
        return Snapshot(snapshot.sample_id, mesh, snapshot.case, {
            name:Field(value.ravel(), CONSERVATIVE_UNITS[name], "node") for name,value in arrays.items()},
            {**snapshot.provenance, f"{label}_restriction":q.metadata()})

    fine_snapshot, coarse_snapshot = canonical(fine, False), canonical(coarse, True)
    if "rhoE" in coarse:
        fields["coarse_state"] = np.stack([coarse[name] for name in FLUX_CHANNELS], axis=-1)
    units = ("kg", "kg*m/s", "kg*m/s", "kg*m/s", "J")
    report["conservative_integrals"] = {}
    for name, unit in zip(FLUX_CHANNELS, units, strict=True):
        entry = dict(unit=unit, fine=None, coarse=None, closure_error=None)
        if name in coarse:
            with np.errstate(over="ignore", invalid="ignore"):
                a = float(q.volume*np.mean(fine[name], dtype=np.float64))
                b = float(q.volume*np.mean(coarse[name], dtype=np.float64))
                error = b-a
            if np.isfinite([a,b,error]).all():
                entry.update(fine=a, coarse=b, closure_error=error)
        report["conservative_integrals"][name] = entry

    def eos(s, key, shape):
        try:
            derived = reconstruct_thermodynamics(s)
        except ValueError as exc:
            report[key] = unavailable(exc)
            return None
        report[key] = _thermodynamic_report(s, fields=derived)
        return derived["pressure_eos"].values.reshape(shape)

    pf = eos(fine_snapshot, "fine_thermodynamics", q.shape)
    pc = eos(coarse_snapshot, "coarse_thermodynamics", q.coarse_shape)
    if pf is not None:
        fields["pressure_fine"] = pf
        try:
            if not np.isfinite(pf).all() or np.any(pf <= 0):
                raise ValueError("positive finite fine EOS pressure required")
            pb = q(pf)
            if np.any(pb <= 0):
                raise ValueError("nonrepresentable positive restricted pressure")
            fields["pressure_bar"] = pb
            report["filtered_pressure"] = dict(status="ok")
        except ValueError as exc:
            report["filtered_pressure"] = unavailable(exc)
        try:
            u = np.stack([fine[name] for name in FLUX_CHANNELS], axis=-1)
            fields["restricted_fine_flux"] = _restricted_flux(u, pf, q)
            report["fine_flux"] = dict(status="ok")
        except ValueError as exc:
            report["fine_flux"] = unavailable(exc)
    if pc is not None:
        fields["pressure_resolved"] = pc
        try:
            fields["coarse_flux"] = euler_flux(fields["coarse_state"], pc)
            report["coarse_flux"] = dict(status="ok")
        except ValueError as exc:
            report["coarse_flux"] = unavailable(exc)
    if "pressure_bar" in fields and pc is not None and np.isfinite(pc).all() and np.all(pc > 0):
        dp = fields["pressure_bar"]-pc
        fields["pressure_commutator"] = dp
        check = None
        if snapshot.case.eos == EOS_MODEL:
            with np.errstate(over="ignore", invalid="ignore"):
                residual = dp+(snapshot.case.eos_parameters["gamma"]-1)*fields["kinetic_sgs"]
            if np.isfinite(residual).all():
                check = float(np.max(np.abs(residual)))
        report["pressure_commutator"] = dict(status="ok", constant_gamma_identity_max_abs_Pa=check)
    if (report["fine_flux"]["status"] == report["coarse_flux"]["status"] == "ok"
            and report["pressure_commutator"]["status"] == "ok"):
        try:
            result = _assemble_correction(fields["restricted_fine_flux"], fields["coarse_flux"], fields["tau"],
                                          fields["pressure_commutator"])
            statistics = flux_correction_statistics(result["flux_correction"], q)
            report["correction"] = dict(status="ok", **statistics,
                max_abs_mass_correction_kg_m2_s=float(np.max(np.abs(result["flux_correction"][...,0]))),
                max_abs_momentum_split_error_Pa=float(np.max(np.abs(result["momentum_split_error"]))))
            fields.update(result)
        except ValueError as exc:
            report["correction"] = unavailable(exc)
    return dict(report=report, fields=fields, coarse_snapshot=coarse_snapshot)
