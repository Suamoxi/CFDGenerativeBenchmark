"""B4.2: local Favre-filtered moments, stress and distinct EOS pressures."""

from math import prod

import numpy as np

from ..operators.filtering import PeriodicSpatialFilter


_PROTOCOL = "filtered_favre_si_v1"
FIELD_UNITS = {
    "rho_bar": "kg/m^3", "momentum_bar": "kg/(m^2*s)",
    "velocity_favre": "m/s", "velocity_bar": "m/s",
    "density_velocity_covariance": "kg/(m^2*s)", "tau": "Pa",
    **{f"kinetic_{name}": "J/m^3" for name in ("filtered", "resolved", "sgs", "closure_error")},
    "shifted_kinetic_closure_error": "J/m^3", "rhoE_bar": "J/m^3",
    "pressure_fine": "Pa", "pressure_bar": "Pa", "pressure_resolved": "Pa",
    "pressure_commutator": "Pa", "temperature_resolved": "K",
}


def _array(value, shape, name):
    raw = np.asarray(value)
    if raw.dtype.kind not in "fiu" or raw.shape != shape:
        raise ValueError(f"{name} must be a co-located real array of shape {shape}")
    x = np.asarray(raw, dtype=np.float64)
    if not np.isfinite(x).all():
        raise ValueError(f"{name} must be finite on the complete support")
    return x


def filtered_favre_moments(density, momentum, filter_op):
    """Local SI arrays on the same unique periodic grid (no EOS required).

    Form a density-weighted covariance using moments shifted by one constant
    velocity. This is algebraically the raw second-moment SGS stress but avoids
    subtracting two bulk kinetic-energy-scale terms in a moving frame.
    """
    if not isinstance(filter_op, PeriodicSpatialFilter):
        raise ValueError("qualified positive PeriodicSpatialFilter required")
    g = filter_op
    return _positive_favre_moments(density, momentum, g, g.shape, g.shape,
                                   identity=all(w[0] == 1. for w in g.axis_weights))


def _positive_favre_moments(density, momentum, g, source_shape, target_shape, *, identity):
    """Shared moment algebra for qualified positive linear volume operators."""
    rho = _array(density, source_shape, "density")
    m = _array(momentum, (*source_shape, 3), "momentum")
    if np.any(rho <= 0):
        raise ValueError("Favre filtering requires positive density")
    with np.errstate(over="ignore", invalid="ignore", divide="ignore", under="ignore"):
        r = g(rho)
        if np.any(r <= 0):
            raise ValueError("nonrepresentable positive filtered density")
        mb = g(m)
        u = _array(m/rho[..., None], m.shape, "velocity")
        uf = mb/r[..., None]
        if identity:
            # The implemented operator is exactly the identity: covariance is
            # analytically zero, not a difference of rounded raw moments.
            k = _array(np.einsum("...i,...i->...", .5*m, u), target_shape, "kinetic energy")
            return dict(rho_bar=r, momentum_bar=mb, velocity_favre=uf, velocity_bar=u,
                        density_velocity_covariance=np.zeros_like(m),
                        tau=np.zeros((*target_shape, 3, 3)), kinetic_filtered=k, kinetic_resolved=k.copy(),
                        kinetic_sgs=np.zeros(target_shape), kinetic_closure_error=np.zeros(target_shape),
                        shifted_kinetic_closure_error=np.zeros(target_shape))
        anchor = u[0, 0, 0].copy()
        v = u-anchor
        vb = g(v)
        mv = rho[..., None]*v
        mvb = g(mv)
        vf = mvb/r[..., None]
        slip = mvb-r[..., None]*vb
        ub = anchor+vb
        tau = np.empty((*target_shape, 3, 3), dtype=np.float64)
        for i in range(3):
            for j in range(i, 3):
                value = g(mv[..., i]*v[..., j])-mvb[..., i]*vf[..., j]
                tau[..., i, j] = tau[..., j, i] = value
        # Independent unshifted kinetic-energy partition; retain roundoff.
        kb = g(np.einsum("...i,...i->...", .5*m, u))
        kr = np.einsum("...i,...i->...", .5*mb, uf)
        ks = .5*tau[..., 0, 0]+.5*tau[..., 1, 1]+.5*tau[..., 2, 2]
        # The same partition in the shifted frame is more sensitive at high bulk speed.
        shifted_error = (g(np.einsum("...i,...i->...", .5*mv, v))
                         -np.einsum("...i,...i->...", .5*mvb, vf))-ks
        error = (kb-kr)-ks
    fields = dict(rho_bar=r, momentum_bar=mb, velocity_favre=uf, velocity_bar=ub,
                  density_velocity_covariance=slip, tau=tau, kinetic_filtered=kb,
                  kinetic_resolved=kr, kinetic_sgs=ks, kinetic_closure_error=error,
                  shifted_kinetic_closure_error=shifted_error)
    for name, value in fields.items():
        if not np.isfinite(value).all():
            raise ValueError(f"nonrepresentable filtered moment: {name}")
    return fields


def _kinematic_report(fields, g):
    # Uniform physical quadrature is qualified by the same-grid operator/caller.
    volume = prod(g.shape)*prod(g.spacing)
    if not np.isfinite(volume) or volume <= 0:
        raise ValueError("nonrepresentable physical volume")
    energy = {k: float(np.mean(fields[f"kinetic_{k}"])) for k in ("filtered", "resolved", "sgs")}
    integrated = {k: v*volume for k, v in energy.items()}
    checks = {f"max_abs_{name}_J_m3": float(np.max(np.abs(fields[name]))) for name in (
        "kinetic_closure_error", "shifted_kinetic_closure_error")}
    # Keep raw numerical negativity rather than clipping or imposing a universal tolerance.
    tau = fields["tau"].reshape(-1, 3, 3)
    minimum, negative = np.inf, 0
    for start in range(0, len(tau), 65536):
        try:
            eig = np.linalg.eigvalsh(tau[start:start+65536])[..., 0]
        except np.linalg.LinAlgError as exc:
            raise ValueError("stress eigenvalue evaluation failed") from exc
        if not np.isfinite(eig).all():
            raise ValueError("nonrepresentable stress eigenvalues")
        minimum = min(minimum, float(eig.min()))
        negative += int(np.count_nonzero(eig < 0))
    if not np.isfinite([*energy.values(), *integrated.values()]).all():
        raise ValueError("nonrepresentable kinetic-energy reduction")
    return dict(status="ok", point_count=len(tau), physical_volume_m3=volume,
                mean_kinetic_energy_J_m3=energy, integrated_kinetic_energy_J=integrated,
                minimum_stress_eigenvalue_Pa=minimum,
                raw_negative_eigenvalue_fraction=negative/len(tau),
                raw_negative_sgs_energy_fraction=float(np.mean(fields["kinetic_sgs"] < 0)),
                **checks)


def snapshot_filtered_favre_moments(snapshot, grid, *, policy, width_m, kind="top_hat"):
    """Return local Cartesian arrays in 'fields' and a compact JSON-safe 'report'.

    Kinematics is independent of total energy/EOS. Filtered fine pressure and
    EOS of the filtered state are evaluated independently. Invalid EOS values
    remain in the returned arrays; no invalid fine pressure is filtered.
    """
    g = PeriodicSpatialFilter(grid.shape, grid.spacing, width_m=width_m, kind=kind)
    return _snapshot_filtered_favre(snapshot, grid, policy=policy, g=g)


def _snapshot_filtered_favre(snapshot, grid, *, policy, g, fine_eos=None):
    """Internal shared path; fine_eos, if supplied, belongs to this unique snapshot."""
    from ..contracts import CONSERVATIVE_UNITS, Field, Mesh, Snapshot
    from .multiscale import _audit_endpoint, _scalar_grid, _validate_mesh
    from .thermodynamics import EOS_MODEL, _thermodynamic_report, reconstruct_thermodynamics

    _validate_mesh(snapshot, grid, policy)
    audit = {} if policy == "keep" else None
    if audit is not None:
        for name in CONSERVATIVE_UNITS:
            f = snapshot.fields.get(name)
            if f is not None and f.support == "node":
                audit[name] = _audit_endpoint(grid, f.values)
    unavailable = lambda reason: dict(status="unavailable", reason=str(reason))
    fields = {}
    report = dict(protocol=_PROTOCOL, sample_id=snapshot.sample_id, case_id=snapshot.case.case_id,
                  mesh_id=snapshot.mesh.mesh_id, endpoint_policy=policy, endpoint_audit=audit,
                  filter=dict(kind=g.kind, width_m=g.width_m, shape=list(g.shape), spacing_m=list(g.spacing),
                              width_over_spacing=[g.width_m/h for h in g.spacing]),
                  support="qualified_unique_periodic_uniform_volume", field_units=dict(FIELD_UNITS))
    for name in ("kinematics", "filtered_energy", "fine_thermodynamics", "filtered_thermodynamics",
                 "filtered_pressure", "pressure_commutator"):
        report[name] = unavailable("filtered kinematic prerequisites unavailable")
    try:
        rho = _scalar_grid(snapshot, grid, policy, "rho", audit)[0]
        m = np.stack([_scalar_grid(snapshot, grid, policy, name, audit)[0]
                      for name in ("rhou", "rhov", "rhow")], axis=-1)
        fields = filtered_favre_moments(rho, m, g)
        report["kinematics"] = _kinematic_report(fields, g)
    except ValueError as exc:
        report["kinematics"] = unavailable(exc)
        return dict(report=report, fields={})

    try:
        fields["rhoE_bar"] = g(_scalar_grid(snapshot, grid, policy, "rhoE", audit)[0])
        report["filtered_energy"] = dict(status="ok")
    except ValueError as exc:
        report["filtered_energy"] = unavailable(exc)

    # Build lightweight unique nodal snapshots; no coarse mesh or connectivity allocation.
    mesh = (Mesh(f"{snapshot.mesh.mesh_id}:b4_unique", grid.native_mesh.coordinates[grid.retained],
                 node_weights=np.full(len(grid.retained), grid.cell_volume),
                 periodic_lengths=grid.native_mesh.periodic_lengths) if policy == "keep" else snapshot.mesh)
    original = {name: Field(grid.unique_values(f.values, require_matching_endpoints=False)
                            if policy == "keep" else f.values, f.unit, "node")
                for name, f in snapshot.fields.items() if name in CONSERVATIVE_UNITS and f.support == "node"}
    fine = Snapshot(snapshot.sample_id, mesh, snapshot.case, original, snapshot.provenance)
    coarse_arrays = dict(rho=fields["rho_bar"], **{name: fields["momentum_bar"][..., j]
                         for j, name in enumerate(("rhou", "rhov", "rhow"))})
    if "rhoE_bar" in fields:
        coarse_arrays["rhoE"] = fields["rhoE_bar"]
    filtered = Snapshot(snapshot.sample_id, mesh, snapshot.case, {
        name: Field(value.reshape(-1)[grid.unique_linear], CONSERVATIVE_UNITS[name], "node")
        for name, value in coarse_arrays.items()}, snapshot.provenance)

    def eos(s, key):
        try:
            reconstructed = reconstruct_thermodynamics(s)
        except ValueError as exc:
            report[key] = unavailable(exc)
            return None
        report[key] = _thermodynamic_report(s, fields=reconstructed)
        return reconstructed

    if fine_eos is None:
        source = eos(fine, "fine_thermodynamics")
    else:
        source, report["fine_thermodynamics"] = fine_eos
    resolved = eos(filtered, "filtered_thermodynamics")
    if resolved is not None:
        for name, output in (("pressure_eos", "pressure_resolved"), ("temperature_eos", "temperature_resolved")):
            fields[output] = grid.to_grid(resolved[name].values, support="unique")
    report["filtered_pressure"] = unavailable("finite positive fine EOS pressure required")
    if source is not None:
        p = grid.to_grid(source["pressure_eos"].values, support="unique")
        fields["pressure_fine"] = p
        if np.isfinite(p).all() and np.all(p > 0):
            try:
                pb = g(p)
                if np.any(pb <= 0):
                    raise ValueError("nonrepresentable positive filtered pressure")
                fields["pressure_bar"] = pb
                report["filtered_pressure"] = dict(status="ok")
            except ValueError as exc:
                report["filtered_pressure"] = unavailable(exc)
    report["pressure_commutator"] = unavailable("both filtered fine pressure and positive filtered-state EOS pressure required")
    pr = fields.get("pressure_resolved")
    if "pressure_bar" in fields and pr is not None and np.isfinite(pr).all() and np.all(pr > 0):
        dp = fields["pressure_bar"]-pr
        fields["pressure_commutator"] = dp
        # This identity is a check, never a means to infer the stress or pressure.
        check = None
        if snapshot.case.eos == EOS_MODEL:
            with np.errstate(over="ignore", invalid="ignore"):
                error = dp+(snapshot.case.eos_parameters["gamma"]-1)*fields["kinetic_sgs"]
            if np.isfinite(error).all():
                check = float(np.max(np.abs(error)))
        report["pressure_commutator"] = dict(status="ok", mean_Pa=float(np.mean(dp)),
                                            constant_gamma_identity_max_abs_Pa=check)
        if not np.isfinite(report["pressure_commutator"]["mean_Pa"]):
            report["pressure_commutator"] = unavailable("nonrepresentable pressure commutator mean")
    return dict(report=report, fields=fields)
