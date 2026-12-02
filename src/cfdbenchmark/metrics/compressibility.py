"""B1.5: local gradient and Fourier velocity-coupling diagnostics in SI."""

from math import prod

import numpy as np

from ..contracts import Snapshot
from ..operators import PeriodicCartesianGrid
from ..operators.differential import _velocity_grid, periodic_divcurl
from .multiscale import _audit_endpoint, _check_finite, _scalar_grid, _shells, _validate_mesh
from .spectral_binning import resolve_spectral_binning

_PAIRS = ((0, 1, "xy"), (0, 2, "xz"), (1, 2, "yz"))


def _ratio(a, b):
    if b <= 0:
        return None
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        value = float(np.divide(a, b))
    return value if np.isfinite(value) else None


def _validate_trims(trims, shape):
    trims = tuple(trims)
    if (not trims or len(set(trims)) != len(trims) or any(
            type(t) is not int or t < 0 or 2*t >= min(shape) for t in trims)):
        raise ValueError("trims must be unique nonnegative integers leaving a nonempty core")
    return trims


def divcurl_statistics(velocity, spacing, *, trims=(0,), core_trim=None):
    """Centered-stencil gradient RMS and optional disjoint boundary-depth shells."""
    u, h = _velocity_grid(velocity, spacing, min_size=3)
    trims = _validate_trims(trims, u.shape[:3])
    if core_trim is not None and (type(core_trim) is not int or core_trim < 1
                                  or 2*core_trim >= min(u.shape[:3])):
        raise ValueError("core_trim must be positive and leave a nonempty core")
    div, curl = periodic_divcurl(u, h)
    with np.errstate(over="ignore", invalid="ignore"):
        d2, w2 = div**2, np.sum(curl**2, axis=-1)
    _check_finite(d2, w2)
    output = {}
    for t in trims:
        crop = (slice(t, -t if t else None),)*3
        d, w = float(d2[crop].mean()), float(w2[crop].mean())
        _check_finite(d, w, d+w)
        dr, wr = float(np.sqrt(d)), float(np.sqrt(w))
        output[str(t)] = dict(excluded_cells_per_face=t, remaining_nodes=int(d2[crop].size),
            mean_divergence_s_minus_1=float(div[crop].mean()),
            rms_divergence_s_minus_1=dr, rms_vorticity_s_minus_1=wr,
            enstrophy_s_minus_2=.5*w, divergence_to_vorticity_rms=_ratio(dr, wr),
            divergence_gradient_fraction=_ratio(d, d+w))
    localization = None
    if core_trim is not None:
        # Distance in index layers, not a physical wall distance.
        axes = [np.minimum(np.arange(n), n-1-np.arange(n)) for n in u.shape[:3]]
        depth = np.minimum(np.minimum(axes[0][:, None, None], axes[1][None, :, None]),
                           axes[2][None, None, :])
        layers = np.minimum(depth, core_trim).ravel()
        counts = np.bincount(layers, minlength=core_trim+1)
        ds = np.bincount(layers, weights=d2.ravel(), minlength=core_trim+1)
        ws = np.bincount(layers, weights=w2.ravel(), minlength=core_trim+1)
        dt, wt = float(ds.sum()), float(ws.sum())
        _check_finite(ds, ws, dt, wt)
        localization = {}
        for j, (n, d, w) in enumerate(zip(counts, ds, ws, strict=True)):
            label = str(j) if j < core_trim else f"{j}_plus"
            volume_fraction = float(n/d2.size)
            df = _ratio(d, dt)
            localization[label] = dict(point_count=int(n), voxel_fraction=volume_fraction,
                mean_divergence_squared_s_minus_2=float(d/n),
                mean_vorticity_squared_s_minus_2=float(w/n), divergence_energy_fraction=df,
                vorticity_energy_fraction=_ratio(w, wt),
                divergence_enrichment_over_uniform=_ratio(df, volume_fraction) if df is not None else None)
    return dict(operator="periodic_centered_second_order", trims=output,
                boundary_depth_shells=localization)


def velocity_wrap_statistics(velocity, spacing):
    """One-cell periodic wrap vs ordinary and face-adjacent interior increments.

    These are not differences between coincident stored endpoint planes.
    RMS averages over the component and spatial indices, in m/s.
    """
    u, _ = _velocity_grid(velocity, spacing, min_size=3)

    def rms(x):
        with np.errstate(over="ignore", invalid="ignore"):
            value = float(np.sqrt(np.mean(x**2)))
        _check_finite(value)
        return value

    rows = {}
    for axis, name in enumerate("xyz"):
        wrap = np.take(u, 0, axis=axis)-np.take(u, -1, axis=axis)
        interior = np.diff(u, axis=axis)
        lo, hi = np.take(interior, 0, axis=axis), np.take(interior, -1, axis=axis)
        wr, ir = rms(wrap), rms(interior)
        near = float(np.hypot(rms(lo), rms(hi))/np.sqrt(2.))
        normal_wrap, normal_interior = rms(wrap[..., axis]), rms(interior[..., axis])
        rows[name] = dict(periodic_one_cell_wrap_rms=wr, ordinary_one_cell_interior_rms=ir,
                          face_adjacent_one_cell_rms=near, wrap_over_interior=_ratio(wr, ir),
                          wrap_over_face_adjacent=_ratio(wr, near), normal_component=dict(
                              periodic_one_cell_wrap_rms=normal_wrap,
                              ordinary_one_cell_interior_rms=normal_interior,
                              wrap_over_interior=_ratio(normal_wrap, normal_interior)))
    return rows


def _fourier_velocity(velocity, spacing):
    u, h = _velocity_grid(velocity, spacing)
    with np.errstate(over="ignore", invalid="ignore"):
        centered = u - u.mean(axis=(0, 1, 2), keepdims=True)
        centered[..., np.all(u == u[0, 0, 0], axis=(0, 1, 2))] = 0.
        physical = .5*float(np.mean(np.sum(centered**2, axis=-1)))
        a = np.fft.fftn(centered, axes=(0, 1, 2), norm="ortho") / np.sqrt(prod(u.shape[:3]))
    _check_finite(a, physical)
    wave = []
    nyquist = np.zeros(u.shape[:3], dtype=bool)
    for axis, (n, dx) in enumerate(zip(u.shape[:3], h, strict=True)):
        shape = [1]*3
        shape[axis] = n
        wave.append((2*np.pi*np.fft.fftfreq(n, d=dx)).reshape(shape))
        if n % 2 == 0:
            plane = [slice(None)]*3
            plane[axis] = n//2
            nyquist[tuple(plane)] = True
    with np.errstate(over="ignore", invalid="ignore"):
        magnitude = np.sqrt(sum(k**2 for k in wave))
    _check_finite(magnitude)
    nonzero = magnitude > 0
    safe = np.where(nonzero, magnitude, 1.)
    directions = tuple(k/safe for k in wave)
    return a, directions, nonzero, nyquist, physical


def _project(a, directions):
    dot = sum(k*a[..., i] for i, k in enumerate(directions))
    total = .5*np.sum(np.abs(a)**2, axis=-1)
    longitudinal = .5*np.abs(dot)**2
    transverse = total-longitudinal
    if np.min(transverse) < -1e-10*float(np.max(total)):
        raise ValueError("negative transverse energy beyond roundoff")
    # Roundoff only; no source field or finite-amplitude modes are clipped.
    transverse = np.maximum(transverse, 0.)
    _check_finite(total, longitudinal, transverse)
    return dot, total, longitudinal, transverse


def _budget(total, longitudinal, transverse, mask):
    t, l, s = (float(x[mask].sum()) for x in (total, longitudinal, transverse))
    _check_finite(t, l, s)
    return dict(mode_count=int(mask.sum()), total=t, dilatational=l, solenoidal=s,
                dilatational_fraction=_ratio(l, t), energy_closure_error=t-l-s)


def helmholtz_covariance(velocity, spacing, *, num_k_bins=32):
    """Reynolds energy budgets on three explicit supports and shell covariance.

    Raw projections use the legacy signed FFT wave vectors. Only the support
    excluding all even-grid Nyquist planes is qualified for a real inverse.
    All energies are specific velocity fluctuation energies, not Favre TKE.
    """
    u, h = _velocity_grid(velocity, spacing)
    shells = _shells(u.shape[:3], h, num_k_bins)
    num_k_bins = len(shells.counts)
    a, directions, nonzero, nyquist, physical = _fourier_velocity(u, h)
    _, total, longitudinal, transverse = _project(a, directions)
    sphere = shells.valid
    safe = nonzero & ~nyquist
    budgets = {name: _budget(total, longitudinal, transverse, mask) for name, mask in (
        ("all_nonzero_raw", nonzero), ("nyquist_sphere_raw", sphere),
        ("hermitian_safe_nonzero", safe))}
    zero = float(total[0, 0, 0])
    full = budgets["all_nonzero_raw"]["total"] + zero
    accounting = dict(physical_reynolds_energy=physical, zero_mode=zero, fourier_total=full,
                      parseval_error=full-physical, outside_sphere=float(total[nonzero & ~sphere].sum()),
                      excluded_nyquist=float(total[nyquist].sum()))
    _check_finite(*accounting.values())
    width = np.diff(shells.edges)

    def shell(x, subset=None):
        if subset is None:
            return np.bincount(shells.indices, weights=x[sphere], minlength=num_k_bins)/width
        selected = subset[sphere]
        return np.bincount(shells.indices[selected], weights=x[sphere][selected],
                           minlength=num_k_bins)/width

    diag = np.zeros_like(total)
    cross = np.zeros_like(total)
    curves = dict(total= shell(total), longitudinal=shell(longitudinal), transverse=shell(transverse))
    for i, axis in enumerate("xyz"):
        energy = .5*np.abs(a[..., i])**2
        curves[f"component_{axis}"] = shell(energy)
        diag += directions[i]**2*energy
    for i, j, name in _PAIRS:
        # Cospectrum convention matches M47.7: Re(a_i a_j*)/2.
        cospectrum = .5*np.real(a[..., i]*a[..., j].conj())
        term = 2*directions[i]*directions[j]*cospectrum
        curves[f"cospectrum_{name}"] = shell(cospectrum)
        curves[f"longitudinal_cross_{name}"] = shell(term)
        cross += term
    curves["longitudinal_diagonal"] = shell(diag)
    curves["longitudinal_cross"] = shell(cross)
    closure = float(np.max(np.abs((longitudinal-diag-cross)[sphere])) /
                    max(float(total[sphere].max()), 1e-30))
    if closure > 1e-10:
        raise ValueError("longitudinal covariance closure failure")
    _check_finite(closure, *curves.values())
    # Exact disjoint sectors of the historical M47.7 directional audit.
    ordered = np.sort(np.stack([np.abs(k) for k in directions], axis=-1), axis=-1)
    axis = ordered[..., 2] >= .9
    face = ~axis & (ordered[..., 1] >= .6) & (ordered[..., 0] <= .35)
    body = ~axis & ~face & (ordered[..., 0] >= .4)
    sectors = {}
    for name, mask in (("axis_like", axis), ("face_diagonal_like", face),
                       ("body_diagonal_like", body), ("other", ~(axis | face | body))):
        t, l = shell(total, mask), shell(longitudinal, mask)
        count = np.bincount(shells.indices[mask[sphere]], minlength=num_k_bins)
        sectors[name] = dict(mode_count=count.tolist(), total=t.tolist(), longitudinal=l.tolist(),
                             longitudinal_fraction=[_ratio(x, y) for x, y in zip(l, t, strict=True)])
    return dict(energy_unit="m^2/s^2", spectral_density_unit="m^3/s^2",
                projection="raw_signed_fft_k; real_inverse_excludes_nyquist_planes",
                accounting=accounting, budgets=budgets, k_edges_rad_m=shells.edges.tolist(),
                k_rad_m=((shells.edges[:-1]+shells.edges[1:])*.5).tolist(),
                mode_count=shells.counts.tolist(), curves={k: v.tolist() for k, v in curves.items()},
                longitudinal_fraction_per_shell=[_ratio(l, t) for l, t in zip(
                    curves["longitudinal"], curves["total"], strict=True)],
                cross_cancellation_per_shell=[_ratio(-c, d) for c, d in zip(
                    curves["longitudinal_cross"], curves["longitudinal_diagonal"], strict=True)],
                cross_cancellation_integrated=_ratio(-float(cross[sphere].sum()), float(diag[sphere].sum())),
                maximum_longitudinal_covariance_closure_error=closure, angular_sectors=sectors)


def helmholtz_decomposition(velocity, spacing):
    """Return real solenoidal/dilatational arrays on the Hermitian-safe support.

    Remove the zero mode and all even-grid Nyquist planes from the centered
    velocity before inverse transforms. This is a diagnostic filtered view,
    never a correction of the source state. Arrays are not JSON reports.
    """
    a, directions, nonzero, nyquist, physical = _fourier_velocity(velocity, spacing)
    dot, total, longitudinal, transverse = _project(a, directions)
    safe = nonzero & ~nyquist
    budget = _budget(total, longitudinal, transverse, safe)
    scale = np.sqrt(prod(a.shape[:3]))

    def inverse(x):
        field = np.fft.ifftn(x*scale, axes=(0, 1, 2), norm="ortho")
        _check_finite(field)
        if np.max(np.abs(field.imag)) > 1e-10*max(1., float(np.max(np.abs(field.real)))):
            raise ValueError("non-real inverse Helmholtz transform")
        return field.real.copy()

    d = np.stack([k*dot for k in directions], axis=-1)
    d[~safe] = 0
    s = a-d
    s[~safe] = 0
    sol, dil = inverse(s), inverse(d)
    return dict(solenoidal=sol, dilatational=dil, retained_velocity=sol+dil,
                budget=budget, original_reynolds_energy=physical,
                excluded_nyquist=float(total[nyquist].sum()), zero_mode=float(total[0, 0, 0]))


def snapshot_compressibility_statistics(snapshot: Snapshot, grid: PeriodicCartesianGrid, *,
                                         policy, trims=(0,), core_trim=None, num_k_bins=32):
    """Audit stored endpoints and evaluate independent retained-grid diagnostics."""
    _validate_mesh(snapshot, grid, policy)
    trims = _validate_trims(trims, grid.shape)
    if core_trim is not None and (type(core_trim) is not int or core_trim < 1
                                  or 2*core_trim >= min(grid.shape)):
        raise ValueError("invalid core_trim")
    num_k_bins = resolve_spectral_binning(grid.shape, grid.spacing, num_k_bins)["resolved_num_k_bins"]
    audit = {} if policy == "keep" else None
    report = dict(protocol="periodic_compressibility_si_v1", sample_id=snapshot.sample_id,
                  case_id=snapshot.case.case_id, mesh_id=snapshot.mesh.mesh_id, endpoint_policy=policy,
                  shape=list(grid.shape), spacing_m=list(grid.spacing), endpoint_audit=audit)
    if audit is not None:
        for name in ("rho", "rhou", "rhov", "rhow"):
            f = snapshot.fields.get(name)
            if f is not None and f.support == "node" and f.values.ndim == 1:
                audit[name] = _audit_endpoint(grid, f.values)
    try:
        u = np.empty((*grid.shape, 3), dtype=np.float64)
        for i, name in enumerate("uvw"):
            u[..., i] = _scalar_grid(snapshot, grid, policy, name, audit)[0]
    except ValueError as exc:
        for name in ("divcurl", "helmholtz_covariance", "velocity_wrap"):
            report[name] = dict(status="unavailable", reason=str(exc))
        return report
    for name, fn, kwargs in (
        ("divcurl", divcurl_statistics, dict(trims=trims, core_trim=core_trim)),
        ("helmholtz_covariance", helmholtz_covariance, dict(num_k_bins=num_k_bins)),
        ("velocity_wrap", velocity_wrap_statistics, {}),
    ):
        try:
            report[name] = dict(status="ok", **fn(u, grid.spacing, **kwargs))
        except ValueError as exc:
            report[name] = dict(status="unavailable", reason=str(exc))
    return report
