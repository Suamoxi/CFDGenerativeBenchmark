"""B1.4: periodic Cartesian spectra and velocity increment statistics in SI."""

from dataclasses import dataclass
from math import prod

import numpy as np

from ..contracts import Population, Snapshot
from ..operators import PeriodicCartesianGrid
from .statistics import wasserstein_1d


@dataclass(frozen=True)
class _Shells:
    shape: tuple
    spacing: tuple
    edges: np.ndarray
    valid: np.ndarray
    indices: np.ndarray
    counts: np.ndarray


def _shells(shape, spacing, bins):
    shape, spacing = tuple(shape), tuple(float(h) for h in spacing)
    if len(shape) != 3 or min(shape) < 2 or len(spacing) != 3 or any(
            not np.isfinite(h) or h <= 0 for h in spacing):
        raise ValueError("expected a three-dimensional uniform grid with positive spacing")
    if type(bins) is not int or bins < 1:
        raise ValueError("num_k_bins must be a positive integer")
    kx, ky, kz = [2*np.pi*np.fft.fftfreq(n, d=h) for n, h in zip(shape, spacing, strict=True)]
    magnitude = np.sqrt(kx[:, None, None]**2 + ky[None, :, None]**2 + kz[None, None, :]**2)
    kmax = min(np.pi/h for h in spacing)
    edges = np.linspace(0, kmax, bins+1)
    if not np.isfinite(magnitude).all() or not np.isfinite(edges).all() or np.any(np.diff(edges) <= 0):
        raise ValueError("invalid physical wavenumber grid")
    valid = (magnitude > 0) & (magnitude <= kmax)
    indices = np.clip(np.searchsorted(edges, magnitude[valid], side="right")-1, 0, bins-1)
    counts = np.bincount(indices, minlength=bins)
    if not counts.any():
        raise ValueError("no nonzero Fourier modes inside the Nyquist sphere")
    return _Shells(shape, spacing, edges, valid, indices, counts)


def _real_array(values):
    raw = np.asarray(values)
    if raw.dtype.kind not in "fiu":
        raise ValueError("expected real numeric field")
    x = np.asarray(raw, dtype=np.float64)
    if not np.isfinite(x).all():
        raise ValueError("field contains nonfinite values")
    return x


def _check_finite(*values):
    if any(not np.isfinite(value).all() for value in values):
        raise ValueError("nonfinite multiscale result")


def _spectrum(values, shells, *, velocity, subtract_mean):
    x = _real_array(values)
    expected = (*shells.shape, 3) if velocity else shells.shape
    if x.shape != expected:
        raise ValueError(f"expected field shape {expected}")
    components = (x[..., i] for i in range(3)) if velocity else (x,)
    factor = .5 if velocity else 1.
    mode = np.zeros(shells.shape, dtype=np.float64)
    physical = 0.
    means = []
    with np.errstate(over="ignore", invalid="ignore"):
        for component in components:
            mean = float(component.mean())
            means.append(mean)
            q = component - mean if subtract_mean else component
            physical += factor*float(np.mean(q**2))
            transformed = np.fft.fftn(q, norm="ortho")
            mode += factor*np.abs(transformed)**2/prod(shells.shape)
            del transformed
    _check_finite(mode, physical, means)
    shell_power = np.bincount(shells.indices, weights=mode[shells.valid],
                              minlength=len(shells.counts))
    zero = float(mode[0, 0, 0])
    excluded = ~shells.valid
    excluded[0, 0, 0] = False
    outside = float(mode[excluded].sum())
    retained = float(shell_power.sum())
    total = retained + zero + outside
    # Union of even-grid Nyquist planes; this is an overlapping diagnostic,
    # not a fourth additive contribution to the energy budget.
    nyquist = np.zeros(shells.shape, dtype=bool)
    for axis, n in enumerate(shells.shape):
        if n % 2 == 0:
            plane = [slice(None)]*3
            plane[axis] = n//2
            nyquist[tuple(plane)] = True
    nyquist_power = float(mode[nyquist].sum())
    density = shell_power/np.diff(shells.edges)
    _check_finite(density, total, outside, nyquist_power)
    return dict(k_edges_rad_m=shells.edges.tolist(),
                k_rad_m=((shells.edges[:-1]+shells.edges[1:])*.5).tolist(),
                mode_count=shells.counts.tolist(), density=density.tolist(),
                shell_power=shell_power.tolist(), subtract_mean=bool(subtract_mean),
                field_mean=means if velocity else means[0],
                accounting=dict(physical_quadratic_mean=physical, retained=retained,
                                zero_mode=zero, outside_sphere=outside,
                                nyquist_plane_union=nyquist_power,
                                fourier_total=total, parseval_error=total-physical))


def scalar_spectrum(values, spacing, *, num_k_bins=32, subtract_mean=True):
    """Shell density integrating to the retained mean-square of a scalar field."""
    x = np.asarray(values)
    return _spectrum(x, _shells(x.shape, spacing, num_k_bins), velocity=False,
                     subtract_mean=subtract_mean)


def velocity_energy_spectrum(velocity, spacing, *, num_k_bins=32, subtract_mean=True):
    """Specific Reynolds velocity energy (not density-weighted kinetic energy)."""
    x = np.asarray(velocity)
    return _spectrum(x, _shells(x.shape[:3], spacing, num_k_bins), velocity=True,
                     subtract_mean=subtract_mean)


_SPATIAL_UNITS = {
    "longitudinal_correlation": "1", "transverse_correlation": "1", "vector_correlation": "1",
    "longitudinal_s2": "m^2/s^2", "longitudinal_s3": "m^3/s^3",
    "longitudinal_abs_s3": "m^3/s^3", "longitudinal_s4": "m^4/s^4",
    "vector_s2": "m^2/s^2", "longitudinal_flatness": "1",
}


def _spatial_axis(shape, spacing, max_lag):
    if len(shape) != 3 or len(set(shape)) != 1 or shape[0] < 2:
        raise ValueError("axis-averaged HIT statistics require a cubic grid")
    if len(spacing) != 3 or any(not np.isfinite(h) or h <= 0 for h in spacing) or not np.allclose(
            spacing, spacing[0], rtol=1e-6, atol=0):
        raise ValueError("axis-averaged HIT statistics require equal positive spacing")
    n = shape[0]
    maximum = n//2 if max_lag is None else max_lag
    if type(maximum) is not int or not 1 <= maximum <= n//2:
        raise ValueError(f"max_lag must be an integer in [1, {n//2}]")
    lag = np.arange(maximum+1)
    return lag, lag*spacing[0], lag/n


def velocity_spatial_statistics(velocity, spacing, *, max_lag=None):
    """Axis-averaged periodic increments and legacy component-normalized correlations.

    Positive-axis increments retain the sign of the third moment. Undefined
    normalized correlations/flatness are None, not zero; raw moments remain valid.
    """
    u = _real_array(velocity)
    if u.ndim != 4 or u.shape[-1] != 3:
        raise ValueError("expected velocity shape [Nx,Ny,Nz,3]")
    lag, r, r_over_box = _spatial_axis(u.shape[:3], spacing, max_lag)
    with np.errstate(over="ignore", invalid="ignore"):
        fluct = u - u.mean(axis=(0, 1, 2), keepdims=True)
        constant = np.all(u == u[0, 0, 0], axis=(0, 1, 2))
        fluct[..., constant] = 0.
        variance = np.mean(fluct**2, axis=(0, 1, 2))
        total = float(variance.sum())
    _check_finite(variance, total)
    curves = {name: [] for name in _SPATIAL_UNITS}
    component_ok = bool(np.all(variance > 0))
    for separation in lag:
        if separation == 0:
            zero_lag = (1. if component_ok else None, 1. if component_ok else None,
                        1. if total > 0 else None, 0., 0., 0., 0., 0., None)
            for name, value in zip(curves, zero_lag, strict=True):
                curves[name].append(value)
            continue
        longitudinal, transverse = [], []
        vector = 0.
        s2 = s3 = abs_s3 = s4 = vector_s2 = 0.
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            for axis in range(3):
                for component in range(3):
                    q = fluct[..., component]
                    shifted = np.roll(q, -int(separation), axis=axis)
                    product = float(np.mean(q*shifted))
                    vector += product/3
                    if component_ok:
                        (longitudinal if axis == component else transverse).append(
                            product/variance[component])
                    delta = shifted-q
                    squared = delta**2
                    second = float(squared.mean())
                    vector_s2 += second/3
                    if axis == component:
                        s2 += second/3
                        s3 += float(np.mean(squared*delta))/3
                        abs_s3 += float(np.mean(squared*np.abs(delta)))/3
                        s4 += float(np.mean(squared**2))/3
        _check_finite(s2, s3, abs_s3, s4, vector_s2, vector)
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            flatness = float(np.divide(np.divide(s4, s2), s2)) if s2 > 0 else None
        if flatness is not None and not np.isfinite(flatness):
            flatness = None
        values = (float(np.mean(longitudinal)) if component_ok else None,
                  float(np.mean(transverse)) if component_ok else None,
                  vector/total if total > 0 else None, s2, s3, abs_s3, s4, vector_s2, flatness)
        for name, value in zip(curves, values, strict=True):
            curves[name].append(float(value) if value is not None and np.isfinite(value) else None)
    return dict(lag=lag.tolist(), r_m=r.tolist(), r_over_box=r_over_box.tolist(),
                component_variance=variance.tolist(), curves=curves, units=_SPATIAL_UNITS.copy())


def _validate_mesh(snapshot, grid, policy):
    if policy not in ("keep", "drop_max", "periodic_quotient"):
        raise ValueError("unknown endpoint policy")
    native = grid.native_mesh
    expected = native.coordinates if policy == "keep" else native.coordinates[grid.retained]
    weights = native.node_weights if policy == "keep" else grid.cell_volume
    if (not np.array_equal(snapshot.mesh.coordinates, expected)
            or snapshot.mesh.periodic_lengths != native.periodic_lengths
            or snapshot.mesh.node_weights is None
            or not np.allclose(snapshot.mesh.node_weights, weights, rtol=1e-12, atol=0)):
        raise ValueError("snapshot must use qualified periodic mesh order, lengths and weights")


def _audit_endpoint(grid, values):
    with np.errstate(over="ignore", invalid="ignore"):
        entry = grid.endpoint_audit(values)
    maximum = entry["max_abs_finite_difference"]
    if maximum is not None and not np.isfinite(maximum):
        entry["max_abs_finite_difference"] = None
        entry["max_abs_finite_difference_overflow"] = True
    return entry


def _node_field(snapshot, grid, policy, name, audit):
    field = snapshot.fields.get(name)
    if field is None or field.support != "node" or field.values.ndim != 1:
        raise ValueError(f"missing scalar node field {name}")
    x = field.values
    if policy == "keep":
        if name not in audit:
            audit[name] = _audit_endpoint(grid, x)
        x = grid.unique_values(x, require_matching_endpoints=False)
    return _real_array(x), field.unit


def _scalar_grid(snapshot, grid, policy, name, audit):
    if name in ("u", "v", "w"):
        rho, _ = _node_field(snapshot, grid, policy, "rho", audit)
        if np.any(rho <= 0):
            raise ValueError("velocity requires positive density on unique support")
        momentum, _ = _node_field(snapshot, grid, policy,
                                  {"u": "rhou", "v": "rhov", "w": "rhow"}[name], audit)
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            x = momentum/rho
        _check_finite(x)
        unit = "m/s"
    else:
        x, unit = _node_field(snapshot, grid, policy, name, audit)
    return grid.to_grid(x, support="unique"), unit


def _snapshot(snapshot, grid, policy, fields, shells, max_lag, include_velocity):
    _validate_mesh(snapshot, grid, policy)
    report = dict(sample_id=snapshot.sample_id, case_id=snapshot.case.case_id,
                  mesh_id=snapshot.mesh.mesh_id, endpoint_policy=policy,
                  endpoint_audit={} if policy == "keep" else None, spectra={}, spatial=None)
    audit = report["endpoint_audit"]
    # Audit every requested raw dependency even if a derived calculation fails.
    if policy == "keep":
        dependencies = set(fields)
        velocity_names = {"u": "rhou", "v": "rhov", "w": "rhow"}
        if include_velocity:
            dependencies.update(velocity_names)
        for name in tuple(dependencies):
            if name in velocity_names:
                dependencies.remove(name)
                dependencies.update(("rho", velocity_names[name]))
        for name in sorted(dependencies):
            field = snapshot.fields.get(name)
            if field is not None and field.support == "node" and field.values.ndim == 1:
                audit[name] = _audit_endpoint(grid, field.values)
    for name in fields:
        try:
            x, unit = _scalar_grid(snapshot, grid, policy, name, audit)
            result = _spectrum(x, shells, velocity=False, subtract_mean=True)
            report["spectra"][name] = dict(status="ok", field_unit=unit,
                                           density_unit=f"({unit})^2*m", **result)
        except ValueError as exc:
            report["spectra"][name] = dict(status="unavailable", reason=str(exc))
    if include_velocity:
        try:
            u = np.empty((*grid.shape, 3), dtype=np.float64)
            for i, name in enumerate(("u", "v", "w")):
                u[..., i] = _scalar_grid(snapshot, grid, policy, name, audit)[0]
        except ValueError as exc:
            report["spectra"]["velocity_energy"] = report["spatial"] = dict(
                status="unavailable", reason=str(exc))
            return report
        try:
            result = _spectrum(u, shells, velocity=True, subtract_mean=True)
            report["spectra"]["velocity_energy"] = dict(status="ok", field_unit="m/s",
                                                        density_unit="m^3/s^2", **result)
        except ValueError as exc:
            report["spectra"]["velocity_energy"] = dict(status="unavailable", reason=str(exc))
        try:
            report["spatial"] = dict(status="ok", **velocity_spatial_statistics(
                u, grid.spacing, max_lag=max_lag))
        except ValueError as exc:
            report["spatial"] = dict(status="unavailable", reason=str(exc))
    return report


def _fields(fields):
    fields = tuple(fields)
    if len(set(fields)) != len(fields) or "velocity_energy" in fields:
        raise ValueError("scalar field names must be unique and not velocity_energy")
    return fields


def snapshot_multiscale_statistics(snapshot: Snapshot, grid: PeriodicCartesianGrid, *, policy,
                                   fields=("rho", "rhou", "rhov", "rhow", "rhoE"),
                                   num_k_bins=32, max_lag=None, include_velocity=True):
    """Retained periodic analysis view with a separate observed endpoint audit."""
    return _snapshot(snapshot, grid, policy, _fields(fields),
                     _shells(grid.shape, grid.spacing, num_k_bins), max_lag, include_velocity)


def _curves(report):
    for name, entry in report["spectra"].items():
        if entry["status"] == "ok":
            values = [value if count else None for value, count in zip(
                entry["density"], entry["mode_count"], strict=True)]
            yield f"spectrum/{name}", entry["density_unit"], entry["k_rad_m"], values
        else:
            yield f"spectrum/{name}", None, None, None
    spatial = report["spatial"]
    if spatial is not None:
        for name, unit in _SPATIAL_UNITS.items():
            if spatial["status"] == "ok":
                yield f"spatial/{name}", unit, spatial["r_m"], spatial["curves"][name]
            else:
                yield f"spatial/{name}", None, None, None


def _series(rows):
    entries = {}
    for row in rows:
        for key, unit, coordinate, values in _curves(row):
            entries.setdefault(key, []).append((unit, coordinate, values))
    result = {}
    for key, records in entries.items():
        valid = [item for item in records if item[2] is not None]
        if not valid:
            result[key] = dict(unit=None, coordinate=None, total_count=len(rows), points=None)
            continue
        unit, coord, _ = valid[0]
        if any(u != unit or c != coord for u, c, _ in valid):
            raise ValueError("incompatible curve metadata within population")
        points = []
        for j in range(len(coord)):
            values = [v[j] for _, _, v in valid if v[j] is not None]
            if values:
                a = np.asarray(values, dtype=float)
                mean, std = float(a.mean()), float(a.std())
                quantiles = np.quantile(a, [.05, .5, .95])
                _check_finite(mean, std, quantiles)
                points.append(dict(available_count=len(a), mean=mean, std=std,
                                   quantiles_05_50_95=quantiles.tolist()))
            else:
                points.append(dict(available_count=0, mean=None, std=None, quantiles_05_50_95=None))
        result[key] = dict(unit=unit, coordinate=coord, total_count=len(rows), points=points)
    return result


def population_multiscale_statistics(population: Population, grid: PeriodicCartesianGrid, *, policy,
                                     fields=("rho", "rhou", "rhov", "rhow", "rhoE"),
                                     num_k_bins=32, max_lag=None, include_velocity=True):
    """Process one realization at a time; cache shell geometry, retain only reports."""
    fields = _fields(fields)
    shells = _shells(grid.shape, grid.spacing, num_k_bins)
    rows = [_snapshot(s, grid, policy, fields, shells, max_lag, include_velocity) for s in population]
    return _summarize_multiscale(population, grid, policy, fields, shells, rows, max_lag, include_velocity)


def _summarize_multiscale(population, grid, policy, fields, shells, rows, max_lag, include_velocity):
    """Aggregate previously computed scale-dependent reports."""
    num_k_bins = len(shells.counts)
    case = rows[0]["case_id"]
    if any(r["case_id"] != case for r in rows):
        raise ValueError("population contains multiple case IDs")
    return dict(protocol="periodic_multiscale_si_v1", population_id=population.population_id,
                role=population.role, split=population.split, case_id=case,
                endpoint_policy=policy, shape=list(grid.shape), spacing_m=list(grid.spacing),
                num_k_bins=num_k_bins, spectral_mode_count=shells.counts.tolist(),
                max_lag=max_lag, include_velocity=include_velocity,
                scalar_fields=list(fields), sample_count=len(rows), curves=_series(rows), per_sample=rows)


def compare_multiscale_statistics(reference, generated):
    """Unpaired per-coordinate W1 and mean bias on exactly common grid/support."""
    keys = ("protocol", "case_id", "split", "shape", "spacing_m", "num_k_bins", "max_lag",
            "include_velocity", "scalar_fields", "spectral_mode_count")
    if (reference["role"] != "reference" or generated["role"] != "generated"
            or any(reference[k] != generated[k] for k in keys)):
        raise ValueError("comparison requires matching case, split, physical grid and settings")
    data = []
    for pop in (reference, generated):
        collection = {key: [] for key in pop["curves"]}
        for row in pop["per_sample"]:
            for key, _, _, values in _curves(row):
                collection[key].append(values)
        data.append(collection)
    result = {}
    for key, a in reference["curves"].items():
        b = generated["curves"][key]
        out = dict(reference_total=a["total_count"], generated_total=b["total_count"], points=None)
        if a["points"] is not None or b["points"] is not None:
            if a["points"] is not None and b["points"] is not None and (
                    a["unit"] != b["unit"] or a["coordinate"] != b["coordinate"]):
                raise ValueError("incompatible comparison curve units or coordinates")
            available = a if a["points"] is not None else b
            out.update(unit=available["unit"], coordinate=available["coordinate"], points=[])
            for j in range(len(available["coordinate"])):
                x, y = [[v[j] for v in group[key] if v is not None and v[j] is not None] for group in data]
                bias = w1 = None
                scope = "unavailable"
                if x and y:
                    bias = b["points"][j]["mean"]-a["points"][j]["mean"]
                    _check_finite(bias)
                    w1 = wasserstein_1d(x, y)
                    scope = "complete" if len(x) == a["total_count"] and len(y) == b["total_count"] else "available_subset"
                out["points"].append(dict(reference_available=len(x), generated_available=len(y),
                                          mean_bias=bias, wasserstein_1=w1, scope=scope))
        result[key] = out
    return dict(case_id=reference["case_id"], split=reference["split"], curves=result)
