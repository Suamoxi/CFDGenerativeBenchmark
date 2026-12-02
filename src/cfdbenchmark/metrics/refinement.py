"""B1.7: zero modes, shell-integrated bands and separate descriptor spaces."""

import numpy as np

from .nearest_reference import nearest_reference_diagnostics
from .statistics import compare_scalar_observations


DEFAULT_BANDS = (0., .25, .5, 1.)
DEFAULT_FLOOR = .05
_MEANS = {
    "rho": ("mass_kg", "kg/m^3"),
    "rhou": ("Px_kg_m_s", "kg/(m^2*s)"),
    "rhov": ("Py_kg_m_s", "kg/(m^2*s)"),
    "rhow": ("Pz_kg_m_s", "kg/(m^2*s)"),
    "rhoE": ("energy_J", "J/m^3"),
}


def validate_refinement_options(band_edges, relative_floor):
    edges = np.asarray(band_edges, dtype=float)
    if (edges.ndim != 1 or len(edges) < 2 or not np.isfinite(edges).all()
            or edges[0] != 0 or edges[-1] != 1 or np.any(np.diff(edges) <= 0)):
        raise ValueError("spectral_band_edges must increase strictly from 0 to 1")
    if not np.isfinite(relative_floor) or relative_floor <= 0:
        raise ValueError("descriptor_relative_floor must be positive and finite")
    return tuple(float(x) for x in edges)


def _finite(value):
    return float(value) if value is not None and np.isfinite(value) else None


def _divide(value, scale):
    if value is None or scale is None or scale <= 0:
        return None
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        return _finite(np.divide(value, scale))


def _reference_scales(case, volume):
    scales = case["reference_scales"]
    rho, u = scales.get("rho_ref"), scales.get("U_ref")
    if rho is None or u is None or not np.isfinite([rho, u]).all() or min(rho, u) <= 0:
        return {}
    with np.errstate(over="ignore", invalid="ignore"):
        momentum, energy = np.float64(rho)*u, np.float64(rho)*u*u
        kinetic = energy*volume
        velocity_energy = np.float64(u)*u
    if not np.isfinite([momentum, energy, kinetic, velocity_energy]).all() or min(
            momentum, energy, kinetic, velocity_energy) <= 0:
        return {}
    return {"rho": float(rho), "rhou": float(momentum), "rhov": float(momentum),
            "rhow": float(momentum), "rhoE": float(energy),
            **{f"{v}_bar": float(u) for v in "uvw"},
            "reynolds_mean_energy": float(velocity_energy),
            "reynolds_fluctuation_energy": float(velocity_energy),
            "kinetic_bulk": float(kinetic), "kinetic_fluctuation": float(kinetic)}


def zero_mode_observables(row, volume):
    """SI domain averages and separation of bulk and fluctuation energies."""
    if not np.isfinite(volume) or volume <= 0:
        raise ValueError("positive physical volume required")
    c = row["conservative"]["unique"]
    integrals = c.get("integrals_si", {})
    values = {name: _divide(integrals.get(key, {}).get("value"), volume)
              for name, (key, _) in _MEANS.items()}
    spectrum = row["multiscale"]["spectra"]["velocity_energy"]
    mean = spectrum.get("field_mean") if spectrum["status"] == "ok" else None
    for i, name in enumerate("uvw"):
        values[f"{name}_bar"] = mean[i] if mean is not None else None
    with np.errstate(over="ignore", invalid="ignore"):
        values["reynolds_mean_energy"] = _finite(.5*np.dot(mean, mean)) if mean is not None else None
        values["reynolds_fluctuation_energy"] = spectrum.get("accounting", {}).get("physical_quadratic_mean")
        mass = integrals.get("mass_kg", {}).get("value")
        kinetic = integrals.get("kinetic_energy_J", {}).get("value")
        bulk = c.get("bulk_velocity_m_per_s", {}).get("value")
        bulk_energy = (_finite(.5*mass*np.dot(bulk, bulk)) if mass is not None and mass > 0
                       and bulk is not None and kinetic is not None else None)
    values["kinetic_bulk"] = bulk_energy
    # Algebraic remainder, no clipping: tiny negative values can be roundoff.
    values["kinetic_fluctuation"] = (_finite(kinetic-bulk_energy) if kinetic is not None
                                     and bulk_energy is not None else None)
    return values


def _band_layout(entry, band_edges):
    k_edges = np.asarray(entry["k_edges_rad_m"], dtype=float)
    k = np.asarray(entry["k_rad_m"], dtype=float)
    counts = np.asarray(entry["mode_count"])
    if (k_edges.shape != (len(k)+1,) or counts.shape != k.shape
            or not np.isfinite(k_edges).all() or not np.isfinite(k).all()
            or k_edges[0] != 0 or np.any(np.diff(k_edges) <= 0)
            or np.any(counts < 0) or not np.allclose(k, .5*(k_edges[:-1]+k_edges[1:]), rtol=1e-12, atol=0)):
        raise ValueError("invalid saved spectral bin geometry")
    normalized = k/k_edges[-1]
    for i, (lo, hi) in enumerate(zip(band_edges[:-1], band_edges[1:], strict=True)):
        mask = (normalized >= lo) & (normalized < hi if i < len(band_edges)-2 else normalized <= hi)
        occupied = mask & (counts > 0)
        yield i, occupied, dict(band=i, lower_fraction=lo, upper_fraction=hi,
            k_cutoff_rad_m=float(k_edges[-1]), shell_indices=np.flatnonzero(occupied).tolist(),
            mode_count=int(counts[occupied].sum()), support="nyquist_sphere_raw"), np.diff(k_edges)


def spectral_band_observables(row, band_edges=DEFAULT_BANDS):
    """Integrate whole occupied shells, not averaged shell ratios."""
    band_edges = validate_refinement_options(band_edges, DEFAULT_FLOOR)
    values, metadata = {}, {}

    def add(key, value, meta, unit):
        values[key] = _finite(value)
        metadata[key] = dict(meta, unit=unit)

    for name, entry in row["multiscale"]["spectra"].items():
        if entry["status"] != "ok":
            continue
        power = np.asarray(entry["shell_power"], dtype=float)
        if power.shape != (len(entry["k_rad_m"]),) or not np.isfinite(power).all():
            raise ValueError("invalid saved shell powers")
        unit = "m^2/s^2" if name == "velocity_energy" else f"({entry['field_unit']})^2"
        for i, mask, meta, _ in _band_layout(entry, band_edges):
            add(f"spectrum/{name}/band_{i}", power[mask].sum() if mask.any() else None, meta, unit)
    h = row["compressibility"]["helmholtz_covariance"]
    if h["status"] == "ok":
        for i, mask, meta, width in _band_layout(h, band_edges):
            integrated = {}
            for name, curve in h["curves"].items():
                density = np.asarray(curve, dtype=float)
                if density.shape != width.shape or not np.isfinite(density).all():
                    raise ValueError("invalid saved Fourier covariance curve")
                value = _finite(np.dot(density[mask], width[mask])) if mask.any() else None
                integrated[name] = value
                add(f"fourier/{name}/band_{i}", value, meta, "m^2/s^2")
            add(f"fourier/dilatational_fraction/band_{i}",
                _divide(integrated["longitudinal"], integrated["total"]), meta, "1")
            cross = integrated["longitudinal_cross"]
            add(f"fourier/cross_cancellation/band_{i}",
                _divide(-cross if cross is not None else None, integrated["longitudinal_diagonal"]), meta, "1")
    return values, metadata


def _rms(values):
    x = np.asarray(values, dtype=float)
    if not len(x) or not np.isfinite(x).all():
        return None
    # Scaled RMS to avoid intermediate overflow/underflow.
    maximum = float(np.max(np.abs(x)))
    return _finite(maximum*np.sqrt(np.mean((x/maximum)**2))) if maximum else 0.


def _group(reference, generated, characteristic, *, relative_floor, fixed=False):
    names = list(next(iter(reference.values())))
    scales = {}
    for name in names:
        scale = characteristic.get(name)
        if scale is None or not np.isfinite(scale) or scale <= 0:
            continue
        x = np.asarray([row.get(name) for row in reference.values()], dtype=float)
        if not np.isfinite(x).all():
            continue
        with np.errstate(over="ignore", invalid="ignore"):
            selected = scale if fixed else max(float(x.std()), relative_floor*scale)
        if np.isfinite(selected) and selected > 0:
            scales[name] = float(selected)
    result = nearest_reference_diagnostics(reference, generated, features=names, scales=scales)
    result.update(scale_policy="fixed_case_convective" if fixed else "max_reference_std_and_relative_characteristic_floor",
                  characteristic_scales=characteristic, relative_floor=None if fixed else relative_floor,
                  reference_descriptors=reference, generated_descriptors=generated)
    return result


def _fluctuation_features(row, bands, fields, band_edges):
    values = {}
    stats = row["statistics"]
    for name in fields:
        values[f"std/{name}"] = stats["variables"][name].get("moments", {}).get("std")
        for i in range(len(band_edges)-1):
            key = f"spectrum/{name}/band_{i}"
            values[key] = bands.get(key)
    cov = stats["covariance"]
    if cov is not None:
        for i, first in enumerate(fields):
            for j in range(i+1, len(fields)):
                values[f"correlation/{first}|{fields[j]}"] = (cov["correlation"][i][j]
                    if cov["status"] == "ok" else None)
    return values


def _coupling_features(row):
    comp = row["compressibility"]
    gradient = comp["divcurl"].get("trims", {}).get("0", {})
    h = comp["helmholtz_covariance"]
    values = {key: gradient.get(key) for key in ("rms_divergence_s_minus_1", "rms_vorticity_s_minus_1")}
    values["hermitian_safe_dilatational_fraction"] = h.get("budgets", {}).get(
        "hermitian_safe_nonzero", {}).get("dilatational_fraction")
    for key in ("longitudinal_diagonal", "longitudinal_cross"):
        value = None
        if h["status"] == "ok":
            total = h["budgets"]["nyquist_sphere_raw"]["total"]
            value = _divide(float(np.dot(h["curves"][key], np.diff(h["k_edges_rad_m"]))), total)
        values[f"spherical_{key}_over_total"] = value
    return values


def refine_report(report, *, band_edges=DEFAULT_BANDS, relative_floor=DEFAULT_FLOOR):
    """Extend a B1.6 report without reading any fields or changing old observables.

    Supports in-memory evaluation and reprocessing saved reports. Does not
    qualify original source metadata or perform model assessment.
    """
    if report["protocol"] not in ("integrated_periodic_hit_si_v1", "integrated_periodic_hit_si_v2"):
        raise ValueError("expected an integrated periodic HIT report")
    edges = validate_refinement_options(band_edges, relative_floor)
    volume = report["grid"]["volume_m3"]
    fields = report["options"]["fields"]
    scales = _reference_scales(report["case"], volume)
    populations = [report[role]["per_sample"] for role in ("reference", "generated")]
    zeros, bands, fluctuations, coupling = [], [], [], []
    metadata = {}
    for rows in populations:
        z, b, f, c = {}, {}, {}, {}
        for row in rows:
            sid = row["sample_id"]
            if sid in z:
                raise ValueError("duplicate sample ID in report")
            z[sid] = zero_mode_observables(row, volume)
            b[sid], meta = spectral_band_observables(row, edges)
            for name, entry in meta.items():
                if name in metadata and metadata[name] != entry:
                    raise ValueError("incompatible spectral-band metadata")
                metadata[name] = entry
            f[sid] = _fluctuation_features(row, b[sid], fields, edges)
            c[sid] = _coupling_features(row)
        zeros.append(z)
        bands.append(b)
        fluctuations.append(f)
        coupling.append(c)

    def compare(data, name):
        return compare_scalar_observations(*([row.get(name) for row in pop.values()] for pop in data))

    units = {name: unit for name, (_, unit) in _MEANS.items()}
    units.update({f"{v}_bar": "m/s" for v in "uvw"}, reynolds_mean_energy="m^2/s^2",
                 reynolds_fluctuation_energy="m^2/s^2", kinetic_bulk="J", kinetic_fluctuation="J")
    zero_comparisons = {}
    for name, unit in units.items():
        comparison = compare(zeros, name)
        scale = scales.get(name)
        zero_comparisons[name] = dict(unit=unit, physical_scale_si=scale,
            mean_bias_over_physical_scale=_divide(comparison["mean_bias"], scale),
            wasserstein_over_physical_scale=_divide(comparison["wasserstein_1"], scale), **comparison)
    band_comparisons = {name: dict(meta, **compare(bands, name)) for name, meta in sorted(metadata.items())}

    conservation = [{sid: {name: row[name] for name in _MEANS} for sid, row in pop.items()} for pop in zeros]
    fluctuation_scales = {}
    for name in fields:
        scale = _rms([row.get(f"std/{name}") for row in fluctuations[0].values()])
        fluctuation_scales[f"std/{name}"] = scale
        with np.errstate(over="ignore", invalid="ignore"):
            power = _finite(np.float64(scale)**2) if scale is not None else None
        for i in range(len(edges)-1):
            fluctuation_scales[f"spectrum/{name}/band_{i}"] = power
    for name in next(iter(fluctuations[0].values())):
        if name.startswith("correlation/"):
            fluctuation_scales[name] = 1.
    gradient_names = ("rms_divergence_s_minus_1", "rms_vorticity_s_minus_1")
    gradient_rms = [_rms([row[name] for row in coupling[0].values()]) for name in gradient_names]
    gradient_scale = _finite(np.hypot(*gradient_rms)) if all(x is not None for x in gradient_rms) else None
    coupling_scales = {name: gradient_scale if name in gradient_names else 1.
                       for name in next(iter(coupling[0].values()))}
    groups = {
        "conservation": _group(*conservation, {k: scales.get(k) for k in _MEANS},
                               relative_floor=relative_floor, fixed=True),
        "fluctuations": _group(*fluctuations, fluctuation_scales, relative_floor=relative_floor),
        "compressibility": _group(*coupling, coupling_scales, relative_floor=relative_floor),
    }
    return {**report, "protocol": "integrated_periodic_hit_si_v2",
        "options": {**report["options"], "spectral_band_edges": list(edges),
                    "descriptor_relative_floor": relative_floor},
        "comparisons": {**report["comparisons"],
            "zero_modes": dict(scale_convention="case_convective_si", observables=zero_comparisons,
                               reference_values=zeros[0], generated_values=zeros[1]),
            "spectral_bands": dict(relative_edges=list(edges), convention="whole_shell_center_assignment",
                                   observables=band_comparisons, reference_values=bands[0], generated_values=bands[1]),
            "nearest_reference": dict(protocol="separate_physical_descriptor_groups_v1", groups=groups,
                                      interpretation="independent distances; no aggregate score or calibrated tolerance")}}
