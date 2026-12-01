"""B1.6 integrated, offline periodic HIT benchmark on independent populations."""

from dataclasses import asdict, dataclass, replace
import numpy as np

from .contracts import CONSERVATIVE_UNITS, Field, Mesh, Population
from .metrics.compressibility import snapshot_compressibility_statistics
from .metrics.conservative import periodic_conservative_report
from .metrics.multiscale import (
    _shells, _snapshot, _summarize_multiscale, _validate_mesh, compare_multiscale_statistics,
)
from .metrics.nearest_reference import nearest_reference_diagnostics
from .metrics.statistics import (
    _summarize_statistics, compare_global_integrals, compare_population_statistics,
    compare_scalar_observations, snapshot_statistics,
)


@dataclass(frozen=True)
class BenchmarkOptions:
    fields: tuple[str, ...] = (*CONSERVATIVE_UNITS, "u", "v", "w")
    num_k_bins: int = 32
    max_lag: int = 8
    trims: tuple[int, ...] = (0,)
    core_trim: int | None = None
    histogram_bins: int = 200
    histogram_sigma: float = 10.
    spatial_w1_points: int = 2048
    covariance: bool = True

    def __post_init__(self):
        if isinstance(self.fields, str):
            raise ValueError("fields must be a sequence of names")
        object.__setattr__(self, "fields", tuple(self.fields))
        object.__setattr__(self, "trims", tuple(self.trims))
        if (not self.fields or len(set(self.fields)) != len(self.fields)
                or any(not isinstance(x, str) or not x or x == "velocity_energy" for x in self.fields)):
            raise ValueError("invalid benchmark fields")
        for name, minimum in (("num_k_bins", 1), ("max_lag", 1), ("histogram_bins", 0),
                              ("spatial_w1_points", 0)):
            value = getattr(self, name)
            if type(value) is not int or value < minimum:
                raise ValueError(f"invalid {name}")
        if not np.isfinite(self.histogram_sigma) or self.histogram_sigma <= 0:
            raise ValueError("histogram_sigma must be positive and finite")
        if type(self.covariance) is not bool:
            raise ValueError("covariance must be boolean")


def _unique_snapshot(snapshot, grid, policy, mesh):
    _validate_mesh(snapshot, grid, policy)
    fields = {name: (Field(grid.unique_values(f.values, require_matching_endpoints=False), f.unit, "node")
                     if policy == "keep" else f)
              for name, f in snapshot.fields.items() if f.support == "node"}
    return replace(snapshot, mesh=mesh, fields=fields)


def _case_signature(snapshot):
    case = snapshot.case
    return dict(case_id=case.case_id, eos=case.eos, eos_parameters=dict(case.eos_parameters),
                reference_scales=dict(case.reference_scales), regime_parameters=dict(case.regime_parameters),
                boundary_conditions=dict(case.boundary_conditions))


def _reference_bins(reference, grid, policy, mesh, options):
    if not options.histogram_bins:
        return {}, {}
    rows = [snapshot_statistics(_unique_snapshot(s, grid, policy, mesh), options.fields,
                                quantile_probabilities=(), covariance=False) for s in reference]
    baseline = _summarize_statistics(reference, options.fields, rows, covariance=False)
    bins, skipped = {}, {}
    for name, info in baseline["variables"].items():
        mix = info["mixture"]
        if mix is None or mix["pooled_std"] <= 0:
            skipped[name] = "unavailable or constant reference mixture"
            continue
        with np.errstate(over="ignore", invalid="ignore"):
            e = mix["mean"]+mix["pooled_std"]*np.linspace(
                -options.histogram_sigma, options.histogram_sigma, options.histogram_bins+1)
        if not np.isfinite(e).all() or not np.isfinite(np.diff(e)).all() or np.any(np.diff(e) <= 0):
            skipped[name] = "unrepresentable bin edges"
        else:
            bins[name] = e.tolist()
    return bins, skipped


def _scalar_leaves(mapping, prefix=""):
    """Only scalar numerical observables; ignore IDs, counts, arrays and status."""
    for key, value in mapping.items():
        name = f"{prefix}/{key}" if prefix else key
        if isinstance(value, dict):
            yield from _scalar_leaves(value, name)
        elif value is None or type(value) in (float, int, bool):
            yield name, float(value) if value is not None else None


def _scalar_descriptors(row):
    out = {}
    for view in ("stored", "unique"):
        c = row["conservative"][view]
        if c["status"] == "ok":
            out[f"{view}/conservative_admissible"] = float(c["conservative_admissible"])
            for name, f in c["fractions"].items():
                for key in ("stored_fraction", "weighted_fraction"):
                    out[f"{view}/invalidity/{name}/{key}"] = f[key]
            for name, f in c["finite_minima"].items():
                out[f"{view}/minimum/{name}"] = f["value"]
            bulk = c["bulk_velocity_m_per_s"]["value"]
            for i, axis in enumerate("xyz"):
                out[f"{view}/bulk_velocity_m_per_s/{axis}"] = bulk[i] if bulk is not None else None
    for name, audit in (row["conservative"]["endpoint_audit"] or {}).items():
        out[f"endpoint/{name}/mismatch_fraction"] = (
            (audit["mismatched_finite_pairs"]+audit["nonfinite_pairs"])/audit["duplicate_nodes"])
        out[f"endpoint/{name}/max_abs_finite_difference"] = audit["max_abs_finite_difference"]
    comp = row["compressibility"]
    for key in ("divcurl", "helmholtz_covariance", "velocity_wrap"):
        section = comp[key]
        if section["status"] != "ok":
            continue
        if key == "divcurl":
            for trim, entries in section["trims"].items():
                for name, value in entries.items():
                    if name not in ("excluded_cells_per_face", "remaining_nodes"):
                        out[f"divcurl/trim_{trim}/{name}"] = value
            for layer, entries in (section["boundary_depth_shells"] or {}).items():
                for name, value in entries.items():
                    if name not in ("point_count", "voxel_fraction"):
                        out[f"divcurl/layer_{layer}/{name}"] = value
        elif key == "helmholtz_covariance":
            out.update({f"helmholtz/accounting/{k}": v for k, v in section["accounting"].items()})
            for support, budget in section["budgets"].items():
                out.update({f"helmholtz/{support}/{k}": v for k, v in budget.items() if k != "mode_count"})
            out["helmholtz/cross_cancellation_integrated"] = section["cross_cancellation_integrated"]
        else:
            out.update(_scalar_leaves({k: section[k] for k in "xyz"}, "velocity_wrap"))
    for name, entry in row["multiscale"]["spectra"].items():
        if entry["status"] == "ok":
            out.update({f"spectrum/{name}/{k}": v for k, v in entry["accounting"].items()})
    return out


def _nearest_features(row, fields):
    """Interpretable subset: spatial moments, spectral bands, velocity coupling."""
    out = {}
    for name in fields:
        entry = row["statistics"]["variables"][name]
        for key in ("mean", "std"):
            out[f"{name}/{key}"] = entry.get("moments", {}).get(key)
        spectrum = row["multiscale"]["spectra"][name]
        for label, lo, hi in (("low", 0., .25), ("mid", .25, .5), ("high", .5, 1.)):
            value = None
            if spectrum["status"] == "ok":
                k = np.array(spectrum["k_rad_m"])/spectrum["k_edges_rad_m"][-1]
                mask = (k >= lo) & (k < hi if hi < 1 else k <= hi) & (np.array(spectrum["mode_count"]) > 0)
                if mask.any():
                    value = float(np.sum(np.array(spectrum["shell_power"])[mask]))
            out[f"{name}/shell_power/{label}"] = value
    covariance = row["statistics"]["covariance"]
    if covariance is not None:
        for i, first in enumerate(fields):
            for j in range(i+1, len(fields)):
                value = covariance["correlation"][i][j] if covariance["status"] == "ok" else None
                out[f"correlation/{first}|{fields[j]}"] = value
    comp = row["compressibility"]
    gradient = comp["divcurl"].get("trims", {}).get("0", {})
    for key in ("rms_divergence_s_minus_1", "rms_vorticity_s_minus_1"):
        out[f"divcurl/{key}"] = gradient.get(key)
    out["helmholtz/hermitian_safe_fraction"] = comp["helmholtz_covariance"].get(
        "budgets", {}).get("hermitian_safe_nonzero", {}).get("dilatational_fraction")
    return out


def _compressibility_curves(row):
    h = row["compressibility"]["helmholtz_covariance"]
    if h["status"] != "ok":
        return {}
    curves = {k: ("m^3/s^2", v, h["mode_count"]) for k, v in h["curves"].items()}
    for name in ("longitudinal_fraction_per_shell", "cross_cancellation_per_shell"):
        curves[name] = ("1", h[name], h["mode_count"])
    for sector, entry in h["angular_sectors"].items():
        for key in ("total", "longitudinal", "longitudinal_fraction"):
            curves[f"sector/{sector}/{key}"] = ("1" if key.endswith("fraction") else "m^3/s^2",
                                                entry[key], entry["mode_count"])
    return {name: (unit, h["k_rad_m"], [v if n else None for v, n in zip(values, count, strict=True)])
            for name, (unit, values, count) in curves.items()}


def _compare_compressibility_curves(reference, generated):
    a, b = ([_compressibility_curves(row) for row in pop] for pop in (reference, generated))
    names = sorted(set().union(*(row.keys() for row in a+b)))
    result = {}
    for name in names:
        unit, k, _ = next(row[name] for row in a+b if name in row)
        if any(row[name][:2] != (unit, k) for row in a+b if name in row):
            raise ValueError("incompatible Fourier covariance curve coordinates")
        points = []
        for i in range(len(k)):
            values = [[row[name][2][i] if name in row else None for row in pop] for pop in (a, b)]
            points.append(compare_scalar_observations(*values))
        result[name] = dict(unit=unit, coordinate=k, points=points)
    return result


def evaluate_periodic_hit(reference: Population, generated: Population, grid, *,
                          reference_policy, generated_policy, options=BenchmarkOptions()):
    """Evaluate one case on one physical grid; no training or paired field errors.

    Optional reference-only histogram calibration is an extra reference pass.
    During evaluation retain only descriptors, not full ensemble fields.
    """
    if reference.role != "reference" or generated.role != "generated" or reference.split != generated.split:
        raise ValueError("expected independent reference/generated populations on a common split")
    if len(set(grid.shape)) != 1 or not np.allclose(grid.spacing, grid.spacing[0], rtol=1e-6, atol=0):
        raise ValueError("integrated HIT benchmark requires a cubic unique grid with equal spacing")
    if options.max_lag > min(grid.shape)//2:
        raise ValueError("max_lag exceeds the half-box range")
    if (not options.trims or len(set(options.trims)) != len(options.trims) or any(
            type(t) is not int or t < 0 or 2*t >= min(grid.shape) for t in options.trims)):
        raise ValueError("invalid trims")
    if options.core_trim is not None and (type(options.core_trim) is not int or options.core_trim < 1
                                          or 2*options.core_trim >= min(grid.shape)):
        raise ValueError("invalid core_trim")
    if any(p not in ("keep", "drop_max", "periodic_quotient") for p in (reference_policy, generated_policy)):
        raise ValueError("unknown endpoint policy")
    mesh = Mesh(f"{grid.native_mesh.mesh_id}:unique_view", grid.native_mesh.coordinates[grid.retained],
                node_weights=np.full(len(grid.retained), grid.cell_volume),
                periodic_lengths=grid.native_mesh.periodic_lengths)
    bins, skipped = _reference_bins(reference, grid, reference_policy, mesh, options)
    shells = _shells(grid.shape, grid.spacing, options.num_k_bins)
    case = None

    def collect(pop, policy):
        nonlocal case
        rows = []
        for s in pop:
            signature = _case_signature(s)
            if case is None:
                case = signature
            elif signature != case:
                raise ValueError("incompatible case physical metadata")
            u = _unique_snapshot(s, grid, policy, mesh)
            rows.append(dict(sample_id=s.sample_id, provenance=dict(s.provenance),
                conservative=periodic_conservative_report(s, grid, policy=policy),
                statistics=snapshot_statistics(u, options.fields, bins=bins,
                    spatial_w1_points=options.spatial_w1_points, covariance=options.covariance),
                multiscale=_snapshot(s, grid, policy, options.fields, shells, options.max_lag, True),
                compressibility=snapshot_compressibility_statistics(s, grid, policy=policy,
                    trims=options.trims, core_trim=options.core_trim, num_k_bins=options.num_k_bins)))
        stats = _summarize_statistics(pop, options.fields, [r["statistics"] for r in rows],
                                     covariance=options.covariance)
        multi = _summarize_multiscale(pop, grid, policy, options.fields, shells,
                    [r["multiscale"] for r in rows], options.max_lag, True)
        return rows, stats, multi

    a, astat, amulti = collect(reference, reference_policy)
    b, bstat, bmulti = collect(generated, generated_policy)
    x, y = [[_scalar_descriptors(row) for row in pop] for pop in (a, b)]
    names = sorted(set().union(*(row.keys() for row in x+y)))
    same_policy = reference_policy == generated_policy
    if not same_policy:
        names = [name for name in names if not name.startswith(("stored/", "endpoint/"))]
    scalars = {k: compare_scalar_observations([r.get(k) for r in x], [r.get(k) for r in y]) for k in names}
    nn = [{row["sample_id"]: _nearest_features(row, options.fields) for row in pop} for pop in (a, b)]
    features = list(next(iter(nn[0].values())))
    nearest = nearest_reference_diagnostics(*nn, features=features)
    nearest.update(reference_descriptors=nn[0], generated_descriptors=nn[1])
    statistics_comparison = compare_population_statistics(astat, bstat)
    multiscale_comparison = compare_multiscale_statistics(amulti, bmulti)
    # The per-sample reports are retained once, not repeated in each population summary.
    for section in (astat, bstat, amulti, bmulti):
        section.pop("per_sample")
    return dict(protocol="integrated_periodic_hit_si_v1", case=case, split=reference.split,
        grid=dict(shape=list(grid.shape), spacing_m=list(grid.spacing), volume_m3=grid.volume,
                  source_shape=list(grid.source_shape)), options=asdict(options),
        reference_policy=reference_policy, generated_policy=generated_policy,
        histogram_edges_si=bins, histogram_skipped=skipped,
        stored_comparison_scope="same_policy" if same_policy else "different_endpoint_policies; unique_only",
        reference=dict(population_id=reference.population_id, count=len(a), statistics=astat,
                       multiscale=amulti, per_sample=a),
        generated=dict(population_id=generated.population_id, count=len(b), statistics=bstat,
                       multiscale=bmulti, per_sample=b),
        comparisons=dict(statistics=statistics_comparison, multiscale=multiscale_comparison,
            global_integrals={view: compare_global_integrals(
                [r["conservative"][view] for r in a], [r["conservative"][view] for r in b])
                for view in (("stored", "unique") if same_policy else ("unique",))}, scalars=scalars,
            fourier_covariance=_compare_compressibility_curves(a, b), nearest_reference=nearest))
