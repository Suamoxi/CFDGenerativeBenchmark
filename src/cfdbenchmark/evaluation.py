"""Integrated offline periodic HIT benchmark on independent populations."""

from dataclasses import asdict, dataclass, replace
from typing import Literal
import numpy as np

from .contracts import CONSERVATIVE_UNITS, Field, Mesh, Population
from . import b2, b3, b4
from .metrics.joint_statistics import _summarize_joint_statistics
from .metrics.compressibility import snapshot_compressibility_statistics
from .metrics.conservative import periodic_conservative_report
from .metrics.multiscale import (
    _shells, _snapshot, _summarize_multiscale, _validate_mesh, compare_multiscale_statistics,
)
from .metrics.refinement import (
    DEFAULT_BANDS, DEFAULT_FLOOR, refine_report, validate_refinement_options,
)
from .metrics.spectral_binning import resolve_spectral_binning, validate_spectral_bin_count
from .metrics.statistics import (
    _summarize_statistics, compare_global_integrals, compare_population_statistics,
    compare_scalar_observations, snapshot_statistics,
)


@dataclass(frozen=True)
class BenchmarkOptions:
    fields: tuple[str, ...] = (*CONSERVATIVE_UNITS, "u", "v", "w")
    num_k_bins: int | Literal["auto"] = "auto"
    max_lag: int = 8
    trims: tuple[int, ...] = (0,)
    core_trim: int | None = None
    histogram_bins: int = 200
    histogram_sigma: float = 10.
    spatial_w1_points: int = 2048
    covariance: bool = True
    spectral_band_edges: tuple[float, ...] = DEFAULT_BANDS
    descriptor_relative_floor: float = DEFAULT_FLOOR
    enable_b2: bool = False
    joint_histogram_bins: int = 64
    enable_b3: bool = False
    enable_b4: bool = False
    b4_filters: tuple[tuple[str, float], ...] = ()

    def __post_init__(self):
        if isinstance(self.fields, str):
            raise ValueError("fields must be a sequence of names")
        object.__setattr__(self, "fields", tuple(self.fields))
        object.__setattr__(self, "trims", tuple(self.trims))
        edges = validate_refinement_options(self.spectral_band_edges, self.descriptor_relative_floor)
        object.__setattr__(self, "spectral_band_edges", edges)
        if (not self.fields or len(set(self.fields)) != len(self.fields)
                or any(not isinstance(x, str) or not x or x == "velocity_energy" for x in self.fields)):
            raise ValueError("invalid benchmark fields")
        validate_spectral_bin_count(self.num_k_bins)
        for name, minimum in (("max_lag", 1), ("histogram_bins", 0),
                              ("spatial_w1_points", 0), ("joint_histogram_bins", 0)):
            value = getattr(self, name)
            if type(value) is not int or value < minimum:
                raise ValueError(f"invalid {name}")
        if not np.isfinite(self.histogram_sigma) or self.histogram_sigma <= 0:
            raise ValueError("histogram_sigma must be positive and finite")
        if type(self.covariance) is not bool:
            raise ValueError("covariance must be boolean")
        if type(self.enable_b2) is not bool:
            raise ValueError("enable_b2 must be boolean")
        if type(self.enable_b3) is not bool:
            raise ValueError("enable_b3 must be boolean")
        if self.enable_b3 and not self.enable_b2:
            raise ValueError("enable_b3 requires enable_b2")
        if type(self.enable_b4) is not bool:
            raise ValueError("enable_b4 must be boolean")
        filters = b4.validate_filters(self.b4_filters)
        object.__setattr__(self, "b4_filters", filters)
        if self.enable_b4 and not self.enable_b2:
            raise ValueError("enable_b4 requires enable_b2")
        if bool(filters) != self.enable_b4:
            raise ValueError("enable_b4 requires nonempty b4_filters; disabled B4 requires empty b4_filters")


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


def _calibrated_bins(baseline, names, count, sigma):
    if not count:
        return {}, {}
    bins, skipped = {}, {}
    for name in names:
        mix = baseline["variables"][name]["mixture"]
        if mix is None or mix["pooled_std"] <= 0:
            skipped[name] = "unavailable or constant reference mixture"
            continue
        with np.errstate(over="ignore", invalid="ignore"):
            e = mix["mean"]+mix["pooled_std"]*np.linspace(-sigma, sigma, count+1)
        if not np.isfinite(e).all() or not np.isfinite(np.diff(e)).all() or np.any(np.diff(e) <= 0):
            skipped[name] = "unrepresentable bin edges"
        else:
            bins[name] = e.tolist()
    return bins, skipped


def _reference_bins(reference, grid, policy, mesh, options, validate_case, filters):
    """One shared reference-only pass for both marginal and joint bin calibration."""
    rows, thermo_rows, gradient_rows = [], [], []
    filter_rows = {key: [] for key in filters}
    need_b2 = options.enable_b2 and (options.histogram_bins or options.joint_histogram_bins)
    need_b3 = options.enable_b3 and options.histogram_bins
    if options.histogram_bins or need_b2:
        for s in reference:
            validate_case(s)
            u = _unique_snapshot(s, grid, policy, mesh)
            if options.histogram_bins:
                rows.append(snapshot_statistics(u, options.fields, quantile_probabilities=(), covariance=False))
            if need_b2:
                augmented = b2.augment_for_b2(u)
                thermo_rows.append(snapshot_statistics(augmented, b2.CALIBRATION_FIELDS,
                                                        quantile_probabilities=(), covariance=False))
                if need_b3:
                    gradient_rows.append(b3.snapshot_b3(u, augmented, grid, calibrating=True)["statistics"])
                if filters and options.histogram_bins:
                    for key, row in b4.snapshot_b4(u, augmented, grid, filters, calibrating=True):
                        filter_rows[key].append(row)
    baseline = _summarize_statistics(reference, options.fields, rows, covariance=False) if rows else None
    bins, skipped = _calibrated_bins(baseline, options.fields, options.histogram_bins, options.histogram_sigma)
    calibration = None
    if options.enable_b2:
        baseline = (_summarize_statistics(reference, b2.CALIBRATION_FIELDS, thermo_rows, covariance=False)
                    if thermo_rows else None)
        edges, omitted = _calibrated_bins(baseline, b2.THERMODYNAMIC_FIELDS,
                                          options.histogram_bins, options.histogram_sigma)
        calibration = b2.calibration_settings(baseline, edges, omitted, options)
    gradient_calibration = None
    if options.enable_b3:
        baseline = (_summarize_statistics(reference, b3.FIELDS, gradient_rows, covariance=False)
                    if gradient_rows else None)
        edges, omitted = _calibrated_bins(baseline, b3.FIELDS, options.histogram_bins, options.histogram_sigma)
        gradient_calibration = dict(edges_si=edges, skipped=omitted)
    filter_calibration = {}
    for key, rows_at_scale in filter_rows.items():
        baseline = (_summarize_statistics(reference, b4.FIELDS, rows_at_scale, covariance=False)
                    if rows_at_scale else None)
        edges, omitted = _calibrated_bins(baseline, b4.FIELDS, options.histogram_bins, options.histogram_sigma)
        filter_calibration[key] = dict(edges_si=edges, skipped=omitted)
    return bins, skipped, calibration, gradient_calibration, filter_calibration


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
    spectral_binning = resolve_spectral_binning(grid.shape, grid.spacing, options.num_k_bins)
    options = replace(options, num_k_bins=spectral_binning["resolved_num_k_bins"])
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
    shells = _shells(grid.shape, grid.spacing, options.num_k_bins)
    filters = b4.prepare_filters(grid, options.b4_filters)
    case = None

    def validate_case(s):
        nonlocal case
        signature = _case_signature(s)
        if options.enable_b2:
            signature.update(b2.case_eos_metadata(s.case))
        if options.enable_b3:
            b3.validate_source_fields(s)
            signature["transport"] = b3.case_transport(s.case)
        if options.enable_b4:
            b4.validate_source_fields(s)
        if case is None:
            case = signature
        elif signature != case:
            raise ValueError("incompatible case physical metadata")

    bins, skipped, calibration, gradient_calibration, filter_calibration = _reference_bins(
        reference, grid, reference_policy, mesh, options, validate_case, filters)

    def collect(pop, policy):
        rows, b2_rows, b3_rows = [], [], []
        b4_rows = {key: [] for key in filters}

        def process():
            for s in pop:
                validate_case(s)
                u = _unique_snapshot(s, grid, policy, mesh)
                rows.append(dict(sample_id=s.sample_id, provenance=dict(s.provenance),
                    conservative=periodic_conservative_report(s, grid, policy=policy),
                    statistics=snapshot_statistics(u, options.fields, bins=bins,
                        spatial_w1_points=options.spatial_w1_points, covariance=options.covariance),
                    multiscale=_snapshot(s, grid, policy, options.fields, shells, options.max_lag, True),
                    compressibility=snapshot_compressibility_statistics(s, grid, policy=policy,
                        trims=options.trims, core_trim=options.core_trim, num_k_bins=options.num_k_bins)))
                if options.enable_b2:
                    augmented = b2.augment_for_b2(u) if options.enable_b3 or options.enable_b4 else None
                    extra, joint = b2.snapshot_b2(s, u, grid, policy, shells, options, calibration, augmented=augmented)
                    b2_rows.append(extra)
                    if options.enable_b3:
                        b3_rows.append(b3.snapshot_b3(u, augmented, grid, bins=gradient_calibration["edges_si"],
                                                     spatial_w1_points=options.spatial_w1_points))
                    if options.enable_b4:
                        for key, row in b4.snapshot_b4(u, augmented, grid, filters,
                                calibration=filter_calibration, spatial_w1_points=options.spatial_w1_points,
                                fine_report=extra["thermodynamics"]["unique"]):
                            b4_rows[key].append(row)
                    yield joint

        extra = None
        if options.enable_b2:
            joint = _summarize_joint_statistics(pop, process(), calibration["joint_settings"])
            extra = b2.summarize_b2(pop, b2_rows, joint, grid, shells, options)
        else:
            for _ in process():
                pass
        stats = _summarize_statistics(pop, options.fields, [r["statistics"] for r in rows],
                                     covariance=options.covariance)
        multi = _summarize_multiscale(pop, grid, policy, options.fields, shells,
                    [r["multiscale"] for r in rows], options.max_lag, True)
        return rows, stats, multi, extra, b3_rows, b4_rows

    a, astat, amulti, ab2, ab3, ab4 = collect(reference, reference_policy)
    b, bstat, bmulti, bb2, bb3, bb4 = collect(generated, generated_policy)
    x, y = [[_scalar_descriptors(row) for row in pop] for pop in (a, b)]
    names = sorted(set().union(*(row.keys() for row in x+y)))
    same_policy = reference_policy == generated_policy
    if not same_policy:
        names = [name for name in names if not name.startswith(("stored/", "endpoint/"))]
    scalars = {k: compare_scalar_observations([r.get(k) for r in x], [r.get(k) for r in y]) for k in names}
    statistics_comparison = compare_population_statistics(astat, bstat)
    multiscale_comparison = compare_multiscale_statistics(amulti, bmulti)
    # The per-sample reports are retained once, not repeated in each population summary.
    for section in (astat, bstat, amulti, bmulti):
        section.pop("per_sample")
    report = dict(protocol="integrated_periodic_hit_si_v1", case=case, split=reference.split,
        grid=dict(shape=list(grid.shape), spacing_m=list(grid.spacing), volume_m3=grid.volume,
                  source_shape=list(grid.source_shape)), options=asdict(options),
        spectral_binning=spectral_binning,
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
            fourier_covariance=_compare_compressibility_curves(a, b)))
    if options.enable_b2:
        report["b2"] = b2.finalize_b2(ab2, bb2, case, calibration, same_policy, options.spectral_band_edges)
    if options.enable_b3:
        report["b3"] = b3.finalize_b3(reference, generated, ab3, bb3, case, gradient_calibration)
    if options.enable_b4:
        report["b4"] = b4.finalize_b4(reference, generated, ab4, bb4, case, filters, filter_calibration)
    return refine_report(report, band_edges=options.spectral_band_edges,
                         relative_floor=options.descriptor_relative_floor)
