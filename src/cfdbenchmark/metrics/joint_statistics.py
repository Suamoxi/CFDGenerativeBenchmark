"""B2.2c: joint empirical distributions on common physical support."""

import numpy as np

from ..contracts import Population, Snapshot
from .statistics import (
    _correlation, _edges, _field, _finite, _identity, _sample,
    compare_scalar_observations, weighted_covariance,
)


DEFAULT_THERMODYNAMIC_PAIRS = (
    ("rho", "pressure_eos"), ("rho", "temperature_eos"),
    ("pressure_eos", "temperature_eos"),
)
_PROTOCOL = "joint_statistics_si_v1"


def _histogram_record(mass, x_edges, y_edges):
    interior = mass[1:-1, 1:-1]
    with np.errstate(over="ignore", invalid="ignore", divide="ignore", under="ignore"):
        density = _finite(interior / np.diff(x_edges)[:, None] / np.diff(y_edges)[None, :])
    outside = mass[0, :].sum() + mass[-1, :].sum() + mass[1:-1, 0].sum() + mass[1:-1, -1].sum()
    return dict(x_edges=x_edges.tolist(), y_edges=y_edges.tolist(),
                mass_with_tails=mass.tolist(), density=density.tolist(),
                interior_probability=float(interior.sum()), outside_probability=float(outside))


def weighted_joint_histogram(x, y, x_edges, y_edges, weights=None):
    """Probability on a common 2D partition including a tail bin on each end of each axis.

    The matrix axes are x then y. The finite interior bins include their left
    edge; the final interior bin also includes the last edge. Only the finite
    interior has a probability density. No truncation or renormalization.
    """
    x, w = _sample(x, weights)
    y, _ = _sample(y, weights)
    if x.shape != y.shape or np.any(w <= 0):
        raise ValueError("joint histogram requires co-located samples and representable positive weights")
    a, b = _edges(x_edges), _edges(y_edges)
    ix = np.searchsorted(a, x, side="right")
    iy = np.searchsorted(b, y, side="right")
    ix[x == a[-1]] = len(a)-1
    iy[y == b[-1]] = len(b)-1
    shape = (len(a)+1, len(b)+1)
    mass = np.bincount(ix*shape[1]+iy, weights=w, minlength=shape[0]*shape[1]).reshape(shape)
    return _histogram_record(mass, a, b)


def _settings(pairs, bins, measures):
    pairs = [list(pair) if not isinstance(pair, str) else [] for pair in pairs]
    if (not pairs or any(len(pair) != 2 or any(not isinstance(n, str) or not n.strip() or "|" in n
                                            for n in pair) or pair[0] == pair[1] for pair in pairs)
            or len({frozenset(pair) for pair in pairs}) != len(pairs)):
        raise ValueError("joint statistics require unique ordered pairs of distinct named fields")
    measures = list(measures)
    if not measures or any(m not in ("volume", "mass") for m in measures) or len(set(measures)) != len(measures):
        raise ValueError("measures must be a nonempty unique selection of volume and mass")
    names = {name for pair in pairs for name in pair}
    bins = {name: _edges(edges).tolist() for name, edges in (bins or {}).items()}
    if set(bins) - names:
        raise ValueError("histogram edges must correspond to requested pair fields")
    return dict(pairs=pairs, bins=bins, measures=measures)


def reference_joint_bins(reference_statistics, pairs=DEFAULT_THERMODYNAMIC_PAIRS, *,
                         num_bins=64, sigma=10.):
    """Common SI edges from a B1.3 reference-only volume-statistics report.

    Constant or unavailable axes have no automatic edges. Covariance remains
    possible without a histogram. The same edges serve both measures.
    """
    if (reference_statistics.get("protocol") != "weighted_statistics_si_v1"
            or reference_statistics.get("role") != "reference"):
        raise ValueError("expected a B1.3 reference population statistics report")
    if type(num_bins) is not int or num_bins < 1 or not np.isfinite(sigma) or sigma <= 0:
        raise ValueError("positive finite sigma and positive integer num_bins required")
    settings = _settings(pairs, None, ("volume",))
    bins, skipped = {}, {}
    for name in sorted({name for pair in settings["pairs"] for name in pair}):
        mixture = reference_statistics["variables"].get(name, {}).get("mixture")
        if mixture is None or mixture["pooled_std"] <= 0:
            skipped[name] = "unavailable or constant reference mixture"
            continue
        with np.errstate(over="ignore", invalid="ignore"):
            edges = mixture["mean"] + mixture["pooled_std"]*np.linspace(-sigma, sigma, num_bins+1)
            try:
                bins[name] = _edges(edges).tolist()
            except ValueError:
                skipped[name] = "unrepresentable bin edges"
    return bins, skipped


def _case_record(case):
    table = case.metadata.get("eos_table")
    return dict(case_id=case.case_id, eos=case.eos,
                eos_parameters={k: float(v) for k, v in case.eos_parameters.items()},
                eos_table={k: np.asarray(v).tolist() for k, v in table.items()} if table is not None else None,
                regime_parameters={k: float(v) for k, v in case.regime_parameters.items()},
                boundary_conditions=dict(case.boundary_conditions),
                reference_scales={k: float(v) for k, v in case.reference_scales.items()})


def _pair_sample(snapshot, pair, measure):
    x, y = (_field(snapshot, name) for name in pair)
    if x.values.ndim != 1 or y.values.ndim != 1 or x.support != y.support:
        raise ValueError("joint statistics require co-located scalar fields")
    weights = snapshot.mesh.weights(x.support)
    if measure == "mass":
        density = snapshot.fields.get("rho")
        if density is None or density.support != x.support:
            raise ValueError("mass weighting requires co-located density")
        rho = np.asarray(density.values, dtype=np.float64)
        if not np.isfinite(rho).all() or np.any(rho <= 0):
            raise ValueError("mass weighting requires finite positive density everywhere")
        with np.errstate(over="ignore", invalid="ignore", under="ignore"):
            weights = weights*rho
    _, normalized = _sample(x.values, weights)
    if np.any(normalized <= 0):
        raise ValueError("nonrepresentable normalized spatial or mass measure")
    return x, y, weights


def _snapshot(snapshot, settings):
    report = dict(protocol=_PROTOCOL, sample_id=snapshot.sample_id, case=_case_record(snapshot.case),
                  mesh_id=snapshot.mesh.mesh_id, settings=settings, pairs={})
    for pair in settings["pairs"]:
        measures = report["pairs"]["|".join(pair)] = {}
        for measure in settings["measures"]:
            try:
                x, y, weights = _pair_sample(snapshot, pair, measure)
                moments = weighted_covariance(np.column_stack((x.values, y.values)), weights)
                entry = dict(status="ok", units=[x.unit, y.unit], support=x.support,
                             spatial_dimension=snapshot.mesh.coordinates.shape[1], **moments,
                             histogram=None, histogram_reason=None)
                if all(n in settings["bins"] for n in pair):
                    try:
                        entry["histogram"] = weighted_joint_histogram(x.values, y.values,
                            *(settings["bins"][n] for n in pair), weights=weights)
                    except ValueError as exc:
                        entry["histogram_reason"] = str(exc)
                else:
                    entry["histogram_reason"] = "common histogram edges unavailable for one or both fields"
            except ValueError as exc:
                entry = dict(status="unavailable", reason=str(exc))
            measures[measure] = entry
    return report


def snapshot_joint_statistics(snapshot: Snapshot, pairs=DEFAULT_THERMODYNAMIC_PAIRS, *,
                              bins=None, measures=("volume", "mass")):
    """Joint statistics of supplied SI fields; augment with qualified EOS fields first."""
    return _snapshot(snapshot, _settings(pairs, bins, measures))


def _summarize_joint_statistics(population, rows, settings):
    # Retain small per-realization descriptors, not per-realization histograms.
    compact, sums = [], {}
    for row in rows:
        if row["protocol"] != _PROTOCOL or row["settings"] != settings:
            raise ValueError("incompatible joint-statistics settings")
        saved = dict(sample_id=row["sample_id"], mesh_id=row["mesh_id"], case=row["case"], pairs={})
        for key, measures in row["pairs"].items():
            saved["pairs"][key] = {}
            for measure, entry in measures.items():
                descriptor = {k: v for k, v in entry.items() if k != "histogram"}
                hist = entry.get("histogram")
                descriptor["histogram_probabilities"] = None
                if hist is not None:
                    mass = np.asarray(hist["mass_with_tails"], dtype=float)
                    index = (key, measure)
                    if index not in sums:
                        sums[index] = mass.copy()
                    else:
                        sums[index] += mass
                    descriptor["histogram_probabilities"] = {n: hist[n] for n in (
                        "interior_probability", "outside_probability")}
                saved["pairs"][key][measure] = descriptor
        compact.append(saved)
    if tuple(r["sample_id"] for r in compact) != population.sample_ids:
        raise ValueError("joint report sample IDs do not match population")
    case, = _identity(compact, ("case",))
    summary = {}
    for pair in settings["pairs"]:
        key = "|".join(pair)
        summary[key] = {}
        for measure in settings["measures"]:
            entries = [r["pairs"][key][measure] for r in compact]
            valid = [e for e in entries if e["status"] == "ok"]
            hist_count = sum(e["histogram_probabilities"] is not None for e in entries)
            result = dict(total_count=len(entries), available_count=len(valid),
                          unavailable_count=len(entries)-len(valid), histogram_available_count=hist_count,
                          mixture=None, histogram=None)
            if valid:
                units, support, dimension = _identity(valid, ("units", "support", "spatial_dimension"))
                means = weighted_covariance([e["mean"] for e in valid])
                within = _finite(np.mean([e["covariance"] for e in valid], axis=0))
                between = np.asarray(means["covariance"])
                pooled = _finite(within+between)
                result.update(units=units, support=support, spatial_dimension=dimension,
                              mixture=dict(mean=means["mean"], within_snapshot_covariance=within.tolist(),
                                  between_snapshot_covariance=between.tolist(), pooled_covariance=pooled.tolist(),
                                  pooled_correlation=_correlation(pooled)))
                if hist_count:
                    result["histogram"] = _histogram_record(sums[(key, measure)]/hist_count,
                                                            *(_edges(settings["bins"][n]) for n in pair))
            summary[key][measure] = result
    return dict(protocol=_PROTOCOL, population_id=population.population_id, role=population.role,
                split=population.split, case=case, settings=settings, sample_count=len(compact),
                pairs=summary, per_sample=compact)


def population_joint_statistics(population: Population, pairs=DEFAULT_THERMODYNAMIC_PAIRS, *,
                                bins=None, measures=("volume", "mass")):
    """Equal-realization mixture, one field-loading pass; retain aggregate histograms."""
    settings = _settings(pairs, bins, measures)
    return _summarize_joint_statistics(population, (_snapshot(s, settings) for s in population), settings)


def _scope(a, b, na, nb):
    return "unavailable" if not a or not b else "complete" if a == na and b == nb else "available_subset"


def compare_joint_statistics(reference, generated):
    """Unpaired joint histogram TV on the full discrete partition, and covariance comparisons."""
    if (reference.get("protocol") != _PROTOCOL or generated.get("protocol") != _PROTOCOL
            or reference["role"] != "reference" or generated["role"] != "generated"
            or any(reference[k] != generated[k] for k in ("case", "split", "settings"))):
        raise ValueError("comparison requires matching case, EOS, split and joint-statistics settings")
    result = {}
    for key, measures in reference["pairs"].items():
        result[key] = {}
        for measure, a in measures.items():
            b = generated["pairs"][key][measure]
            na, nb = a["total_count"], b["total_count"]
            ac, bc = a["available_count"], b["available_count"]
            ah, bh = a["histogram_available_count"], b["histogram_available_count"]
            out = dict(reference_total=na, generated_total=nb, reference_available=ac,
                       generated_available=bc, reference_histogram_available=ah, generated_histogram_available=bh,
                       scope=_scope(ac, bc, na, nb), histogram_scope=_scope(ah, bh, na, nb),
                       histogram_total_variation=None, marginal_total_variation=None, pooled_covariance_bias=None)
            if ac and bc:
                units, support, dimension = _identity([a,b], ("units", "support", "spatial_dimension"))
                out.update(units=units, support=support, spatial_dimension=dimension,
                           pooled_covariance_bias=_finite(np.asarray(b["mixture"]["pooled_covariance"])
                                              -np.asarray(a["mixture"]["pooled_covariance"])).tolist())
            if ah and bh:
                ha, hb = a["histogram"], b["histogram"]
                _identity([ha,hb], ("x_edges", "y_edges"))
                delta = np.asarray(ha["mass_with_tails"])-np.asarray(hb["mass_with_tails"])
                out["histogram_total_variation"] = float(.5*np.abs(delta).sum())
                out["marginal_total_variation"] = [float(.5*np.abs(delta.sum(axis=i)).sum()) for i in (1,0)]
            rows = [[r["pairs"][key][measure] for r in p["per_sample"]] for p in (reference, generated)]
            out["pearson_correlation"] = compare_scalar_observations(*(
                [r["correlation"][0][1] if r["status"] == "ok" else None for r in group] for group in rows))
            out["outside_probability"] = compare_scalar_observations(*(
                [r["histogram_probabilities"]["outside_probability"] if r["histogram_probabilities"] is not None
                 else None for r in group] for group in rows))
            result[key][measure] = out
    return dict(protocol=_PROTOCOL, case=reference["case"], split=reference["split"],
                settings=reference["settings"], pairs=result)
