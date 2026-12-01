"""B1.3: weighted empirical statistics and unpaired population comparisons."""

from collections.abc import Iterable, Mapping, Sequence

import numpy as np

from ..contracts import Field, Population, Snapshot


def _sample(values, weights=None):
    raw = np.asarray(values)
    if raw.dtype.kind not in "fiu":
        raise ValueError("sample must contain real numeric values")
    x = np.asarray(raw, dtype=np.float64)
    if x.ndim != 1 or not x.size or not np.isfinite(x).all():
        raise ValueError("expected a nonempty finite scalar sample")
    if weights is None:
        return x, np.full(len(x), 1 / len(x))
    raw_w = np.asarray(weights)
    if raw_w.dtype.kind not in "fiu":
        raise ValueError("weights must contain real numeric values")
    w = np.asarray(raw_w, dtype=np.float64)
    if w.shape != x.shape or not np.isfinite(w).all() or np.any(w <= 0):
        raise ValueError("weights must be finite, positive and match the sample")
    total = w.sum()
    if not np.isfinite(total) or total <= 0:
        raise ValueError("invalid total weight")
    return x, w / total


def _finite(result):
    if not np.isfinite(result).all():
        raise ValueError("nonfinite statistical result")
    return result


def weighted_moments(values, weights=None) -> dict:
    """Population moments (ddof=0), with non-excess kurtosis."""
    x, w = _sample(values, weights)
    if x.min() == x.max():
        return dict(mean=float(x[0]), variance=0., std=0., skewness=None, kurtosis=None,
                    min=float(x[0]), max=float(x[0]))
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        mean = float(w @ x)
        centered = x - mean
        variance = float(w @ centered**2)
        std = float(np.sqrt(variance))
        _finite([mean, variance, std])
        z = centered / std if std > 0 else None
        skew = float(w @ z**3) if z is not None else None
        kurt = float(w @ z**4) if z is not None else None
    if skew is not None:
        _finite([skew, kurt])
    return dict(mean=mean, variance=variance, std=std, skewness=skew, kurtosis=kurt,
                min=float(x.min()), max=float(x.max()))


def _sorted_sample(values, weights):
    x, w = _sample(values, weights)
    order = np.argsort(x, kind="stable")
    return x[order], w[order]


def weighted_quantiles(values, probabilities, weights=None) -> np.ndarray:
    """Inverse weighted empirical CDF (not linearly interpolated quantiles)."""
    x, w = _sorted_sample(values, weights)
    p = np.asarray(probabilities, dtype=np.float64)
    if not np.isfinite(p).all() or np.any((p < 0) | (p > 1)):
        raise ValueError("quantile probabilities must be in [0,1]")
    cdf = np.minimum(np.cumsum(w), 1.0)
    cdf[-1] = 1.0
    indices = np.searchsorted(cdf, p, side="left")
    indices = np.where(p == 1, len(x)-1, indices)
    return x[indices]


def _edges(edges):
    e = np.asarray(edges, dtype=np.float64)
    if e.ndim != 1 or len(e) < 2 or not np.isfinite(e).all():
        raise ValueError("histogram needs at least two finite edges")
    if not np.isfinite(np.diff(e)).all() or np.any(np.diff(e) <= 0):
        raise ValueError("histogram edges must be strictly increasing")
    return e


def weighted_histogram(values, edges, weights=None) -> dict:
    """Normalized physical measure in bins; out-of-range mass stays in tails."""
    x, w = _sample(values, weights)
    e = _edges(edges)
    # Use direct bin accumulation rather than subtracting large cumulative sums.
    index = np.searchsorted(e, x, side="right") - 1
    index[x == e[-1]] = len(e)-2
    inside = (index >= 0) & (index < len(e)-1)
    mass = np.bincount(index[inside], weights=w[inside], minlength=len(e)-1)
    below, above = float(w[x < e[0]].sum()), float(w[x > e[-1]].sum())
    density = _finite(mass / np.diff(e))
    return dict(edges=e.tolist(), mass=mass.tolist(), density=density.tolist(),
                below=below, above=above)


def wasserstein_1d(left, right, left_weights=None, right_weights=None) -> float:
    """Exact empirical W1 on the supplied 1D measures, including unequal counts."""
    a, wa = _sorted_sample(left, left_weights)
    b, wb = _sorted_sample(right, right_weights)
    union = np.unique(np.concatenate((a, b)))
    ca = np.r_[0., np.minimum(np.cumsum(wa), 1.)]
    cb = np.r_[0., np.minimum(np.cumsum(wb), 1.)]
    ca[-1] = cb[-1] = 1.
    gap = np.abs(ca[np.searchsorted(a, union[:-1], side="right")]
                 - cb[np.searchsorted(b, union[:-1], side="right")])
    with np.errstate(over="ignore", invalid="ignore"):
        # Zero CDF gap contributes zero, even across a very large interval.
        active = gap > 0
        value = float(np.sum((union[1:][active]-union[:-1][active])*gap[active]))
    return float(_finite(value))


def weighted_covariance(values, weights=None) -> dict:
    """Complete co-located vector sample; no pairwise deletion of invalid nodes."""
    raw = np.asarray(values)
    if raw.dtype.kind not in "fiu":
        raise ValueError("vector sample must contain real numeric values")
    x = np.asarray(raw, dtype=np.float64)
    if x.ndim != 2 or not x.shape[1] or not np.isfinite(x).all():
        raise ValueError("expected finite [nodes, variables] values")
    _, w = _sample(x[:, 0], weights)
    with np.errstate(over="ignore", invalid="ignore"):
        mean = w @ x
        constant = np.all(x == x[:1], axis=0)
        mean[constant] = x[0, constant]
        centered = x - mean
        cov = (centered.T * w) @ centered
    _finite(mean)
    _finite(cov)
    return dict(mean=mean.tolist(), covariance=cov.tolist(), correlation=_correlation(cov))


def _correlation(cov):
    std = np.sqrt(np.diag(cov))
    valid = (std[:, None] > 0) & (std[None, :] > 0)
    result = np.zeros_like(cov)
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        np.divide(cov, std[:, None], out=result, where=valid)
        np.divide(result, std[None, :], out=result, where=valid)
    return [[float(result[i, j]) if valid[i, j] and np.isfinite(result[i, j]) else None
             for j in range(len(std))] for i in range(len(std))]


def _field(snapshot, name):
    # Derived velocity is intentionally taken from conservative fields, never
    # substituted from a differently normalized or independently stored channel.
    if name not in ("u", "v", "w"):
        if name not in snapshot.fields:
            raise ValueError(f"missing field {name}")
        return snapshot.fields[name]
    rho = snapshot.fields.get("rho")
    momentum = snapshot.fields.get({"u": "rhou", "v": "rhov", "w": "rhow"}[name])
    if rho is None or momentum is None or rho.support != momentum.support:
        raise ValueError("velocity requires co-located density and momentum")
    r = np.asarray(rho.values, dtype=np.float64)
    if not np.isfinite(r).all() or np.any(r <= 0):
        raise ValueError("velocity requires finite positive density everywhere")
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        return Field(np.asarray(momentum.values, dtype=np.float64)/r, "m/s", rho.support)


def snapshot_statistics(snapshot: Snapshot, fields: Sequence[str], *,
                        bins: Mapping[str, Sequence[float]] | None = None,
                        quantile_probabilities=(.05, .5, .95),
                        spatial_w1_points: int = 0, covariance: bool = True) -> dict:
    """Per-field SI descriptors on the supplied support and explicit weights.

    Optional midpoint-quantile representatives approximate each spatial CDF;
    their count is fixed per realization, independent of node count.
    """
    names = tuple(fields)
    if not names or len(set(names)) != len(names):
        raise ValueError("fields must be nonempty and unique")
    if type(spatial_w1_points) is not int or spatial_w1_points < 0:
        raise ValueError("spatial_w1_points must be a nonnegative integer")
    probs = np.asarray(quantile_probabilities, dtype=float)
    if probs.ndim != 1 or not np.isfinite(probs).all() or np.any((probs < 0) | (probs > 1)):
        raise ValueError("invalid quantile probabilities")
    bins = {name: _edges(edges) for name, edges in (bins or {}).items()}
    if set(bins) - set(names):
        raise ValueError("histogram bins must correspond to requested fields")
    report = dict(sample_id=snapshot.sample_id, case_id=snapshot.case.case_id,
                  mesh_id=snapshot.mesh.mesh_id, variables={})
    resolved = {}
    for name in names:
        try:
            f = _field(snapshot, name)
            if f.values.ndim != 1:
                raise ValueError("statistics require scalar fields")
            weights = snapshot.mesh.weights(f.support)
            moments = weighted_moments(f.values, weights)
            p = (np.arange(spatial_w1_points)+.5)/spatial_w1_points if spatial_w1_points else []
            quantiles = weighted_quantiles(f.values, np.r_[probs, p], weights)
            report["variables"][name] = dict(status="ok", unit=f.unit, support=f.support,
                moments=moments, quantile_probabilities=probs.tolist(),
                quantiles=quantiles[:len(probs)].tolist(),
                histogram=weighted_histogram(f.values, bins[name], weights) if name in bins else None,
                spatial_w1_representatives=quantiles[len(probs):].tolist())
            resolved[name] = f
        except ValueError as exc:
            report["variables"][name] = dict(status="unavailable", reason=str(exc))
    report["covariance"] = None
    if covariance:
        try:
            if len(resolved) != len(names) or len({f.support for f in resolved.values()}) != 1:
                raise ValueError("covariance requires all requested fields on common support")
            support = resolved[names[0]].support
            result = weighted_covariance(np.column_stack([resolved[n].values for n in names]),
                                         snapshot.mesh.weights(support))
            report["covariance"] = dict(status="ok", fields=list(names), support=support,
                                         units=[resolved[n].unit for n in names], **result)
        except ValueError as exc:
            report["covariance"] = dict(status="unavailable", reason=str(exc))
    return report


def _scalar_summary(values):
    available = [float(v) for v in values if v is not None]
    result = dict(total_count=len(values), available_count=len(available),
                  unavailable_count=len(values)-len(available), moments=None, quantiles=None)
    if available:
        result["moments"] = weighted_moments(available)
        result["quantiles"] = weighted_quantiles(available, (.05, .5, .95)).tolist()
    return result


def _identity(records, keys):
    first = tuple(records[0][key] for key in keys)
    if any(tuple(r[key] for key in keys) != first for r in records[1:]):
        raise ValueError(f"incompatible statistical metadata: {keys}")
    return first


def population_statistics(population: Population, fields: Sequence[str], **kwargs) -> dict:
    """Equal-realization mixture; process each snapshot once, retain descriptors."""
    names = tuple(fields)
    rows = [snapshot_statistics(s, names, **kwargs) for s in population]
    return _summarize_statistics(population, names, rows, covariance=kwargs.get("covariance", True))


def _summarize_statistics(population, names, rows, *, covariance=True):
    """Aggregate already evaluated snapshots without another field-loading pass."""
    case_id, = _identity(rows, ("case_id",))
    summary = {}
    for name in names:
        all_rows = [r["variables"][name] for r in rows]
        valid = [r for r in all_rows if r["status"] == "ok"]
        result = dict(total_count=len(rows), available_count=len(valid),
                      unavailable_count=len(rows)-len(valid), mixture=None)
        if valid:
            unit, support = _identity(valid, ("unit", "support"))
            means = np.array([r["moments"]["mean"] for r in valid])
            within = float(np.mean([r["moments"]["variance"] for r in valid]))
            between = weighted_moments(means)["variance"]
            _finite([within, between, within+between])
            result.update(unit=unit, support=support, mixture=dict(
                mean=float(weighted_moments(means)["mean"]), within_snapshot_variance=within,
                between_snapshot_variance=between, pooled_variance=within+between,
                pooled_std=float(np.sqrt(within+between))))
            result["snapshot_statistics"] = {
                k: _scalar_summary([r["moments"][k] if r["status"] == "ok" else None
                                    for r in all_rows])
                for k in ("mean", "std", "skewness", "kurtosis", "min", "max")}
            hist = [r["histogram"] for r in valid if r["histogram"] is not None]
            if hist:
                edges, = _identity(hist, ("edges",))
                result["histogram"] = dict(edges=edges,
                    mass=np.mean([h["mass"] for h in hist], axis=0).tolist(),
                    density=np.mean([h["density"] for h in hist], axis=0).tolist(),
                    below=float(np.mean([h["below"] for h in hist])),
                    above=float(np.mean([h["above"] for h in hist])))
        summary[name] = result
    cov_rows = [r["covariance"] for r in rows if r["covariance"] is not None
                and r["covariance"]["status"] == "ok"]
    cov = None
    if covariance:
        cov = dict(total_count=len(rows), available_count=len(cov_rows),
                   unavailable_count=len(rows)-len(cov_rows), mixture=None)
        if cov_rows:
            order, units, support = _identity(cov_rows, ("fields", "units", "support"))
            within = np.mean([r["covariance"] for r in cov_rows], axis=0)
            between = np.asarray(weighted_covariance([r["mean"] for r in cov_rows])["covariance"])
            pooled = _finite(within+between)
            cov.update(fields=order, units=units, support=support, mixture=dict(
                within_snapshot_covariance=within.tolist(), between_snapshot_covariance=between.tolist(),
                pooled_covariance=pooled.tolist(), pooled_correlation=_correlation(pooled)))
    return dict(protocol="weighted_statistics_si_v1", population_id=population.population_id,
                role=population.role, split=population.split, case_id=case_id,
                sample_count=len(rows), variables=summary, covariance=cov, per_sample=rows)


def compare_scalar_observations(reference: Iterable[float | None],
                                generated: Iterable[float | None]) -> dict:
    """Unpaired exact scalar W1; explicitly label comparisons on available subsets."""
    a, b = list(reference), list(generated)
    ref, gen = _scalar_summary(a), _scalar_summary(b)
    out = dict(reference=ref, generated=gen, scope="unavailable", mean_bias=None,
               wasserstein_1=None, wasserstein_over_reference_std=None)
    if ref["available_count"] and gen["available_count"]:
        x, y = [v for v in a if v is not None], [v for v in b if v is not None]
        w1 = wasserstein_1d(x, y)
        std = ref["moments"]["std"]
        out.update(scope="available_subset" if ref["unavailable_count"] or gen["unavailable_count"]
                   else "complete", mean_bias=float(_finite(gen["moments"]["mean"]-ref["moments"]["mean"])),
                   wasserstein_1=w1,
                   wasserstein_over_reference_std=float(_finite(w1/std)) if std > 0 else None)
    return out


def compare_population_statistics(reference: dict, generated: dict) -> dict:
    """Compare independent populations, with exact descriptor and approximate spatial W1."""
    if (reference["role"] != "reference" or generated["role"] != "generated"
            or reference["case_id"] != generated["case_id"] or reference["split"] != generated["split"]
            or reference["protocol"] != "weighted_statistics_si_v1"
            or generated["protocol"] != reference["protocol"]
            or set(reference["variables"]) != set(generated["variables"])):
        raise ValueError("comparison requires matching case, split, protocol and fields")
    results = {}
    for name, a in reference["variables"].items():
        b = generated["variables"][name]
        ra = [r["variables"][name] for r in reference["per_sample"]]
        rb = [r["variables"][name] for r in generated["per_sample"]]
        out = dict(spatial_wasserstein_approx=None, histogram_total_variation=None)
        if a["available_count"] and b["available_count"]:
            _identity([a, b], ("unit", "support"))
            out["unit"] = a["unit"]
            out["scope"] = ("available_subset" if a["unavailable_count"] or b["unavailable_count"]
                            else "complete")
            xa = [r["spatial_w1_representatives"] for r in ra if r["status"] == "ok"]
            xb = [r["spatial_w1_representatives"] for r in rb if r["status"] == "ok"]
            sizes = {len(x) for x in xa+xb}
            if len(sizes) != 1:
                raise ValueError("spatial W1 requires the same representatives per realization")
            m = sizes.pop()
            if m:
                w1 = wasserstein_1d(np.concatenate(xa), np.concatenate(xb))
                std = a["mixture"]["pooled_std"]
                out["spatial_wasserstein_approx"] = dict(value=w1, points_per_realization=m,
                    method="equal_realization_midpoint_quantiles",
                    over_reference_pooled_std=float(_finite(w1/std)) if std > 0 else None)
            ha, hb = a.get("histogram"), b.get("histogram")
            if (ha is None) != (hb is None):
                raise ValueError("histogram availability differs")
            if ha is not None:
                _identity([ha, hb], ("edges",))
                pa, pb = (np.r_[h["below"], h["mass"], h["above"]] for h in (ha, hb))
                out["histogram_total_variation"] = float(.5*np.abs(pa-pb).sum())
        else:
            out["scope"] = "unavailable"
        out["snapshot_comparisons"] = {key: compare_scalar_observations(
            [r["moments"][key] if r["status"] == "ok" else None for r in ra],
            [r["moments"][key] if r["status"] == "ok" else None for r in rb])
            for key in ("mean", "std", "skewness", "kurtosis", "min", "max")}
        results[name] = out
    ca, cb = reference["covariance"], generated["covariance"]
    covariance = None
    if (ca is None) != (cb is None):
        raise ValueError("covariance request differs")
    if ca is not None:
        covariance = dict(reference_available=ca["available_count"],
                          generated_available=cb["available_count"],
                          reference_total=ca["total_count"], generated_total=cb["total_count"],
                          scope="unavailable", pooled_covariance_bias=None)
        if ca["available_count"] and cb["available_count"]:
            order, units, support = _identity([ca, cb], ("fields", "units", "support"))
            bias = _finite(np.asarray(cb["mixture"]["pooled_covariance"])
                           - np.asarray(ca["mixture"]["pooled_covariance"]))
            covariance.update(fields=order, units=units, support=support,
                              scope="available_subset" if ca["unavailable_count"] or cb["unavailable_count"]
                              else "complete", pooled_covariance_bias=bias.tolist())
    return dict(case_id=reference["case_id"], split=reference["split"], variables=results,
                covariance=covariance)


def compare_global_integrals(reference_reports, generated_reports) -> dict:
    """Compare B1.2 reports on one explicitly chosen stored or unique view."""
    a, b = list(reference_reports), list(generated_reports)
    if not a or not b:
        raise ValueError("both report populations must be nonempty")
    case_id, protocol = _identity(a+b, ("case_id", "protocol"))
    if protocol != "conservative_si_v1":
        raise ValueError("expected B1.2 conservative reports, not a periodic wrapper")
    for rows in (a, b):
        if len({r["sample_id"] for r in rows}) != len(rows):
            raise ValueError("duplicate sample IDs in report population")
    keys = ("mass_kg", "Px_kg_m_s", "Py_kg_m_s", "Pz_kg_m_s", "energy_J",
            "kinetic_energy_J", "internal_energy_J")
    return dict(case_id=case_id, integrals_si={key: compare_scalar_observations(
        [r.get("integrals_si", {}).get(key, {}).get("value") for r in a],
        [r.get("integrals_si", {}).get(key, {}).get("value") for r in b]) for key in keys})
