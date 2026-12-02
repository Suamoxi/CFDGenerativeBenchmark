"""Reference-standardized nearest-neighbour distances on physical descriptors."""

import numpy as np


def nearest_reference_diagnostics(reference, generated, *, features, normalization_rtol=1e-12, scales=None):
    """Mappings of sample ID -> descriptor mapping; missing entries are unavailable.

    Fit the normalization only on reference rows. Retain all reference rows and
    report generated rows missing active descriptors. No target pairing.
    If scales is supplied, use only its positive finite explicit scales; constant
    reference features can then be retained. The caller must qualify these scales.
    """
    if not np.isfinite(normalization_rtol) or normalization_rtol < 0:
        raise ValueError("normalization_rtol must be finite and nonnegative")
    names = tuple(features)
    if not names or len(set(names)) != len(names):
        raise ValueError("features must be nonempty and unique")
    if scales is not None and (set(scales) - set(names) or any(
            not np.isfinite(s) or s <= 0 for s in scales.values())):
        raise ValueError("explicit descriptor scales must be positive, finite and correspond to features")
    if not reference or not generated:
        raise ValueError("both descriptor populations must be nonempty")
    rid, gid = list(reference), list(generated)
    r, g = (np.array([[row.get(k, np.nan) for k in names] for row in pop.values()],
                     dtype=float) for pop in (reference, generated))
    active, omitted, normalization = [], {}, {}
    for i, name in enumerate(names):
        x = r[:, i]
        if not np.isfinite(x).all():
            omitted[name] = "nonfinite or missing reference descriptor"
            continue
        if scales is None and np.all(x == x[0]):
            omitted[name] = "constant reference descriptor"
            continue
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            mean, std = float(x.mean()), float(x.std())
        if not np.isfinite(mean) or not np.isfinite(std):
            omitted[name] = "unusable reference normalization"
            continue
        if scales is None:
            if std <= 0:
                omitted[name] = "unusable reference normalization"
                continue
            if std <= normalization_rtol * float(np.max(np.abs(x))):
                omitted[name] = "reference variation below relative normalization tolerance"
                continue
            normalization[name] = dict(mean=mean, std=std)
        else:
            if name not in scales:
                omitted[name] = "no qualified descriptor scale"
                continue
            normalization[name] = dict(mean=mean, std=std, scale=float(scales[name]))
        active.append(i)
    result = dict(status="unavailable", reference_count=len(rid), generated_count=len(gid),
                  normalization=normalization, normalization_rtol=normalization_rtol, omitted_features=omitted,
                  generated_unavailable_ids=[], generated_available_count=None, rows=[], summary={},
                  interpretation="held-out descriptor fidelity/coverage; not a memorization test")
    if len(rid) < 2 or not active:
        result["reason"] = "requires two reference realizations and usable finite reference features"
        return result
    mean = np.array([normalization[names[i]]["mean"] for i in active])
    scale_key = "std" if scales is None else "scale"
    std = np.array([normalization[names[i]][scale_key] for i in active])
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        r = (r[:, active]-mean)/std
        g = (g[:, active]-mean)/std
    valid = np.isfinite(g).all(axis=1)
    result["generated_unavailable_ids"] = [sid for sid, ok in zip(gid, valid, strict=True) if not ok]
    result["generated_available_count"] = int(valid.sum())
    if not np.isfinite(r).all() or not valid.any():
        result["reason"] = "no usable generated rows or invalid standardized reference"
        return result
    g, gid = g[valid], [sid for sid, ok in zip(gid, valid, strict=True) if ok]

    def direction(name, left, right, left_ids, right_ids, *, leave_one_out=False):
        distances = []
        rows = []
        # Direct differences avoid cancellation in norm-squared identities.
        # O(N_target * D) working memory, O(N_source * N_target * D) time.
        for i, x in enumerate(left):
            with np.errstate(over="ignore", invalid="ignore"):
                d = np.sqrt(np.mean((right-x)**2, axis=1))
            if leave_one_out:
                d[i] = np.inf
            j = int(np.argmin(d))
            if not np.isfinite(d[j]):
                raise ValueError("nonfinite nearest-reference distance")
            distances.append(float(d[j]))
            rows.append(dict(direction=name, source_id=left_ids[i], nearest_id=right_ids[j],
                             distance=distances[-1]))
        q = np.quantile(distances, [.05, .5, .95])
        return rows, dict(count=len(distances), mean=float(np.mean(distances)),
                          q05=float(q[0]), median=float(q[1]), q95=float(q[2]), max=max(distances))

    for name, a, b, ai, bi in (("generated_to_reference", g, r, gid, rid),
                                ("reference_to_generated", r, g, rid, gid),
                                ("reference_leave_one_out", r, r, rid, rid)):
        try:
            rows, summary = direction(name, a, b, ai, bi, leave_one_out=name == "reference_leave_one_out")
        except ValueError as exc:
            result.update(reason=str(exc), rows=[], summary={})
            return result
        result["rows"].extend(rows)
        result["summary"][name] = summary
    baseline = result["summary"]["reference_leave_one_out"]["mean"]
    for name in ("generated_to_reference", "reference_to_generated"):
        ratio = result["summary"][name]["mean"]/baseline if baseline > 0 else None
        result["summary"][name]["mean_over_reference_loo"] = (
            ratio if ratio is not None and np.isfinite(ratio) else None)
    result["status"] = "available_subset" if not valid.all() else "ok"
    result["count_warning"] = "nearest-neighbour distances depend on target counts and reference dependence"
    return result
