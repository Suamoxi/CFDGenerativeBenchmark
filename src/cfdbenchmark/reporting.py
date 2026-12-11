"""Portable JSON/CSV outputs and optional scientific plots; no model dependencies."""

import csv
import json
from pathlib import Path

import numpy as np


def _csv(path, fields, rows):
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _comparison_row(name, result):
    a, b = result["reference"], result["generated"]
    return dict(observable=name, reference_total=a["total_count"],
                generated_total=b["total_count"], reference_available=a["available_count"],
                generated_available=b["available_count"],
                reference_mean=a["moments"]["mean"] if a["moments"] is not None else None,
                generated_mean=b["moments"]["mean"] if b["moments"] is not None else None,
                scope=result["scope"], mean_bias=result["mean_bias"],
                wasserstein_1=result["wasserstein_1"],
                wasserstein_over_reference_std=result["wasserstein_over_reference_std"])


def write_report(report, output_dir, *, plots=False):
    """Never overwrite an existing directory. summary.json is the completion marker."""
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=False)
    comp = report["comparisons"]
    rows = [_comparison_row(k, v) for k, v in comp["scalars"].items()]
    for view, entries in comp["global_integrals"].items():
        rows.extend(_comparison_row(f"{view}/integral/{k}", v)
                    for k, v in entries["integrals_si"].items())
    for name, entries in comp["statistics"]["variables"].items():
        rows.extend(_comparison_row(f"statistics/{name}/{k}", v)
                    for k, v in entries["snapshot_comparisons"].items())
    columns = ("observable", "reference_total", "generated_total", "reference_available",
               "generated_available", "reference_mean", "generated_mean", "scope", "mean_bias",
               "wasserstein_1", "wasserstein_over_reference_std")
    _csv(output/"scalar_comparisons.csv", columns, rows)
    curves = []
    for name, entry in comp["multiscale"]["curves"].items():
        if entry["points"] is None:
            curves.append(dict(observable=name, reference_total=entry["reference_total"],
                generated_total=entry["generated_total"], reference_available=0,
                generated_available=0, scope="unavailable"))
            continue
        for i, point in enumerate(entry["points"]):
            curves.append(dict(observable=name, unit=entry["unit"], coordinate=entry["coordinate"][i],
                coordinate_unit="rad/m" if name.startswith("spectrum/") else "m",
                reference_mean=report["reference"]["multiscale"]["curves"][name]["points"][i]["mean"]
                    if report["reference"]["multiscale"]["curves"][name]["points"] is not None else None,
                generated_mean=report["generated"]["multiscale"]["curves"][name]["points"][i]["mean"]
                    if report["generated"]["multiscale"]["curves"][name]["points"] is not None else None,
                reference_total=entry["reference_total"], generated_total=entry["generated_total"],
                **point))
    for name, entry in comp["fourier_covariance"].items():
        for i, point in enumerate(entry["points"]):
            row = _comparison_row(f"fourier_covariance/{name}", point)
            row = {k: v for k, v in row.items() if k not in (
                "wasserstein_over_reference_std",)}
            curves.append(dict(unit=entry["unit"], coordinate=entry["coordinate"][i], coordinate_unit="rad/m", **row))
    _csv(output/"curve_comparisons.csv", ("observable", "unit", "coordinate", "coordinate_unit", "reference_total",
        "generated_total", "reference_available", "generated_available", "reference_mean",
        "generated_mean", "mean_bias", "wasserstein_1",
        "scope"), curves)
    nearest = comp["nearest_reference"]["groups"]
    _csv(output/"nearest_reference.csv", ("group", "direction", "source_id", "nearest_id", "distance"),
         (dict(group=group, **row) for group, entry in nearest.items() for row in entry["rows"]))
    _csv(output/"zero_mode_comparisons.csv", (*columns, "unit", "physical_scale_si",
         "mean_bias_over_physical_scale", "wasserstein_over_physical_scale"),
         (dict(_comparison_row(name, entry), **{key: entry[key] for key in
            ("unit", "physical_scale_si", "mean_bias_over_physical_scale", "wasserstein_over_physical_scale")})
          for name, entry in comp["zero_modes"]["observables"].items()))
    _csv(output/"spectral_band_comparisons.csv", (*columns, "unit", "support", "band",
         "lower_fraction", "upper_fraction", "k_cutoff_rad_m", "mode_count", "shell_indices"),
         (dict(_comparison_row(name, entry), **{key: entry[key] for key in
            ("unit", "support", "band", "lower_fraction", "upper_fraction", "k_cutoff_rad_m", "mode_count", "shell_indices")})
          for name, entry in comp["spectral_bands"]["observables"].items()))
    histograms = []
    for role in ("reference", "generated"):
        for name, entry in report[role]["statistics"]["variables"].items():
            if "histogram" not in entry:
                continue
            h = entry["histogram"]
            for i, mass in enumerate(h["mass"]):
                histograms.append(dict(role=role, field=name, unit=entry["unit"],
                    available_count=entry["available_count"], total_count=entry["total_count"],
                    bin_type="interior", lower=h["edges"][i], upper=h["edges"][i+1],
                    probability=mass, density=h["density"][i]))
            for kind, lower, upper in (("below", None, h["edges"][0]), ("above", h["edges"][-1], None)):
                histograms.append(dict(role=role, field=name, unit=entry["unit"], bin_type=kind,
                                       available_count=entry["available_count"], total_count=entry["total_count"],
                                       lower=lower, upper=upper, probability=h[kind], density=None))
    _csv(output/"histograms.csv", ("role", "field", "unit", "available_count", "total_count", "bin_type", "lower", "upper",
                                  "probability", "density"), histograms)
    if "b2" in report:
        _write_b2(report["b2"], output, columns)
    if "b3" in report:
        _write_b3(report["b3"], output, columns)
    if "b4" in report:
        _write_b4(report["b4"], output, columns)
    if "b45" in report:
        _write_b45(report["b45"], output)
    if plots:
        _plots(report, output/"plots")
        if "b2" in report:
            _plots_b2(report["b2"], output/"plots")
        if "b3" in report:
            _plots_b3(report["b3"], output/"plots")
        if "b4" in report:
            _plots_b4(report["b4"], output/"plots")
    with (output/"summary.json.tmp").open("w", encoding="utf-8") as handle:
        json.dump(report, handle, allow_nan=False, separators=(",", ":"))
        handle.write("\n")
    (output/"summary.json.tmp").rename(output/"summary.json")
    return output


def _plots(report, output):
    # Import the optional dependency only when plots are requested.
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg

    output.mkdir()

    def figure():
        fig = Figure(figsize=(6.4, 4.2), layout="constrained")
        FigureCanvasAgg(fig)
        return fig, fig.subplots()

    for i, name in enumerate(report["options"]["fields"]):
        fig, ax = figure()
        available = False
        for role in ("reference", "generated"):
            h = report[role]["statistics"]["variables"][name].get("histogram")
            if h is None:
                continue
            available = True
            ax.stairs(h["density"], h["edges"], label=f"{role} (tails {h['below']+h['above']:.2g})")
        if available:
            unit = next(report[role]["statistics"]["variables"][name]["unit"]
                        for role in ("reference", "generated")
                        if "unit" in report[role]["statistics"]["variables"][name])
            ax.set(xlabel=f"{name} [{unit}]", ylabel="Probability density")
            ax.legend()
            fig.savefig(output/f"pdf_{i:02d}.png", dpi=150)
    for i, name in enumerate(report["reference"]["multiscale"]["curves"]):
        fig, ax = figure()
        available = False
        unit = None
        for role in ("reference", "generated"):
            entry = report[role]["multiscale"]["curves"][name]
            if entry["points"] is None:
                continue
            x = np.asarray(entry["coordinate"])
            y = np.array([p["mean"] for p in entry["points"]], dtype=float)
            q = np.array([p["quantiles_05_50_95"] or [np.nan]*3 for p in entry["points"]])
            if not np.isfinite(y).any():
                continue
            available = True
            unit = entry["unit"]
            line, = ax.plot(x, y, label=role)
            ax.fill_between(x, q[:, 0], q[:, 2], alpha=.15, color=line.get_color())
        if available:
            ax.set(xlabel="Angular wavenumber [rad/m]" if name.startswith("spectrum/") else "Separation [m]",
                   ylabel=f"{name} [{unit}]")
            ax.legend()
            fig.savefig(output/f"curve_{i:02d}.png", dpi=150)
    for name in ("longitudinal", "transverse", "longitudinal_diagonal",
                 "longitudinal_cross", "longitudinal_fraction_per_shell"):
        entry = report["comparisons"]["fourier_covariance"].get(name)
        if entry is None:
            continue
        fig, ax = figure()
        for role in ("reference", "generated"):
            y = [p[role]["moments"]["mean"] if p[role]["moments"] is not None else np.nan
                 for p in entry["points"]]
            if np.isfinite(y).any():
                ax.plot(entry["coordinate"], y, label=role)
        if ax.lines:
            ax.set(xlabel="Angular wavenumber [rad/m]", ylabel=f"{name} [{entry['unit']}]")
            ax.legend()
            fig.savefig(output/f"fourier_{name}.png", dpi=150)
    for group, entry in report["comparisons"]["nearest_reference"]["groups"].items():
        rows = entry["rows"]
        if not rows:
            continue
        fig, ax = figure()
        for direction in sorted({r["direction"] for r in rows}):
            d = np.sort([r["distance"] for r in rows if r["direction"] == direction])
            ax.step(d, np.arange(1, len(d)+1)/len(d), where="post", label=direction)
        ax.set(title=group, xlabel="Scaled RMS descriptor distance", ylabel="Empirical CDF")
        ax.legend(fontsize=8)
        fig.savefig(output/f"nearest_reference_{group}.png", dpi=150)


def _write_b2(report, output, columns):
    comp = report["comparisons"]
    rows = [dict(_comparison_row(name, result), unit=result["unit"])
            for name, result in comp["scalars"].items()]
    marginal_rows = []
    for name, entry in comp["thermodynamic_statistics"]["variables"].items():
        a, b = (report[role]["thermodynamic_statistics"]["variables"][name]
                for role in ("reference", "generated"))
        unit = a.get("unit", b.get("unit"))
        rows.extend(dict(_comparison_row(f"thermodynamic_statistics/{name}/{key}", value),
                         unit="1" if key in ("skewness", "kurtosis") else unit)
                    for key, value in entry["snapshot_comparisons"].items())
        w1 = entry["spatial_wasserstein_approx"] or {}
        marginal_rows.append(dict(field=name, unit=unit,
            reference_total=a["total_count"], generated_total=b["total_count"],
            reference_available=a["available_count"], generated_available=b["available_count"],
            scope=entry["scope"], histogram_total_variation=entry["histogram_total_variation"],
            spatial_wasserstein_approx=w1.get("value"),
            spatial_wasserstein_over_reference_pooled_std=w1.get("over_reference_pooled_std")))
    _csv(output/"b2_scalar_comparisons.csv", (*columns, "unit"), rows)
    _csv(output/"b2_marginal_comparisons.csv", (
        "field", "unit", "reference_total", "generated_total", "reference_available", "generated_available",
        "scope", "histogram_total_variation", "spatial_wasserstein_approx",
        "spatial_wasserstein_over_reference_pooled_std"), marginal_rows)
    band_columns = ("unit", "support", "band", "lower_fraction", "upper_fraction", "k_cutoff_rad_m",
                    "mode_count", "shell_indices")
    _csv(output/"b2_spectral_band_comparisons.csv", (*columns, *band_columns),
         (dict(_comparison_row(name, entry), **{key: entry[key] for key in band_columns})
          for name, entry in comp["spectral_bands"]["observables"].items()))
    curves = []
    for name, entry in comp["multiscale"]["curves"].items():
        counts = dict(observable=name, reference_total=entry["reference_total"],
                      generated_total=entry["generated_total"])
        if entry["points"] is None:
            curves.append(dict(counts, reference_available=0, generated_available=0, scope="unavailable"))
            continue
        a, b = (report[role]["multiscale"]["curves"][name]["points"]
                for role in ("reference", "generated"))
        for i, point in enumerate(entry["points"]):
            curves.append(dict(counts, unit=entry["unit"], coordinate=entry["coordinate"][i],
                coordinate_unit="rad/m", reference_mean=a[i]["mean"] if a is not None else None,
                generated_mean=b[i]["mean"] if b is not None else None, **point))
    _csv(output/"b2_curve_comparisons.csv", (
        "observable", "unit", "coordinate", "coordinate_unit", "reference_total", "generated_total",
        "reference_available", "generated_available", "reference_mean", "generated_mean",
        "mean_bias", "wasserstein_1", "scope"), curves)

    joint_rows = []
    for pair, measures in comp["joint_statistics"]["pairs"].items():
        for measure, entry in measures.items():
            marginal = entry["marginal_total_variation"] or (None, None)
            joint_rows.append(dict(pair=pair, measure=measure, **{key: entry[key] for key in (
                "reference_total", "generated_total", "reference_available", "generated_available",
                "reference_histogram_available", "generated_histogram_available", "scope", "histogram_scope",
                "histogram_total_variation")},
                marginal_x_tv=marginal[0], marginal_y_tv=marginal[1],
                pooled_covariance_bias=(json.dumps(entry["pooled_covariance_bias"])
                                        if entry["pooled_covariance_bias"] is not None else None),
                correlation_scope=entry["pearson_correlation"]["scope"],
                correlation_mean_bias=entry["pearson_correlation"]["mean_bias"],
                correlation_wasserstein_1=entry["pearson_correlation"]["wasserstein_1"],
                outside_probability_scope=entry["outside_probability"]["scope"],
                outside_probability_mean_bias=entry["outside_probability"]["mean_bias"],
                outside_probability_wasserstein_1=entry["outside_probability"]["wasserstein_1"]))
    _csv(output/"b2_joint_comparisons.csv", (
        "pair", "measure", "reference_total", "generated_total", "reference_available", "generated_available",
        "reference_histogram_available", "generated_histogram_available", "scope", "histogram_scope",
        "histogram_total_variation", "marginal_x_tv", "marginal_y_tv", "pooled_covariance_bias",
        "correlation_scope", "correlation_mean_bias", "correlation_wasserstein_1", "outside_probability_scope",
        "outside_probability_mean_bias", "outside_probability_wasserstein_1"), joint_rows)

    def marginals():
        for role in ("reference", "generated"):
            for name, entry in report[role]["thermodynamic_statistics"]["variables"].items():
                h = entry.get("histogram")
                if h is None:
                    continue
                common = dict(role=role, field=name, unit=entry["unit"],
                              available_count=entry["available_count"], total_count=entry["total_count"])
                for i, mass in enumerate(h["mass"]):
                    yield dict(common, bin_type="interior", lower=h["edges"][i], upper=h["edges"][i+1],
                               probability=mass, density=h["density"][i])
                for kind, lower, upper in (("below", None, h["edges"][0]), ("above", h["edges"][-1], None)):
                    yield dict(common, bin_type=kind, lower=lower, upper=upper, probability=h[kind], density=None)

    _csv(output/"b2_histograms.csv", (
        "role", "field", "unit", "available_count", "total_count", "bin_type",
        "lower", "upper", "probability", "density"), marginals())

    def category(edges, index):
        if index == 0:
            return "below", None, edges[0]
        if index == len(edges):
            return "above", edges[-1], None
        return "interior", edges[index-1], edges[index]

    def joint_histograms():
        for role in ("reference", "generated"):
            for pair, measures in report[role]["joint_statistics"]["pairs"].items():
                x, y = pair.split("|")
                for measure, entry in measures.items():
                    h = entry["histogram"]
                    if h is None:
                        continue
                    common = dict(role=role, pair=pair, measure=measure, x_field=x, y_field=y,
                                  x_unit=entry["units"][0], y_unit=entry["units"][1],
                                  available_count=entry["histogram_available_count"], total_count=entry["total_count"])
                    for i, line in enumerate(h["mass_with_tails"]):
                        xt, xl, xu = category(h["x_edges"], i)
                        for j, mass in enumerate(line):
                            yt, yl, yu = category(h["y_edges"], j)
                            density = h["density"][i-1][j-1] if xt == yt == "interior" else None
                            yield dict(common, x_bin=i, y_bin=j, x_bin_type=xt, y_bin_type=yt,
                                       x_lower=xl, x_upper=xu, y_lower=yl, y_upper=yu,
                                       probability=mass, density=density)

    _csv(output/"b2_joint_histograms.csv", (
        "role", "pair", "measure", "x_field", "y_field", "x_unit", "y_unit", "available_count", "total_count",
        "x_bin", "y_bin", "x_bin_type", "y_bin_type", "x_lower", "x_upper", "y_lower", "y_upper",
        "probability", "density"), joint_histograms())


def _plots_b2(report, output):
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg

    roles = ("reference", "generated")

    def figure():
        fig = Figure(figsize=(6.4, 4.2), layout="constrained")
        FigureCanvasAgg(fig)
        return fig, fig.subplots()

    for i, name in enumerate(report["thermodynamic_fields"]):
        fig, ax = figure()
        for role in roles:
            entry = report[role]["thermodynamic_statistics"]["variables"][name]
            h = entry.get("histogram")
            if h is not None:
                ax.stairs(h["density"], h["edges"], label=f"{role} (tails {h['below']+h['above']:.2g})")
                ax.set(xlabel=f"{name} [{entry['unit']}]", ylabel="Probability density")
        if ax.patches:
            ax.legend()
            fig.savefig(output/f"b2_pdf_{i:02d}.png", dpi=150)

    for i, name in enumerate(report["reference"]["multiscale"]["curves"]):
        fig, ax = figure()
        for role in roles:
            entry = report[role]["multiscale"]["curves"][name]
            if entry["points"] is None:
                continue
            x = np.asarray(entry["coordinate"])
            y = np.array([p["mean"] for p in entry["points"]], dtype=float)
            q = np.array([p["quantiles_05_50_95"] or [np.nan]*3 for p in entry["points"]])
            if not np.isfinite(y).any():
                continue
            line, = ax.plot(x, y, label=role)
            ax.fill_between(x, q[:, 0], q[:, 2], alpha=.15, color=line.get_color())
            ax.set(xlabel="Angular wavenumber [rad/m]", ylabel=f"{name} [{entry['unit']}]")
        if ax.lines:
            ax.legend()
            filename = "b2_favre_spectrum.png" if name == "spectrum/favre_energy" else f"b2_spectrum_{i:02d}.png"
            fig.savefig(output/filename, dpi=150)

    for i, (pair, measures) in enumerate(report["reference"]["joint_statistics"]["pairs"].items()):
        x, y = pair.split("|")
        for measure in measures:
            entries = [report[role]["joint_statistics"]["pairs"][pair][measure] for role in roles]
            available = [entry for entry in entries if entry["histogram"] is not None]
            if not available:
                continue
            vmax = max(float(np.max(entry["histogram"]["density"])) for entry in available)
            fig = Figure(figsize=(9., 4.2), layout="constrained")
            FigureCanvasAgg(fig)
            axes = fig.subplots(1, 2, sharex=True, sharey=True)
            image = None
            for ax, role, entry in zip(axes, roles, entries, strict=True):
                h = entry["histogram"]
                if h is None:
                    ax.set_title(f"{role}: unavailable")
                    continue
                image = ax.pcolormesh(h["x_edges"], h["y_edges"], np.asarray(h["density"]).T,
                                      vmin=0., vmax=vmax if vmax > 0 else 1., shading="flat")
                ax.set(title=f"{role} (outside {h['outside_probability']:.2g})",
                       xlabel=f"{x} [{entry['units'][0]}]")
            axes[0].set_ylabel(f"{y} [{available[0]['units'][1]}]")
            fig.colorbar(image, ax=axes, label="Joint probability density")
            fig.savefig(output/f"b2_joint_{i:02d}_{measure}.png", dpi=150)


def _write_b3(report, output, columns):
    comp = report["comparisons"]
    rows = [dict(_comparison_row(name, result), unit=result["unit"])
            for name, result in comp["scalars"].items()]
    marginals = []
    for name, entry in comp["statistics"]["variables"].items():
        a, b = (report[role]["statistics"]["variables"][name] for role in ("reference", "generated"))
        unit = report["field_units"][name]
        rows.extend(dict(_comparison_row(f"statistics/{name}/{key}", value),
                         unit="1" if key in ("skewness", "kurtosis") else unit)
                    for key, value in entry["snapshot_comparisons"].items())
        w1 = entry["spatial_wasserstein_approx"] or {}
        marginals.append(dict(field=name, unit=unit,
            reference_total=a["total_count"], generated_total=b["total_count"],
            reference_available=a["available_count"], generated_available=b["available_count"],
            scope=entry["scope"], histogram_total_variation=entry["histogram_total_variation"],
            spatial_wasserstein_approx=w1.get("value"),
            spatial_wasserstein_over_reference_pooled_std=w1.get("over_reference_pooled_std")))
    _csv(output/"b3_scalar_comparisons.csv", (*columns, "unit"), rows)
    _csv(output/"b3_marginal_comparisons.csv", (
        "field", "unit", "reference_total", "generated_total", "reference_available", "generated_available",
        "scope", "histogram_total_variation", "spatial_wasserstein_approx",
        "spatial_wasserstein_over_reference_pooled_std"), marginals)

    def histograms():
        for role in ("reference", "generated"):
            for name, entry in report[role]["statistics"]["variables"].items():
                h = entry.get("histogram")
                if h is None:
                    continue
                common = dict(role=role, field=name, unit=entry["unit"],
                              available_count=entry["available_count"], total_count=entry["total_count"])
                for i, mass in enumerate(h["mass"]):
                    yield dict(common, bin_type="interior", lower=h["edges"][i], upper=h["edges"][i+1],
                               probability=mass, density=h["density"][i])
                for kind, lower, upper in (("below", None, h["edges"][0]), ("above", h["edges"][-1], None)):
                    yield dict(common, bin_type=kind, lower=lower, upper=upper, probability=h[kind], density=None)

    _csv(output/"b3_histograms.csv", (
        "role", "field", "unit", "available_count", "total_count", "bin_type",
        "lower", "upper", "probability", "density"), histograms())
    _csv(output/"b3_availability.csv", ("role", "family", "total_count", "available_count", "unavailable_count"),
         (dict(role=role, family=family, **entry)
          for role in ("reference", "generated") for family, entry in report[role]["availability"].items()))


def _plots_b3(report, output):
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg

    for name, unit in report["field_units"].items():
        fig = Figure(figsize=(6.4, 4.2), layout="constrained")
        FigureCanvasAgg(fig)
        ax = fig.subplots()
        for role in ("reference", "generated"):
            entry = report[role]["statistics"]["variables"][name]
            h = entry.get("histogram")
            if h is not None:
                ax.stairs(h["density"], h["edges"], label=f"{role} (tails {h['below']+h['above']:.2g})")
        if ax.patches:
            ax.set(xlabel=f"{name} [{unit}]", ylabel="Probability density")
            ax.legend()
            fig.savefig(output/f"b3_pdf_{name}.png", dpi=150)


def _b4_scale_columns(key, scale):
    f = scale["filter"]
    return dict(scale=key, filter_kind=f["kind"], width_m=f["width_m"],
                width_over_hx=f["width_over_spacing"][0],
                width_over_hy=f["width_over_spacing"][1],
                width_over_hz=f["width_over_spacing"][2])


def _write_b4(report, output, columns):
    scalars, marginals = [], []
    scale_columns = ("scale", "filter_kind", "width_m", "width_over_hx", "width_over_hy", "width_over_hz")
    for key, scale in report["scales"].items():
        meta = _b4_scale_columns(key, scale)
        comp = scale["comparisons"]
        scalars.extend(dict(meta, **_comparison_row(name, result), unit=result["unit"])
                       for name, result in comp["scalars"].items())
        for name, entry in comp["statistics"]["variables"].items():
            unit = report["field_units"][name]
            a, b = (scale[role]["statistics"]["variables"][name] for role in ("reference", "generated"))
            scalars.extend(dict(meta, **_comparison_row(f"statistics/{name}/{stat}", value),
                                unit="1" if stat in ("skewness", "kurtosis") else unit)
                           for stat, value in entry["snapshot_comparisons"].items())
            w1 = entry["spatial_wasserstein_approx"] or {}
            marginals.append(dict(meta, field=name, unit=unit,
                reference_total=a["total_count"], generated_total=b["total_count"],
                reference_available=a["available_count"], generated_available=b["available_count"],
                scope=entry["scope"], histogram_total_variation=entry["histogram_total_variation"],
                spatial_wasserstein_approx=w1.get("value"),
                spatial_wasserstein_over_reference_pooled_std=w1.get("over_reference_pooled_std")))
    _csv(output/"b4_scalar_comparisons.csv", (*scale_columns, *columns, "unit"), scalars)
    _csv(output/"b4_marginal_comparisons.csv", (*scale_columns, "field", "unit",
        "reference_total", "generated_total", "reference_available", "generated_available",
        "scope", "histogram_total_variation", "spatial_wasserstein_approx",
        "spatial_wasserstein_over_reference_pooled_std"), marginals)

    def histograms():
        for key, scale in report["scales"].items():
            meta = _b4_scale_columns(key, scale)
            for role in ("reference", "generated"):
                for name, entry in scale[role]["statistics"]["variables"].items():
                    h = entry.get("histogram")
                    if h is None:
                        continue
                    common = dict(meta, role=role, field=name, unit=entry["unit"],
                                  available_count=entry["available_count"], total_count=entry["total_count"])
                    for i, mass in enumerate(h["mass"]):
                        yield dict(common, bin_type="interior", lower=h["edges"][i], upper=h["edges"][i+1],
                                   probability=mass, density=h["density"][i])
                    for kind, lower, upper in (("below", None, h["edges"][0]), ("above", h["edges"][-1], None)):
                        yield dict(common, bin_type=kind, lower=lower, upper=upper, probability=h[kind], density=None)

    _csv(output/"b4_histograms.csv", (*scale_columns, "role", "field", "unit",
        "available_count", "total_count", "bin_type", "lower", "upper", "probability", "density"), histograms())
    _csv(output/"b4_availability.csv", (*scale_columns, "role", "family", "total_count", "available_count",
        "unavailable_count"), (dict(_b4_scale_columns(key, scale), role=role, family=family, **entry)
        for key, scale in report["scales"].items() for role in ("reference", "generated")
        for family, entry in scale[role]["availability"].items()))

    # All per-scale scalar comparisons are exported above. The selected curves
    # additionally give ensemble quantiles without pairing realizations.
    _csv(output/"b4_scale_curves.csv", (*scale_columns, "observable", "unit", "role",
        "total_count", "available_count", "mean", "q05", "q50", "q95"),
        (dict(_b4_scale_columns(key, scale), observable=name, unit=unit, role=role,
              total_count=entry["total_count"], available_count=entry["available_count"],
              mean=entry["moments"]["mean"] if entry["moments"] is not None else None,
              **dict(zip(("q05","q50","q95"), entry["quantiles"] or [None]*3, strict=True)))
         for key, scale in report["scales"].items()
         for name, unit, comparison in _b4_curve_entries(scale)
         for role in ("reference", "generated") for entry in (comparison[role],)))


def _b4_curve_entries(scale):
    comp = scale["comparisons"]
    for name in ("kinetic_filtered", "kinetic_resolved", "kinetic_sgs"):
        yield name, "J/m^3", comp["statistics"]["variables"][name]["snapshot_comparisons"]["mean"]
    for name in ("pi", "pi_deviatoric", "pi_dilatational", "lambda", "pi_plus_lambda",
                 "pressure_dilatation_resolved", "pressure_dilatation_filtered_fine", "pressure_dilatation_subfilter"):
        for suffix, unit in (("mean_rate_W_m3/net", "W/m^3"), ("mean_rate_W_m3/positive", "W/m^3"),
                             ("mean_rate_W_m3/negative", "W/m^3"), ("volume_fractions/negative", "1")):
            path = f"{name}/{suffix}"
            yield path, unit, comp["scalars"][path]


def _plots_b4(report, output):
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg

    def figure():
        fig = Figure(figsize=(6.4, 4.2), layout="constrained")
        FigureCanvasAgg(fig)
        return fig, fig.subplots()

    # Limit default plot count while retaining all marginal distributions in CSV.
    for key, scale in report["scales"].items():
        for name in ("kinetic_sgs", "pi", "lambda", "pi_plus_lambda", "pressure_dilatation_subfilter"):
            fig, ax = figure()
            for role in ("reference", "generated"):
                h = scale[role]["statistics"]["variables"][name].get("histogram")
                if h is not None:
                    ax.stairs(h["density"], h["edges"], label=f"{role} (tails {h['below']+h['above']:.2g})")
            if ax.patches:
                meta = scale["filter"]
                ax.set(xlabel=f"{name} [{report['field_units'][name]}]", ylabel="Probability density",
                       title=f"{meta['kind']}, width = {meta['width_m']:.4g} m")
                ax.legend()
                fig.savefig(output/f"b4_pdf_{key}_{name}.png", dpi=150)

    # Different kernel families are separate curves; never join unlike filters.
    curve_names = ("kinetic_sgs", "pi/mean_rate_W_m3/net", "pi_deviatoric/mean_rate_W_m3/net",
                   "pi_dilatational/mean_rate_W_m3/net", "lambda/mean_rate_W_m3/net",
                   "pi_plus_lambda/mean_rate_W_m3/net", "pi_plus_lambda/volume_fractions/negative",
                   "pressure_dilatation_resolved/mean_rate_W_m3/net",
                   "pressure_dilatation_subfilter/mean_rate_W_m3/net")
    for kind in sorted({s["filter"]["kind"] for s in report["scales"].values()}):
        scales = sorted((s for s in report["scales"].values() if s["filter"]["kind"] == kind),
                        key=lambda s: s["filter"]["width_m"])
        widths = [s["filter"]["width_m"] for s in scales]
        entries = [{name: (unit, comparison) for name, unit, comparison in _b4_curve_entries(s)} for s in scales]
        for name in curve_names:
            fig, ax = figure()
            available = False
            for role in ("reference", "generated"):
                records = [e[name][1][role] for e in entries]
                means = [v["moments"]["mean"] if v["moments"] is not None else np.nan for v in records]
                if not np.isfinite(means).any():
                    continue
                available = True
                lower = [v["quantiles"][0] if v["quantiles"] is not None else np.nan for v in records]
                upper = [v["quantiles"][2] if v["quantiles"] is not None else np.nan for v in records]
                line, = ax.plot(widths, means, marker="o", label=role)
                ax.fill_between(widths, lower, upper, color=line.get_color(), alpha=.15)
            if available:
                ax.set(xlabel="Filter width [m]", ylabel=f"{name} [{entries[0][name][0]}]",
                       title=f"{kind}: mean and realization 5-95% range")
                ax.legend()
                fig.savefig(output/f"b4_curve_{kind}_{name.replace('/', '_')}.png", dpi=150)


def _write_b45(campaign, output):
    """Export dimensional scalar and spatial comparisons for each named job."""
    scalar_rows, spatial_rows = [], []
    for job in campaign["job_order"]:
        family, name = job["family"], job["job_id"]
        report = campaign[family][name]
        comp = report["comparisons"]
        prefix = dict(family=family, job_id=name)
        for key, entry in comp["scalars"].items():
            scalar_rows.append(dict(**prefix, unit=report["scalar_units"][key], **_comparison_row(key,entry)))
        for key, entry in comp["statistics"]["variables"].items():
            a = report["reference"]["statistics"]["variables"][key]
            b = report["generated"]["statistics"]["variables"][key]
            w1 = entry["spatial_wasserstein_approx"] or {}
            spatial_rows.append(dict(**prefix, observable=key, unit=report["field_units"][key],
                reference_total=a["total_count"], generated_total=b["total_count"],
                reference_available=a["available_count"], generated_available=b["available_count"],
                reference_mean=a["mixture"]["mean"] if a["mixture"] is not None else None,
                generated_mean=b["mixture"]["mean"] if b["mixture"] is not None else None,
                scope=entry["scope"], spatial_wasserstein_approx=w1.get("value"),
                spatial_wasserstein_over_reference_pooled_std=w1.get("over_reference_pooled_std"),
                points_per_realization=w1.get("points_per_realization"),
                histogram_total_variation=entry["histogram_total_variation"]))
    common = ("family","job_id","observable","unit","reference_total","generated_total","reference_available",
              "generated_available","reference_mean","generated_mean","scope")
    _csv(output/"b45_scalar_comparisons.csv", (*common,"mean_bias","wasserstein_1","wasserstein_over_reference_std"),scalar_rows)
    _csv(output/"b45_spatial_comparisons.csv", (*common,"spatial_wasserstein_approx",
        "spatial_wasserstein_over_reference_pooled_std","points_per_realization","histogram_total_variation"),spatial_rows)
