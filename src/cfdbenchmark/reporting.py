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
    if plots:
        _plots(report, output/"plots")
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
