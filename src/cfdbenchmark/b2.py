"""Opt-in B2 population integration on the qualified periodic analysis support."""

from dataclasses import replace

import numpy as np

from .metrics.favre import favre_velocity_report
from .metrics.favre_spectrum import _snapshot_favre_energy_spectrum
from .metrics.joint_statistics import (
    DEFAULT_THERMODYNAMIC_PAIRS, _settings, _snapshot as joint_snapshot,
    compare_joint_statistics, reference_joint_bins,
)
from .metrics.multiscale import _snapshot as spectral_snapshot, _summarize_multiscale, compare_multiscale_statistics
from .metrics.refinement import _band_layout
from .metrics.statistics import (
    _summarize_statistics, compare_population_statistics, compare_scalar_observations, snapshot_statistics,
)
from .metrics.thermodynamics import (
    THERMODYNAMIC_UNITS, _TABLE_UNITS, _thermodynamic_report, augment_snapshot_thermodynamics,
    thermodynamic_report,
)


THERMODYNAMIC_FIELDS = (*THERMODYNAMIC_UNITS, *_TABLE_UNITS)
CALIBRATION_FIELDS = tuple(dict.fromkeys((*THERMODYNAMIC_FIELDS,
    *(name for pair in DEFAULT_THERMODYNAMIC_PAIRS for name in pair))))


def case_eos_metadata(case):
    return {key: case.metadata[key] for key in ("eos_table", "eos_source", "eos_provenance")
            if key in case.metadata}


def augment_for_b2(snapshot):
    """Use only the declared EOS and conservative state, not auxiliary EOS-named fields."""
    overlap = set(THERMODYNAMIC_FIELDS) & set(snapshot.fields)
    if overlap:
        raise ValueError(f"B2 reserves EOS-derived field names: {sorted(overlap)}")
    try:
        return augment_snapshot_thermodynamics(snapshot)
    except ValueError:
        # Missing/unsupported EOS or missing/mixed conservative inputs are
        # independently audited; velocity diagnostics remain available.
        return snapshot


def calibration_settings(baseline, marginal_bins, marginal_skipped, options):
    if options.joint_histogram_bins:
        joint_edges, joint_skipped = reference_joint_bins(
            baseline, DEFAULT_THERMODYNAMIC_PAIRS, num_bins=options.joint_histogram_bins,
            sigma=options.histogram_sigma)
    else:
        joint_edges, joint_skipped = {}, {}
    return dict(marginal_edges_si=marginal_bins, marginal_skipped=marginal_skipped,
                joint_skipped=joint_skipped,
                joint_settings=_settings(DEFAULT_THERMODYNAMIC_PAIRS, joint_edges, ("volume", "mass")))


def snapshot_b2(stored, unique, grid, policy, shells, options, calibration, *, augmented=None):
    """Compute one compact B2 row and one temporary joint histogram report."""
    # Also reject reserved names on native support that the unique view would drop.
    if set(THERMODYNAMIC_FIELDS) & set(stored.fields):
        raise ValueError("B2 reserves EOS-derived field names")
    if augmented is None:
        augmented = augment_for_b2(unique)
    if augmented is unique:
        thermo = thermodynamic_report(unique)
    else:
        derived = {name: augmented.fields[name] for name in THERMODYNAMIC_FIELDS
                   if name in augmented.fields}
        thermo = _thermodynamic_report(unique, fields=derived)
    native = (thermodynamic_report(stored) if policy == "keep"
              else {**thermo, "mesh_id": stored.mesh.mesh_id})
    spectra = spectral_snapshot(augmented, grid, "periodic_quotient", THERMODYNAMIC_FIELDS,
                                shells, options.max_lag, False)
    spectra["spectra"]["favre_energy"] = _snapshot_favre_energy_spectrum(stored, grid, policy, shells)
    stats = snapshot_statistics(augmented, THERMODYNAMIC_FIELDS,
                                bins=calibration["marginal_edges_si"],
                                spatial_w1_points=options.spatial_w1_points, covariance=False)
    row = dict(sample_id=stored.sample_id, thermodynamics=dict(stored=native, unique=thermo),
               favre=favre_velocity_report(unique), thermodynamic_statistics=stats,
               multiscale=spectra)
    return row, joint_snapshot(augmented, calibration["joint_settings"])


def summarize_b2(population, rows, joint, grid, shells, options):
    """Aggregate evaluated descriptors; never reload any field."""
    stats = _summarize_statistics(population, THERMODYNAMIC_FIELDS,
                                 [r["thermodynamic_statistics"] for r in rows], covariance=False)
    multi = _summarize_multiscale(population, grid, "periodic_quotient", THERMODYNAMIC_FIELDS,
                                 shells, [r["multiscale"] for r in rows], options.max_lag, False)
    for row, descriptor in zip(rows, joint["per_sample"], strict=True):
        if row["sample_id"] != descriptor["sample_id"]:
            raise ValueError("B2 joint-statistics sample identity mismatch")
        row["joint_statistics"] = descriptor["pairs"]
    availability = {}
    for view in ("stored", "unique"):
        reports = [r["thermodynamics"][view] for r in rows]
        valid = [r for r in reports if r["status"] == "ok"]
        availability[f"thermodynamics/{view}"] = dict(
            total_count=len(rows), available_count=len(valid), unavailable_count=len(rows)-len(valid),
            admissible_count=sum(r["thermodynamic_admissible"] for r in valid))
    for name, reports in (
        ("favre", [r["favre"] for r in rows]),
        ("favre_spectrum", [r["multiscale"]["spectra"]["favre_energy"] for r in rows]),
    ):
        count = sum(r["status"] == "ok" for r in reports)
        availability[name] = dict(total_count=len(rows), available_count=count, unavailable_count=len(rows)-count)
    return dict(population_id=population.population_id, count=len(rows), availability=availability,
                thermodynamic_statistics=stats, multiscale=multi, joint_statistics=joint, per_sample=rows)


def _descriptors(row, same_policy):
    """Only physical scalar observables, with explicit units."""
    out = {}

    def add(name, value, unit):
        out[name] = (float(value) if value is not None else None, unit)

    for view in (("stored", "unique") if same_policy else ("unique",)):
        t = row["thermodynamics"][view]
        prefix = f"thermodynamics/{view}"
        if t["status"] != "ok":
            continue
        add(f"{prefix}/admissible", t["thermodynamic_admissible"], "1")
        for name, fraction in t["fractions"].items():
            for kind in ("stored_fraction", "weighted_fraction"):
                add(f"{prefix}/invalidity/{name}/{kind}", fraction[kind], "1")
        for name, info in t["finite_minima"].items():
            add(f"{prefix}/minimum/{name}", info["value"], info["unit"])
    f = row["favre"]
    if f["status"] == "ok":
        add("favre/mean_density", f["mean_density_kg_m3"], "kg/m^3")
        for name in ("reynolds", "favre"):
            v = f[name]
            add(f"{name}/tke", v["tke_m2_s2"], "m^2/s^2")
            for i, first in enumerate("uvw"):
                add(f"{name}/mean/{first}", v["mean"][i], "m/s")
                for key, unit in (("std", "m/s"), ("skewness", "1"), ("kurtosis", "1")):
                    add(f"{name}/{key}/{first}", v["component_moments"][first][key], unit)
                for j in range(i, 3):
                    pair = f"{first}{'uvw'[j]}"
                    add(f"{name}/covariance/{pair}", v["covariance"][i][j], "m^2/s^2")
                    if j != i:
                        add(f"{name}/correlation/{pair}", v["correlation"][i][j], "1")
        for i, axis in enumerate("xyz"):
            add(f"favre/turbulent_mass_flux/{axis}", f["turbulent_mass_flux_kg_m2_s"][i], "kg/(m^2*s)")
            add(f"favre/mass_weighted_fluctuation_mean/{axis}",
                f["mass_weighted_fluctuation_mean_m_per_s"][i], "m/s")
        energy = f["kinetic_energy"]
        for key, unit in (("specific_m2_s2", "m^2/s^2"), ("mean_density_J_m3", "J/m^3"), ("integrated_J", "J")):
            for name, value in (energy[key] or {}).items():
                add(f"favre/kinetic_energy/{key}/{name}", value, unit)
        add("favre/kinetic_energy/relative_closure_error", energy["relative_closure_error"], "1")
    for name, spectrum in row["multiscale"]["spectra"].items():
        if spectrum["status"] != "ok":
            continue
        unit = spectrum.get("energy_unit", f"({spectrum['field_unit']})^2")
        for key, value in spectrum["accounting"].items():
            add(f"spectrum/{name}/{key}", value, unit)
        if name == "favre_energy":
            add("spectrum/favre_energy/favre_closure_error", spectrum["favre_closure_error_J_m3"], unit)
            add("spectrum/favre_energy/relative_favre_closure_error", spectrum["relative_favre_closure_error"], "1")
            # Cross-check the separate real-space and spectral kernels.
            if f["status"] == "ok":
                add("spectrum/favre_energy/direct_report_closure_error",
                    spectrum["accounting"]["fourier_total"]-f["kinetic_energy"]["mean_density_J_m3"]["fluctuation"],
                    unit)
    return out


def _scalar_comparisons(reference, generated, same_policy):
    a, b = ([_descriptors(row, same_policy) for row in p["per_sample"]] for p in (reference, generated))
    keys = sorted(set().union(*(row.keys() for row in a+b)))
    result = {}
    for key in keys:
        units = {row[key][1] for row in a+b if key in row}
        if len(units) != 1:
            raise ValueError("incompatible B2 scalar units")
        unit = units.pop()
        result[key] = dict(unit=unit, **compare_scalar_observations(
            *([row.get(key, (None, unit))[0] for row in p] for p in (a, b))))
    return result


def _spectral_bands(reference, generated, edges):
    """Same whole-shell convention as B1.7; zero mode never enters a band."""
    metadata = {}
    values = []
    for pop in (reference, generated):
        data = {}
        for row in pop["per_sample"]:
            entries = data[row["sample_id"]] = {}
            for name, spectrum in row["multiscale"]["spectra"].items():
                if spectrum["status"] != "ok":
                    continue
                power = np.asarray(spectrum["shell_power"], dtype=float)
                unit = spectrum.get("energy_unit", f"({spectrum['field_unit']})^2")
                for i, mask, meta, _ in _band_layout(spectrum, edges):
                    key = f"spectrum/{name}/band_{i}"
                    info = dict(meta, unit=unit)
                    if key in metadata and metadata[key] != info:
                        raise ValueError("incompatible B2 spectral-band metadata")
                    metadata[key] = info
                    entries[key] = float(power[mask].sum()) if mask.any() else None
        values.append(data)
    comparisons = {key: dict(meta, **compare_scalar_observations(
        *([row.get(key) for row in p.values()] for p in values))) for key, meta in sorted(metadata.items())}
    return dict(relative_edges=list(edges), convention="whole_shell_center_assignment",
                observables=comparisons, reference_values=values[0], generated_values=values[1])


def finalize_b2(reference, generated, case, calibration, same_policy, band_edges):
    comparisons = dict(
        scalars=_scalar_comparisons(reference, generated, same_policy),
        thermodynamic_statistics=compare_population_statistics(
            reference["thermodynamic_statistics"], generated["thermodynamic_statistics"]),
        multiscale=compare_multiscale_statistics(reference["multiscale"], generated["multiscale"]),
        joint_statistics=compare_joint_statistics(reference["joint_statistics"], generated["joint_statistics"]),
        spectral_bands=_spectral_bands(reference, generated, band_edges),
    )
    for pop in (reference, generated):
        for name in ("thermodynamic_statistics", "multiscale", "joint_statistics"):
            pop[name].pop("per_sample")
    return dict(protocol="integrated_b2_si_v1", case=case, calibration=calibration,
                thermodynamic_fields=list(THERMODYNAMIC_FIELDS), reference=reference, generated=generated,
                comparisons=comparisons,
                interpretation="unique-view comparisons; stored thermodynamic comparisons only for matching endpoint policies; no aggregate score")
