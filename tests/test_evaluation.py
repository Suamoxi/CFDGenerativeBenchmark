"""Integrated benchmark, report and CLI regression on manufactured populations."""

import csv
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from cfdbenchmark import Case, Field, Population
from cfdbenchmark.evaluation import BenchmarkOptions, evaluate_periodic_hit
from cfdbenchmark.metrics.nearest_reference import nearest_reference_diagnostics
from cfdbenchmark.reporting import write_report
from test_io import CHANNELS, NAMES, SCALES, record
from test_multiscale import snapshot_fixture


OPTIONS = BenchmarkOptions(max_lag=2, num_k_bins=8, histogram_bins=12,
                           histogram_sigma=3., spatial_w1_points=16, core_trim=1)


def population(rows, role, calls=None):
    mapping = {s.sample_id: s for s in rows}

    def load(sid):
        if calls is not None:
            calls.append(sid)
        return mapping[sid]

    return Population(role, role, "validation", tuple(mapping), load)


def test_nearest_reference_exact_distances_and_no_self_match():
    r = {"a": {"x": 0., "y": 5.}, "b": {"x": 2., "y": 5.}}
    g = {"g": {"x": .5, "y": 999.}}
    q = nearest_reference_diagnostics(r, g, features=("x", "y"))
    assert q["status"] == "ok"
    assert q["normalization"] == {"x": {"mean": 1., "std": 1.}}
    assert q["omitted_features"] == {"y": "constant reference descriptor"}
    assert q["summary"]["generated_to_reference"]["mean"] == pytest.approx(.5)
    assert q["summary"]["reference_to_generated"]["mean"] == pytest.approx(1.)
    assert q["summary"]["reference_leave_one_out"]["mean"] == pytest.approx(2.)
    assert all(row["source_id"] != row["nearest_id"] for row in q["rows"]
               if row["direction"] == "reference_leave_one_out")


def test_nearest_reference_missing_rows_and_degenerate_reference():
    r = {"a": {"x": 0.}, "b": {"x": 2.}}
    g = {"valid": {"x": 1.}, "bad": {"x": None}}
    q = nearest_reference_diagnostics(r, g, features=("x", "missing"))
    assert q["status"] == "available_subset"
    assert q["generated_unavailable_ids"] == ["bad"]
    assert q["generated_available_count"] == 1
    assert q["omitted_features"]["missing"].startswith("nonfinite")
    assert nearest_reference_diagnostics({"a": {"x": 1.}}, g, features=("x",))["status"] == "unavailable"
    assert nearest_reference_diagnostics(r, {"bad": {}}, features=("x",))["status"] == "unavailable"


def test_equal_populations_and_sequential_passes():
    a, grid = snapshot_fixture("keep", "a", amplitude=1.)
    b, _ = snapshot_fixture("keep", "b", amplitude=2.)
    rc, gc = [], []
    r = population([a, b], "reference", rc)
    g = population([replace(a, sample_id="g1"), replace(b, sample_id="g2")], "generated", gc)
    q = evaluate_periodic_hit(r, g, grid, reference_policy="keep", generated_policy="keep", options=OPTIONS)
    assert rc == ["a", "b", "a", "b"] and gc == ["g1", "g2"]
    comp = q["comparisons"]
    assert comp["global_integrals"]["unique"]["integrals_si"]["mass_kg"]["wasserstein_1"] == 0
    assert comp["statistics"]["variables"]["u"]["spatial_wasserstein_approx"]["value"] == 0
    assert comp["nearest_reference"]["groups"]["fluctuations"]["summary"]["generated_to_reference"]["mean"] == 0
    assert comp["nearest_reference"]["groups"]["fluctuations"]["summary"]["reference_to_generated"]["mean"] == 0
    assert comp["scalars"]["helmholtz/hermitian_safe_nonzero/total"]["wasserstein_1"] == 0
    assert all(p["wasserstein_1"] in (None, 0.) for p in comp["fourier_covariance"]["total"]["points"])
    assert "per_sample" not in q["reference"]["statistics"]
    assert "rho" in q["histogram_skipped"]
    assert q["reference"]["statistics"]["variables"]["u"]["histogram"]["edges"] == q["histogram_edges_si"]["u"]
    json.dumps(q, allow_nan=False)


def test_different_endpoint_policies_and_generated_defect():
    a, grid = snapshot_fixture("keep", "a", amplitude=1.)
    b, _ = snapshot_fixture("keep", "b", amplitude=2.)
    g, _ = snapshot_fixture("periodic_quotient", "g", amplitude=4.)
    r = population([a, b], "reference")
    q = evaluate_periodic_hit(r, population([g], "generated"), grid, reference_policy="keep",
                              generated_policy="periodic_quotient", options=OPTIONS)
    assert list(q["comparisons"]["global_integrals"]) == ["unique"]
    assert q["generated"]["per_sample"][0]["conservative"]["endpoint_audit"] is None
    assert not any(k.startswith(("stored/", "endpoint/")) for k in q["comparisons"]["scalars"])
    h = q["generated"]["statistics"]["variables"]["u"]["histogram"]
    assert h["edges"] == q["histogram_edges_si"]["u"]
    # A finite endpoint-only defect must be visible despite valid unique statistics.
    bad, _ = snapshot_fixture("keep", "bad", defect=True)
    q = evaluate_periodic_hit(r, population([bad], "generated"), grid, reference_policy="keep",
                              generated_policy="keep", options=OPTIONS)
    row = q["generated"]["per_sample"][0]
    assert not row["conservative"]["stored"]["conservative_admissible"]
    assert row["conservative"]["unique"]["conservative_admissible"]
    assert row["statistics"]["variables"]["rho"]["status"] == "ok"
    assert q["comparisons"]["scalars"]["endpoint/rho/mismatch_fraction"]["mean_bias"] > 0
    json.dumps(q, allow_nan=False)


def test_invalid_velocity_available_subset_and_reference_only_bins():
    a, grid = snapshot_fixture("periodic_quotient", "a", amplitude=1.)
    b, _ = snapshot_fixture("periodic_quotient", "b", amplitude=2.)
    g, _ = snapshot_fixture("periodic_quotient", "g", amplitude=20.)
    rho = np.array(g.fields["rho"].values, copy=True)
    rho[0] = -1.
    bad = replace(g, sample_id="bad", fields={**g.fields, "rho": Field(rho, "kg/m^3", "node")})
    q = evaluate_periodic_hit(population([a, b], "reference"), population([g, bad], "generated"),
                              grid, reference_policy="periodic_quotient", generated_policy="periodic_quotient",
                              options=OPTIONS)
    assert q["comparisons"]["nearest_reference"]["groups"]["fluctuations"]["generated_unavailable_ids"] == ["bad"]
    assert q["generated"]["statistics"]["variables"]["u"]["available_count"] == 1
    assert q["generated"]["statistics"]["variables"]["u"]["histogram"]["above"] > 0
    assert q["comparisons"]["scalars"]["helmholtz/hermitian_safe_nonzero/total"]["scope"] == "available_subset"
    json.dumps(q, allow_nan=False)


def test_settings_and_physical_case_mismatch():
    a, grid = snapshot_fixture("keep", "a")
    b = replace(a, sample_id="b", case=Case("HIT", reference_scales={"U_ref": 2.}))
    r, g = population([a], "reference"), population([b], "generated")
    with pytest.raises(ValueError, match="case physical metadata"):
        evaluate_periodic_hit(r, g, grid, reference_policy="keep", generated_policy="keep", options=OPTIONS)
    with pytest.raises(ValueError, match="max_lag"):
        evaluate_periodic_hit(r, g, grid, reference_policy="keep", generated_policy="keep",
                              options=replace(OPTIONS, max_lag=3))


def test_report_tables_plots_and_no_overwrite(tmp_path):
    pytest.importorskip("matplotlib")
    a, grid = snapshot_fixture("keep", "a", amplitude=1.)
    b, _ = snapshot_fixture("keep", "b", amplitude=2.)
    q = evaluate_periodic_hit(population([a, b], "reference"), population([b], "generated"),
                              grid, reference_policy="keep", generated_policy="keep", options=OPTIONS)
    p = write_report(q, tmp_path/"results", plots=True)
    assert json.loads((p/"summary.json").read_text())["protocol"] == "integrated_periodic_hit_si_v2"
    for name in ("scalar_comparisons", "curve_comparisons", "nearest_reference", "histograms",
                 "zero_mode_comparisons", "spectral_band_comparisons"):
        with (p/f"{name}.csv").open() as f:
            assert list(csv.DictReader(f))
    assert (p/"plots"/"nearest_reference_fluctuations.png").read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
    assert (p/"plots"/"fourier_longitudinal.png").is_file()
    with pytest.raises(FileExistsError):
        write_report(q, p)


def test_cli_actual_hdf5_and_torch_artifacts(tmp_path, capsys):
    h5py = pytest.importorskip("h5py")
    torch = pytest.importorskip("torch")
    yaml = pytest.importorskip("yaml")
    from cfdbenchmark.__main__ import main

    a, grid = snapshot_fixture("periodic_quotient", "a", amplitude=1.)
    b, _ = snapshot_fixture("periodic_quotient", "b", amplitude=2.)
    mesh = grid.native_mesh
    with h5py.File(tmp_path/"mesh.h5", "w") as f:
        for i, name in enumerate("xyz"):
            f[f"Coordinates/{name}"] = mesh.coordinates[:, i]
        f["Connectivity/hex->node"] = mesh.cells+1
    (tmp_path/"case.yaml").write_text(yaml.safe_dump(dict(case_id="fixture", reference_scheme="fixture",
        references=dict(rho_ref=record(2., "kg/m^3"), U_ref=record(3., "m/s")))))
    (tmp_path/"manifest.json").write_text(json.dumps(dict(train_ids=["train"], validation_ids=["a", "b"])))
    q = torch.tensor(np.concatenate([np.column_stack([s.fields[n].values for n in NAMES])
                                     for s in (a, b)])/SCALES, dtype=torch.float32)
    torch.save(dict(reference_ids=("a", "b"), generated_ids=("g0", "g1"),
                    node_counts=(64, 64), channel_names=CHANNELS, reference_population="validation",
                    generated_reference_pairing=False, target_nondimensional=q, generated_nondimensional=q),
               tmp_path/"gen.pt")
    cfg = dict(artifact="gen.pt", manifest="manifest.json", case_file="case.yaml", mesh_file="mesh.h5",
               source_shape=[5, 5, 5], periodic_lengths_m=[.8, .8, .8], split="validation",
               endpoint_policy="periodic_quotient", mesh_order_provenance="manufactured fixture",
               options=dict(max_lag=2, num_k_bins=8, histogram_bins=8, spatial_w1_points=8))
    path = tmp_path/"config.json"
    path.write_text(json.dumps(cfg))
    out = tmp_path/"out"
    main(["--config", str(path), "--output", str(out), "--hash-artifact"])
    assert "Completed 2 reference and 2 generated" in capsys.readouterr().out
    r = json.loads((out/"summary.json").read_text())
    assert r["grid"]["volume_m3"] == pytest.approx(.8**3)
    assert len(r["run_provenance"]["files"]["artifact"]["sha256"]) == 64
    assert len(r["run_provenance"]["package_source_sha256"]) == 64
    assert r["comparisons"]["nearest_reference"]["groups"]["fluctuations"]["summary"]["generated_to_reference"]["mean"] == 0
    # The replay path preserves physical comparisons and has separate provenance.
    replay = tmp_path/"replay"
    main(["--from-report", str(out/"summary.json"), "--output", str(replay)])
    replay_report = json.loads((replay/"summary.json").read_text())
    assert replay_report["comparisons"] == r["comparisons"]
    assert replay_report["run_provenance"] == r["run_provenance"]
    assert len(replay_report["refinement_provenance"]["input_report_sha256"]) == 64
    with pytest.raises(SystemExit):
        main(["--config", str(path), "--output", str(out)])
    with pytest.raises(SystemExit):
        main(["--from-report", str(out/"summary.json"), "--output", str(tmp_path/"invalid"), "--hash-artifact"])


def test_integrated_outputs_match_standalone_kernels_without_calibration_pass():
    from cfdbenchmark.metrics import (compare_population_statistics, population_statistics,
        compare_multiscale_statistics, population_multiscale_statistics, snapshot_compressibility_statistics)

    a, grid = snapshot_fixture("periodic_quotient", "a", amplitude=1.)
    b, _ = snapshot_fixture("periodic_quotient", "b", amplitude=2.)
    c, _ = snapshot_fixture("periodic_quotient", "g", amplitude=1.5)
    rc, gc = [], []
    r, g = population([a, b], "reference", rc), population([c], "generated", gc)
    o = replace(OPTIONS, histogram_bins=0)
    policy = "periodic_quotient"
    q = evaluate_periodic_hit(r, g, grid, reference_policy=policy, generated_policy=policy, options=o)
    assert rc == ["a", "b"] and gc == ["g"]
    rstat, gstat = [population_statistics(p, o.fields, spatial_w1_points=o.spatial_w1_points)
                    for p in (r, g)]
    assert q["comparisons"]["statistics"] == compare_population_statistics(rstat, gstat)
    rm, gm = [population_multiscale_statistics(p, grid, policy=policy, fields=o.fields,
               num_k_bins=o.num_k_bins, max_lag=o.max_lag) for p in (r, g)]
    assert q["comparisons"]["multiscale"] == compare_multiscale_statistics(rm, gm)
    assert q["generated"]["per_sample"][0]["compressibility"] == snapshot_compressibility_statistics(
        c, grid, policy=policy, num_k_bins=o.num_k_bins, trims=o.trims, core_trim=o.core_trim)


def test_integrated_automatic_spectral_policy_and_explicit_override():
    assert BenchmarkOptions().num_k_bins == "auto"
    with pytest.raises(ValueError, match="num_k_bins"):
        BenchmarkOptions(num_k_bins="32")
    a, grid = snapshot_fixture("periodic_quotient", "a", amplitude=1.)
    b, _ = snapshot_fixture("periodic_quotient", "b", amplitude=2.)
    reference = population([a, b], "reference")
    generated = population([replace(a, sample_id="g")], "generated")
    args = dict(reference_policy="periodic_quotient", generated_policy="periodic_quotient")
    auto = evaluate_periodic_hit(reference, generated, grid, **args,
                                 options=replace(OPTIONS, num_k_bins="auto"))
    fixed = evaluate_periodic_hit(reference, generated, grid, **args,
                                  options=replace(OPTIONS, num_k_bins=2))
    metadata = auto["spectral_binning"]
    assert metadata["requested_num_k_bins"] == "auto"
    assert metadata["resolved_num_k_bins"] == auto["options"]["num_k_bins"] == 2
    assert fixed["spectral_binning"]["requested_num_k_bins"] == 2
    assert metadata["nominal_shell_width_rad_m"] == pytest.approx(2*np.pi/grid.native_mesh.periodic_lengths[0])
    assert auto["comparisons"] == fixed["comparisons"]
    for role in ("reference", "generated"):
        for row in auto[role]["per_sample"]:
            spec = row["multiscale"]["spectra"]["velocity_energy"]
            helm = row["compressibility"]["helmholtz_covariance"]
            for name in ("k_edges_rad_m", "k_rad_m", "mode_count"):
                assert spec[name] == helm[name]
            assert len(spec["mode_count"]) == 2
    json.dumps(auto, allow_nan=False)
