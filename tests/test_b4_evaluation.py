"""B4.4 scale options, population integration, calibration and output regression."""

import csv
import json
from dataclasses import replace

import numpy as np
import pytest

from cfdbenchmark.b4 import FIELDS, prepare_filters, validate_filters
from cfdbenchmark.contracts import Case, Field
from cfdbenchmark.metrics import snapshot_sgs_transfers
from cfdbenchmark.reporting import write_report
from test_b2_evaluation import evaluate
from test_evaluation import OPTIONS
from test_sgs_transfer_snapshot import wave_snapshot
from test_filtered_favre_snapshot import physical_snapshot


B4_OPTIONS = replace(OPTIONS, enable_b2=True, enable_b4=True,
                     b4_filters=(("top_hat", .2), ("top_hat", .4), ("gaussian", .4)),
                     joint_histogram_bins=8)


@pytest.mark.parametrize("filters", [None, "top_hat", [("top_hat",)], [("box", .4)],
                                    [("gaussian", False)], [("gaussian", -1.)],
                                    [("gaussian", np.nan)], [("top_hat", np.inf)],
                                    [("top_hat", .4), ("top_hat", .4)]])
def test_invalid_filter_configuration(filters):
    with pytest.raises(ValueError):
        validate_filters(filters)


def test_options_and_filter_metadata():
    options = replace(B4_OPTIONS, b4_filters=[["gaussian", .4], ["top_hat", .4]])
    assert options.b4_filters == (("gaussian", .4), ("top_hat", .4))
    with pytest.raises(ValueError, match="requires enable_b2"):
        replace(options, enable_b2=False)
    with pytest.raises(ValueError, match="nonempty"):
        replace(options, b4_filters=())
    with pytest.raises(ValueError, match="disabled B4"):
        replace(options, enable_b4=False)
    with pytest.raises(ValueError, match="boolean"):
        replace(options, enable_b4=1)
    _, grid = wave_snapshot()
    with pytest.raises(ValueError, match="filter width"):
        prepare_filters(grid, (("top_hat", 1.6),))


@pytest.mark.parametrize("model", ["calorically_perfect_gas", "tabulated_ideal_gas"])
def test_identical_ensembles_shared_passes_and_standalone_parity(model):
    a, grid = wave_snapshot(model=model)
    b = replace(a, sample_id="b")
    generated = [replace(a, sample_id="g1"), replace(b, sample_id="g2")]
    rc, gc = [], []
    report = evaluate([a,b],generated,grid,options=B4_OPTIONS,rc=rc,gc=gc)
    legacy = evaluate([a,b],generated,grid,options=replace(B4_OPTIONS,enable_b4=False,b4_filters=()))
    assert rc == ["a","b","a","b"] and gc == ["g1","g2"]
    assert report["comparisons"] == legacy["comparisons"]
    assert report["b2"]["comparisons"] == legacy["b2"]["comparisons"]
    assert "b4" not in legacy
    q = report["b4"]
    assert q["protocol"] == "integrated_b4_si_v1"
    assert list(q["scales"]) == ["scale_000","scale_001","scale_002"]
    for scale, (kind, width) in zip(q["scales"].values(),B4_OPTIONS.b4_filters,strict=True):
        assert scale["filter"]["kind"] == kind
        assert scale["filter"]["width_m"] == width
        assert scale["filter"]["width_over_spacing"] == pytest.approx([width/.2]*3)
        original = snapshot_sgs_transfers(a,grid,policy="periodic_quotient",width_m=width,kind=kind)
        row = scale["reference"]["per_sample"][0]
        for name in ("kinetic_sgs","pi","lambda","pi_plus_lambda","pressure_dilatation_subfilter"):
            field = original["fields"][name]
            assert row["statistics"]["variables"][name]["moments"]["mean"] == pytest.approx(field.mean(),abs=1e-8)
            entry = scale["comparisons"]["statistics"]["variables"][name]
            assert entry["scope"] == "complete"
            assert entry["spatial_wasserstein_approx"]["value"] == 0.
            assert entry["histogram_total_variation"] in (None,0.)
            assert "histogram" not in row["statistics"]["variables"][name]
            assert "spatial_w1_representatives" not in row["statistics"]["variables"][name]
        assert row["scalars"]["pi_plus_lambda/mean_rate_W_m3/net"] == pytest.approx(
            original["report"]["statistics"]["pi_plus_lambda"]["mean_rate_W_m3"]["net"],abs=1e-8)
        assert scale["reference"]["availability"]["total_transfer"]["available_count"] == 2
        assert "per_sample" not in scale["reference"]["statistics"]
    identity = q["scales"]["scale_000"]
    assert identity["comparisons"]["statistics"]["variables"]["kinetic_sgs"]["snapshot_comparisons"]["mean"]["reference"]["moments"]["mean"] == 0.
    assert identity["comparisons"]["scalars"]["pi_plus_lambda/mean_rate_W_m3/net"]["reference"]["moments"]["mean"] == 0.
    json.dumps(report,allow_nan=False)


def test_no_histogram_calibration_and_no_eos():
    a,grid = wave_snapshot()
    a = replace(a,case=Case(a.case.case_id),fields={k:v for k,v in a.fields.items() if k!="rhoE"})
    rc,gc = [],[]
    options = replace(B4_OPTIONS,histogram_bins=0,joint_histogram_bins=0,spatial_w1_points=0)
    q = evaluate([a],[replace(a,sample_id="g")],grid,options=options,rc=rc,gc=gc)["b4"]
    assert rc == ["a"] and gc == ["g"]
    for scale in q["scales"].values():
        assert scale["calibration"] == dict(edges_si={},skipped={})
        availability = scale["reference"]["availability"]
        assert availability["deformation"]["available_count"] == 1
        assert availability["filtered_pressure"]["available_count"] == 0
        assert availability["total_transfer"]["available_count"] == 0
        variables = scale["comparisons"]["statistics"]["variables"]
        assert variables["pi"]["scope"] == "complete"
        assert variables["pi"]["spatial_wasserstein_approx"] is None
        assert variables["lambda"]["scope"] == "unavailable"
    json.dumps(q,allow_nan=False)


def test_reference_only_bins_and_available_subset():
    a,grid = wave_snapshot()
    e = a.fields["rhoE"].values.copy()
    e[0] = 0.
    bad = replace(a,sample_id="bad",fields={**a.fields,"rhoE":Field(e,"J/m^3","node")})
    good = replace(a,sample_id="good")
    q = evaluate([a],[good,bad],grid,options=B4_OPTIONS)["b4"]
    baseline = evaluate([a],[good],grid,options=B4_OPTIONS)["b4"]
    for key, scale in q["scales"].items():
        assert scale["calibration"] == baseline["scales"][key]["calibration"]
        assert scale["generated"]["availability"]["deformation"]["available_count"] == 2
        assert scale["generated"]["availability"]["total_transfer"]["available_count"] == 1
        assert scale["comparisons"]["statistics"]["variables"]["pi"]["scope"] == "complete"
        assert scale["comparisons"]["statistics"]["variables"]["lambda"]["scope"] == "available_subset"
        assert scale["comparisons"]["scalars"]["pi_plus_lambda/mean_rate_W_m3/net"]["scope"] == "available_subset"
        assert scale["generated"]["per_sample"][1]["scalars"]["pi_plus_lambda/mean_rate_W_m3/net"] is None


def test_outside_filtered_eos_does_not_remove_pressure_work():
    a,grid = physical_snapshot(model="tabulated_ideal_gas",hot=True)
    q = evaluate([a],[replace(a,sample_id="g")],grid,options=replace(
        B4_OPTIONS,b4_filters=(("top_hat",.8),)))["b4"]["scales"]["scale_000"]
    row = q["reference"]["per_sample"][0]
    assert row["scalars"]["filtered_thermodynamics/admissible"] == 0.
    assert row["scalars"]["filtered_thermodynamics/outside_table_fraction"] == 1.
    assert row["availability"]["total_transfer"]["status"] == "ok"
    assert row["availability"]["pressure_commutator"]["status"] == "unavailable"
    assert q["comparisons"]["statistics"]["variables"]["pressure_resolved"]["scope"] == "unavailable"
    assert q["comparisons"]["statistics"]["variables"]["lambda"]["scope"] == "complete"


def test_mixed_endpoint_policies_and_reserved_names():
    a,grid = wave_snapshot("keep")
    other,_ = wave_snapshot()
    e = a.fields["rhoE"].values.copy()
    i = np.setdiff1d(np.arange(len(e)),grid.retained)[0]; e[i] = np.nan
    a = replace(a,fields={**a.fields,"rhoE":Field(e,"J/m^3","node")})
    q = evaluate([a],[replace(other,sample_id="g")],grid,options=B4_OPTIONS,reference_policy="keep")
    assert q["reference"]["per_sample"][0]["conservative"]["endpoint_audit"]["rhoE"]["nonfinite_pairs"] == 1
    for scale in q["b4"]["scales"].values():
        assert scale["comparisons"]["statistics"]["variables"]["kinetic_sgs"]["spatial_wasserstein_approx"]["value"] == 0.
    other = replace(other,sample_id="g",fields={**other.fields,"tau_xy":Field(np.zeros(64),"Pa","node")})
    with pytest.raises(ValueError,match="B4 reserves derived"):
        evaluate([a],[other],grid,options=B4_OPTIONS,reference_policy="keep")


def test_b4_report_exports_and_replay(tmp_path):
    pytest.importorskip("matplotlib")
    from cfdbenchmark.__main__ import main

    a,grid = wave_snapshot()
    q = evaluate([a],[replace(a,sample_id="g")],grid,options=replace(
        B4_OPTIONS,b4_filters=(("top_hat",.4),)))
    out = write_report(q,tmp_path/"out",plots=True)
    for name in ("scalar_comparisons","marginal_comparisons","histograms","availability","scale_curves"):
        with (out/f"b4_{name}.csv").open() as f:
            rows = list(csv.DictReader(f))
            assert rows and all(row["scale"]=="scale_000" and row["filter_kind"]=="top_hat" for row in rows)
    with (out/"b4_histograms.csv").open() as f:
        rows = [r for r in csv.DictReader(f) if r["role"]=="reference" and r["field"]=="kinetic_sgs"]
    assert sum(float(r["probability"]) for r in rows) == pytest.approx(1.)
    assert (out/"plots"/"b4_pdf_scale_000_kinetic_sgs.png").is_file()
    assert (out/"plots"/"b4_curve_top_hat_kinetic_sgs.png").is_file()
    main(["--from-report",str(out/"summary.json"),"--output",str(tmp_path/"replay")])
    data = json.loads((out/"summary.json").read_text())
    replay = json.loads((tmp_path/"replay"/"summary.json").read_text())
    assert replay["b4"] == data["b4"]
    assert replay["b2"] == data["b2"]
    assert replay["comparisons"] == data["comparisons"]


def test_b3_coexists_with_b4_without_transport():
    a,grid = wave_snapshot()
    g = replace(a,sample_id="g")
    options = replace(B4_OPTIONS,enable_b3=True,b4_filters=(("top_hat",.4),))
    report = evaluate([a],[g],grid,options=options)
    legacy = evaluate([a],[g],grid,options=replace(options,enable_b4=False,b4_filters=()))
    assert report["comparisons"] == legacy["comparisons"]
    assert report["b2"]["comparisons"] == legacy["b2"]["comparisons"]
    assert report["b3"]["comparisons"] == legacy["b3"]["comparisons"]
    assert report["b3"]["reference"]["availability"]["dissipation"]["available_count"] == 0
    assert report["b4"]["scales"]["scale_000"]["reference"]["availability"]["total_transfer"]["available_count"] == 1
