"""B3 integration: physical availability, common calibration and replay."""

import csv
import hashlib
import json
from dataclasses import replace

import numpy as np
import pytest

from cfdbenchmark.contracts import Case, Field
from cfdbenchmark.metrics import (
    configure_case_transport, snapshot_pressure_dilatation, snapshot_viscous_dissipation,
)
from cfdbenchmark.reporting import write_report
from test_b2_evaluation import evaluate, physical_snapshot
from test_evaluation import OPTIONS
from test_viscous_dissipation import configuration


B3_OPTIONS = replace(OPTIONS, enable_b2=True, enable_b3=True, joint_histogram_bins=8)


def configured(snapshot, model):
    if model is None:
        return snapshot
    cfg = configuration(model, bulk=2e-6)
    cfg["case_id"] = snapshot.case.case_id
    return replace(snapshot, case=configure_case_transport(snapshot.case, cfg))


@pytest.mark.parametrize("model", ["constant_dynamic_viscosity", "sutherland_dynamic_viscosity"])
def test_identical_ensembles_preserve_b1_b2_and_match_standalone(model):
    a, grid = physical_snapshot()
    b, _ = physical_snapshot(sid="b", amplitude=2.)
    a,b = configured(a,model),configured(b,model)
    g = [replace(a,sample_id="g1"), replace(b,sample_id="g2")]
    rc,gc = [],[]
    report = evaluate([a,b],g,grid,options=B3_OPTIONS,rc=rc,gc=gc)
    legacy = evaluate([a,b],g,grid,options=replace(B3_OPTIONS,enable_b3=False))
    assert rc == ["a","b","a","b"] and gc == ["g1","g2"]
    assert report["comparisons"] == legacy["comparisons"]
    assert report["b2"]["comparisons"] == legacy["b2"]["comparisons"]
    assert "b3" not in legacy
    q = report["b3"]
    assert q["protocol"] == "integrated_b3_si_v1"
    assert q["case"]["transport"]["model"] == model
    row = q["reference"]["per_sample"][0]
    pressure = snapshot_pressure_dilatation(a,grid,policy="periodic_quotient")
    dissipation = snapshot_viscous_dissipation(a,grid,policy="periodic_quotient")
    assert row["pressure_dilatation"]["mean_conversion_W_m3"] == pytest.approx(
        pressure["mean_conversion_W_m3"],abs=1e-8)
    assert row["dissipation"]["mean_dissipation_W_m3"] == pytest.approx(dissipation["mean_dissipation_W_m3"])
    for family in ("kinematics","pressure_dilatation","dissipation"):
        assert q["reference"]["availability"][family]["available_count"] == 2
    for name in ("grad_u_x","deviatoric_strain_squared","Q_gradient","R_gradient","pressure_dilatation","dissipation_total"):
        entry = q["comparisons"]["statistics"]["variables"][name]
        assert entry["scope"] == "complete"
        assert entry["spatial_wasserstein_approx"]["value"] == 0.
        assert entry["histogram_total_variation"] == 0.
        assert "histogram" not in row["statistics"]["variables"][name]
        assert "spatial_w1_representatives" not in row["statistics"]["variables"][name]
    assert q["comparisons"]["scalars"]["dissipation/mean_dissipation_W_m3/total"]["wasserstein_1"] == 0.
    assert "per_sample" not in q["reference"]["statistics"]
    json.dumps(report,allow_nan=False)


def test_missing_transport_preserves_kinematics_and_pressure():
    a,grid = physical_snapshot()
    q = evaluate([a],[replace(a,sample_id="g")],grid,options=B3_OPTIONS)["b3"]
    assert q["case"]["transport"] is None
    availability = q["reference"]["availability"]
    assert availability["kinematics"]["available_count"] == 1
    assert availability["pressure_dilatation"]["available_count"] == 1
    assert availability["dissipation"]["available_count"] == 0
    assert q["comparisons"]["scalars"]["dissipation/mean_dissipation_W_m3/total"]["scope"] == "unavailable"
    assert q["comparisons"]["statistics"]["variables"]["dissipation_total"]["scope"] == "unavailable"
    assert "explicit molecular transport" in q["reference"]["per_sample"][0]["dissipation"]["reason"]
    assert "dissipation_total" in q["calibration"]["skipped"]


def test_constant_transport_without_eos_and_no_calibration_pass():
    a,grid = physical_snapshot()
    a = replace(a,case=Case(a.case.case_id),fields={k:v for k,v in a.fields.items() if k!="rhoE"})
    a = configured(a,"constant_dynamic_viscosity")
    rc,gc = [],[]
    q = evaluate([a],[replace(a,sample_id="g")],grid,
                 options=replace(B3_OPTIONS,histogram_bins=0,joint_histogram_bins=0),rc=rc,gc=gc)["b3"]
    assert rc == ["a"] and gc == ["g"]
    assert q["calibration"]["edges_si"] == {}
    availability = q["reference"]["availability"]
    assert availability["kinematics"]["available_count"] == 1
    assert availability["pressure_dilatation"]["available_count"] == 0
    assert availability["dissipation"]["available_count"] == 1


def test_invalid_thermodynamic_state_and_available_subset():
    a,grid = physical_snapshot(model="tabulated_ideal_gas")
    a = configured(a,"sutherland_dynamic_viscosity")
    energy = a.fields["rhoE"].values.copy()
    energy[0] = 1e9
    g = replace(a,sample_id="bad",fields={**a.fields,"rhoE":Field(energy,"J/m^3","node")})
    q = evaluate([a],[replace(a,sample_id="good"),g],grid,options=B3_OPTIONS)["b3"]
    assert q["generated"]["availability"]["kinematics"]["available_count"] == 2
    for family in ("pressure_dilatation","dissipation"):
        assert q["generated"]["availability"][family]["available_count"] == 1
    for name in ("pressure_dilatation","dissipation_total"):
        assert q["comparisons"]["statistics"]["variables"][name]["scope"] == "available_subset"
    assert q["comparisons"]["statistics"]["variables"]["grad_u_x"]["scope"] == "complete"
    json.dumps(q,allow_nan=False)


def test_native_duplicate_defects_and_mixed_policy_do_not_change_unique_gradient():
    a,grid = physical_snapshot("keep")
    a = configured(a,"sutherland_dynamic_viscosity")
    energy = a.fields["rhoE"].values.copy()
    index = np.setdiff1d(np.arange(len(a.mesh.coordinates)),grid.retained)[0]
    energy[index] = np.nan
    g = replace(a,sample_id="bad_duplicate",fields={**a.fields,"rhoE":Field(energy,"J/m^3","node")})
    q = evaluate([a],[g],grid,options=B3_OPTIONS,reference_policy="keep",generated_policy="keep")
    assert q["generated"]["per_sample"][0]["conservative"]["endpoint_audit"]["rhoE"]["nonfinite_pairs"] == 1
    assert q["b3"]["generated"]["availability"]["dissipation"]["available_count"] == 1
    assert q["b3"]["comparisons"]["scalars"]["dissipation/mean_dissipation_W_m3/total"]["wasserstein_1"] == 0.
    other,_ = physical_snapshot()
    other = configured(other,"sutherland_dynamic_viscosity")
    mixed = evaluate([a],[replace(other,sample_id="g")],grid,options=B3_OPTIONS,reference_policy="keep")
    assert mixed["b3"]["comparisons"]["statistics"]["variables"]["grad_u_x"]["spatial_wasserstein_approx"]["value"] == 0.


def test_transport_mismatch_and_reserved_names_are_structural():
    a,grid = physical_snapshot()
    with pytest.raises(ValueError,match="case physical metadata"):
        evaluate([a],[configured(replace(a,sample_id="g"),"constant_dynamic_viscosity")],grid,options=B3_OPTIONS)
    g = replace(a,sample_id="g",fields={**a.fields,"Q_gradient":Field(np.zeros(64),"1/s^2","node")})
    with pytest.raises(ValueError,match="reserves derived"):
        evaluate([a],[g],grid,options=B3_OPTIONS)


def test_b3_option_validation():
    with pytest.raises(ValueError,match="enable_b3"):
        replace(B3_OPTIONS,enable_b3=1)
    with pytest.raises(ValueError,match="requires enable_b2"):
        replace(B3_OPTIONS,enable_b2=False)


def test_b3_csv_json_plots_and_replay(tmp_path):
    pytest.importorskip("matplotlib")
    from cfdbenchmark.__main__ import main

    a,grid = physical_snapshot()
    a = configured(a,"sutherland_dynamic_viscosity")
    q = evaluate([a],[replace(a,sample_id="g")],grid,options=B3_OPTIONS)
    out = write_report(q,tmp_path/"out",plots=True)
    for name in ("b3_scalar_comparisons","b3_marginal_comparisons","b3_histograms","b3_availability"):
        with (out/f"{name}.csv").open() as f:
            assert list(csv.DictReader(f))
    with (out/"b3_histograms.csv").open() as f:
        rows = [r for r in csv.DictReader(f) if r["role"]=="reference" and r["field"]=="grad_u_x"]
    assert sum(float(r["probability"]) for r in rows) == pytest.approx(1.)
    assert (out/"plots"/"b3_pdf_grad_u_x.png").is_file()
    assert (out/"plots"/"b3_pdf_dissipation_total.png").is_file()
    main(["--from-report",str(out/"summary.json"),"--output",str(tmp_path/"replay")])
    data = json.loads((out/"summary.json").read_text())
    replay = json.loads((tmp_path/"replay"/"summary.json").read_text())
    assert replay["b3"] == data["b3"]
    assert replay["b2"] == data["b2"]
    assert replay["comparisons"] == data["comparisons"]


def test_cli_transport_file_provenance(tmp_path):
    h5py = pytest.importorskip("h5py")
    torch = pytest.importorskip("torch")
    yaml = pytest.importorskip("yaml")
    from cfdbenchmark.__main__ import main
    from test_io import CHANNELS, NAMES, SCALES, record

    a,grid = physical_snapshot()
    mesh = grid.native_mesh
    with h5py.File(tmp_path/"mesh.h5","w") as f:
        for i,name in enumerate("xyz"):
            f[f"Coordinates/{name}"] = mesh.coordinates[:,i]
        f["Connectivity/hex->node"] = mesh.cells+1
    (tmp_path/"case.yaml").write_text(yaml.safe_dump(dict(case_id="fixture", reference_scheme="fixture",
        references=dict(rho_ref=record(2.,"kg/m^3"),U_ref=record(3.,"m/s")))))
    (tmp_path/"manifest.json").write_text(json.dumps(dict(train_ids=["train"],validation_ids=["a"])))
    q = torch.tensor(np.column_stack([a.fields[n].values for n in NAMES])/SCALES,dtype=torch.float32)
    torch.save(dict(reference_ids=("a",),generated_ids=("g",),node_counts=(64,),channel_names=CHANNELS,
                    reference_population="validation",generated_reference_pairing=False,
                    target_nondimensional=q,generated_nondimensional=q),tmp_path/"gen.pt")
    declaration = configuration("constant_dynamic_viscosity",bulk=0.)
    declaration["case_id"] = "fixture"
    path = tmp_path/"transport.json"
    path.write_text(json.dumps(declaration))
    cfg = dict(artifact="gen.pt",manifest="manifest.json",case_file="case.yaml",mesh_file="mesh.h5",
               transport_file="transport.json",source_shape=[5,5,5],periodic_lengths_m=[.8]*3,
               split="validation",endpoint_policy="periodic_quotient",mesh_order_provenance="manufactured",
               options=dict(enable_b2=True,enable_b3=True,max_lag=2,num_k_bins="auto",
                            histogram_bins=8,joint_histogram_bins=8,spatial_w1_points=8))
    config_path = tmp_path/"config.json"
    config_path.write_text(json.dumps(cfg))
    main(["--config",str(config_path),"--output",str(tmp_path/"out")])
    report = json.loads((tmp_path/"out"/"summary.json").read_text())
    assert report["b3"]["case"]["transport"] == declaration
    assert report["run_provenance"]["files"]["transport_file"]["sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
    assert report["b3"]["reference"]["availability"]["dissipation"]["available_count"] == 1
    assert report["b3"]["reference"]["availability"]["pressure_dilatation"]["available_count"] == 0
    cfg["options"]["enable_b3"] = False
    config_path.write_text(json.dumps(cfg))
    with pytest.raises(SystemExit):
        main(["--config",str(config_path),"--output",str(tmp_path/"disabled")])
