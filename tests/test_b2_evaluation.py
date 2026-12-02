"""B2 integrated regression, physical support and portable report verification."""

import csv
import json
from dataclasses import replace

import numpy as np
import pytest

from cfdbenchmark.contracts import Case, Field
from cfdbenchmark.evaluation import evaluate_periodic_hit
from cfdbenchmark.metrics import (
    augment_snapshot_thermodynamics, configure_case_thermodynamics, favre_velocity_report,
    population_joint_statistics, snapshot_favre_energy_spectrum, thermodynamic_report,
)
from cfdbenchmark.reporting import write_report
from test_evaluation import OPTIONS, population
from test_multiscale import snapshot_fixture


def physical_snapshot(policy="periodic_quotient", sid="a", amplitude=1., *, model="calorically_perfect_gas"):
    s, grid = snapshot_fixture(policy, sid, amplitude=amplitude)
    coords = s.mesh.coordinates
    # Positive periodic variations of rho and T, including repeated endpoints.
    # Construct phases from integer indices; modulo indices first for exact endpoints.
    ix = np.rint((coords[:, 0]-grid.native_mesh.coordinates[:, 0].min())/.2).astype(int)%4
    iy = np.rint((coords[:, 1]-grid.native_mesh.coordinates[:, 1].min())/.2).astype(int)%4
    rho = 2.+.2*np.sin(ix*np.pi/2)
    temperature = 300.+10.*amplitude*np.cos(iy*np.pi/2)
    velocity = np.column_stack([s.fields[name].values/s.fields["rho"].values
                                for name in ("rhou", "rhov", "rhow")])
    parameters = dict(gas_constant_J_kg_K=200., gamma=1.4, internal_energy_offset_J_kg=0.)
    cfg = dict(case_id=s.case.case_id, model=model, parameters=parameters, provenance="manufactured")
    if model == "tabulated_ideal_gas":
        cfg["parameters"] = dict(gas_constant_J_kg_K=200.)
        cfg["table"] = dict(temperature_K=[0.,200.,400.,600.],
                            specific_internal_energy_J_kg=[0.,1e5,2e5,3e5])
    case = configure_case_thermodynamics(s.case, cfg)
    values = np.column_stack([rho, rho[:,None]*velocity,
                             rho*(500.*temperature+.5*np.sum(velocity**2,axis=1))])
    fields = {name:Field(values[:,i], field.unit, "node") for i,(name,field) in enumerate(s.fields.items())}
    return replace(s,case=case,fields=fields),grid


def evaluate(rows, generated, grid, *, reference_policy="periodic_quotient",
             generated_policy="periodic_quotient", options=None, rc=None, gc=None):
    if options is None:
        options = replace(OPTIONS, enable_b2=True, num_k_bins="auto", joint_histogram_bins=8)
    return evaluate_periodic_hit(population(rows,"reference",rc), population(generated,"generated",gc),
                                 grid, reference_policy=reference_policy,
                                 generated_policy=generated_policy, options=options)


@pytest.mark.parametrize("model", ["calorically_perfect_gas","tabulated_ideal_gas"])
def test_identical_ensembles_match_standalone_and_keep_b1_unchanged(model):
    a,grid = physical_snapshot(model=model)
    b,_ = physical_snapshot(sid="b",amplitude=2.,model=model)
    g = [replace(a,sample_id="g1"),replace(b,sample_id="g2")]
    rc,gc = [],[]
    options = replace(OPTIONS,enable_b2=True,num_k_bins="auto",joint_histogram_bins=8)
    q = evaluate([a,b],g,grid,options=options,rc=rc,gc=gc)
    legacy = evaluate([a,b],g,grid,options=replace(options,enable_b2=False))
    assert rc == ["a","b","a","b"] and gc == ["g1","g2"]
    assert q["comparisons"] == legacy["comparisons"] and "b2" not in legacy
    extra = q["b2"]
    assert extra["protocol"] == "integrated_b2_si_v1"
    assert extra["reference"]["availability"]["thermodynamics/unique"]["admissible_count"] == 2
    row = extra["reference"]["per_sample"][0]
    assert row["thermodynamics"]["stored"] == thermodynamic_report(a)
    standalone = favre_velocity_report(a)
    assert row["favre"] == {**standalone,"mesh_id":row["favre"]["mesh_id"]}
    spectrum = row["multiscale"]["spectra"]["favre_energy"]
    assert spectrum == snapshot_favre_energy_spectrum(a,grid,policy="periodic_quotient",num_k_bins=2)
    assert spectrum["accounting"]["fourier_total"] == pytest.approx(
        row["favre"]["kinetic_energy"]["mean_density_J_m3"]["fluctuation"])
    assert spectrum["k_edges_rad_m"] == q["reference"]["per_sample"][0]["multiscale"]["spectra"]["velocity_energy"]["k_edges_rad_m"]
    assert extra["comparisons"]["scalars"]["favre/tke"]["wasserstein_1"] == 0.
    assert extra["comparisons"]["scalars"]["spectrum/favre_energy/zero_mode"]["wasserstein_1"] == 0.
    stats = extra["comparisons"]["thermodynamic_statistics"]["variables"]["pressure_eos"]
    assert stats["histogram_total_variation"] == 0.
    assert stats["spatial_wasserstein_approx"]["value"] == 0.
    p = population([augment_snapshot_thermodynamics(s) for s in (a,b)],"reference")
    j = population_joint_statistics(p,bins=extra["calibration"]["joint_settings"]["bins"])
    j.pop("per_sample")
    assert extra["reference"]["joint_statistics"] == j
    for measures in extra["comparisons"]["joint_statistics"]["pairs"].values():
        for entry in measures.values():
            assert entry["histogram_total_variation"] == 0.
    assert "histogram" not in row["joint_statistics"]["rho|temperature_eos"]["volume"]
    for role in ("reference","generated"):
        for section in ("multiscale","thermodynamic_statistics","joint_statistics"):
            assert "per_sample" not in extra[role][section]
    json.dumps(q,allow_nan=False)


def test_native_endpoint_defect_is_separate_from_unique_thermodynamics():
    a,grid = physical_snapshot("keep")
    g = replace(a,sample_id="g")
    duplicate = np.setdiff1d(np.arange(len(g.mesh.coordinates)),grid.retained)[0]
    rho = g.fields["rho"].values.copy()
    rho[duplicate] = -1.
    g = replace(g,fields={**g.fields,"rho":Field(rho,"kg/m^3","node")})
    q = evaluate([a],[g],grid,reference_policy="keep",generated_policy="keep")
    r = q["b2"]["generated"]["per_sample"][0]
    assert not r["thermodynamics"]["stored"]["thermodynamic_admissible"]
    assert r["thermodynamics"]["unique"]["thermodynamic_admissible"]
    assert r["multiscale"]["spectra"]["favre_energy"]["endpoint_audit"]["rho"]["mismatched_finite_pairs"] == 1
    assert q["b2"]["comparisons"]["scalars"]["favre/tke"]["wasserstein_1"] == 0.


def test_mixed_endpoint_policies_compare_only_unique_thermodynamics():
    a,grid = physical_snapshot("keep")
    g,_ = physical_snapshot("periodic_quotient","g")
    q = evaluate([a],[g],grid,reference_policy="keep")
    assert not any(k.startswith("thermodynamics/stored/") for k in q["b2"]["comparisons"]["scalars"])
    assert q["b2"]["comparisons"]["scalars"]["favre/tke"]["wasserstein_1"] == 0.


def test_no_eos_and_no_histogram_calibration_remain_explicit():
    a,grid = physical_snapshot()
    a = replace(a,case=Case(a.case.case_id))
    g = replace(a,sample_id="g")
    rc,gc = [],[]
    options = replace(OPTIONS,enable_b2=True,histogram_bins=0,joint_histogram_bins=0)
    q = evaluate([a],[g],grid,options=options,rc=rc,gc=gc)
    assert rc == ["a"] and gc == ["g"]
    b = q["b2"]
    assert b["reference"]["availability"]["thermodynamics/unique"]["available_count"] == 0
    assert b["reference"]["availability"]["favre"]["available_count"] == 1
    assert b["reference"]["availability"]["favre_spectrum"]["available_count"] == 1
    assert b["reference"]["thermodynamic_statistics"]["variables"]["pressure_eos"]["available_count"] == 0
    assert b["comparisons"]["joint_statistics"]["pairs"]["rho|temperature_eos"]["mass"]["histogram_scope"] == "unavailable"
    json.dumps(q,allow_nan=False)


def test_joint_calibration_still_runs_when_marginals_disabled():
    a,grid = physical_snapshot()
    g = replace(a,sample_id="g")
    rc,gc = [],[]
    q = evaluate([a],[g],grid,options=replace(OPTIONS,enable_b2=True,histogram_bins=0,joint_histogram_bins=8),
                 rc=rc,gc=gc)
    assert rc == ["a","a"] and gc == ["g"]
    b = q["b2"]
    assert b["calibration"]["marginal_edges_si"] == {}
    assert len(b["calibration"]["joint_settings"]["bins"]["temperature_eos"]) == 9
    assert b["comparisons"]["joint_statistics"]["pairs"]["rho|temperature_eos"]["volume"]["histogram_total_variation"] == 0.


def test_out_of_table_energy_invalidates_thermodynamic_not_velocity_diagnostics():
    a,grid = physical_snapshot(model="tabulated_ideal_gas")
    g = replace(a,sample_id="g")
    energy = g.fields["rhoE"].values.copy()
    energy[0] = 1e9
    g = replace(g,fields={**g.fields,"rhoE":Field(energy,"J/m^3","node")})
    q = evaluate([a],[replace(a,sample_id="valid"),g],grid)
    b = q["b2"]
    row = b["generated"]["per_sample"][1]
    assert not row["thermodynamics"]["unique"]["thermodynamic_admissible"]
    assert row["thermodynamics"]["unique"]["fractions"]["outside_table_energy_range"]["count"] == 1
    assert row["favre"]["status"] == "ok"
    assert row["multiscale"]["spectra"]["favre_energy"]["status"] == "ok"
    p = b["comparisons"]["joint_statistics"]["pairs"]["rho|temperature_eos"]["mass"]
    assert p["histogram_scope"] == "available_subset" and p["generated_histogram_available"] == 1
    assert b["comparisons"]["scalars"]["favre/tke"]["scope"] == "complete"
    json.dumps(q,allow_nan=False)


def test_caloric_table_mismatch_and_reserved_field_names_are_rejected():
    a,grid = physical_snapshot(model="tabulated_ideal_gas")
    g = replace(a,sample_id="g")
    metadata = {**g.case.metadata,"eos_table":{**g.case.metadata["eos_table"],
                                               "specific_internal_energy_J_kg":[0.,1e5,2e5,4e5]}}
    with pytest.raises(ValueError,match="case physical metadata"):
        evaluate([a],[replace(g,case=replace(g.case,metadata=metadata))],grid)
    bad = replace(g,fields={**g.fields,"pressure_eos":Field(np.ones(64),"Pa","node")})
    with pytest.raises(ValueError,match="reserves EOS-derived"):
        evaluate([a],[bad],grid)


def test_b2_spectral_bands_exclude_zero_and_preserve_retained_energy():
    a,grid = physical_snapshot()
    q = evaluate([a],[replace(a,sample_id="g")],grid)
    b = q["b2"]
    s = b["reference"]["per_sample"][0]["multiscale"]["spectra"]["favre_energy"]
    bands = b["comparisons"]["spectral_bands"]
    values = bands["reference_values"]["a"]
    assert sum(v for k,v in values.items() if k.startswith("spectrum/favre_energy/") and v is not None) == pytest.approx(s["accounting"]["retained"])
    assert all(v["unit"]=="J/m^3" for k,v in bands["observables"].items() if k.startswith("spectrum/favre_energy/"))


def test_b2_report_csv_json_and_plots(tmp_path):
    pytest.importorskip("matplotlib")
    a,grid = physical_snapshot()
    q = evaluate([a],[replace(a,sample_id="g")],grid)
    out = write_report(q,tmp_path/"out",plots=True)
    data = json.loads((out/"summary.json").read_text())
    assert data["b2"]["protocol"] == "integrated_b2_si_v1"
    for filename in ("b2_scalar_comparisons","b2_marginal_comparisons","b2_spectral_band_comparisons",
                     "b2_curve_comparisons","b2_joint_comparisons","b2_histograms","b2_joint_histograms"):
        with (out/f"{filename}.csv").open() as handle:
            assert list(csv.DictReader(handle))
    with (out/"b2_joint_histograms.csv").open() as handle:
        rows = [r for r in csv.DictReader(handle) if r["pair"]=="rho|temperature_eos" and r["measure"]=="volume"
                and r["role"]=="reference"]
    assert len(rows)==100 and sum(float(r["probability"]) for r in rows)==pytest.approx(1.)
    assert all(not r["density"] for r in rows if r["x_bin_type"]!="interior" or r["y_bin_type"]!="interior")
    assert (out/"plots"/"b2_favre_spectrum.png").is_file()
    assert (out/"plots"/"b2_joint_00_volume.png").is_file()


def test_b2_option_validation():
    with pytest.raises(ValueError,match="enable_b2"):
        replace(OPTIONS,enable_b2=1)
    with pytest.raises(ValueError,match="joint_histogram_bins"):
        replace(OPTIONS,joint_histogram_bins=-1)


def test_cli_hash_pinned_avbp_eos_and_replay(tmp_path, capsys):
    h5py = pytest.importorskip("h5py")
    torch = pytest.importorskip("torch")
    yaml = pytest.importorskip("yaml")
    from cfdbenchmark.__main__ import main
    from test_io import CHANNELS, NAMES, SCALES, record
    from test_tabulated_thermodynamics import avbp_fixture

    eos_dir = tmp_path/"eos"
    eos_dir.mkdir()
    database, cfg = avbp_fixture(eos_dir)
    cfg["case_id"] = "fixture"
    (eos_dir/"air.json").write_text(json.dumps(cfg))
    a, grid = physical_snapshot()
    b, _ = physical_snapshot(sid="b", amplitude=2.)
    mesh = grid.native_mesh
    with h5py.File(tmp_path/"mesh.h5", "w") as f:
        for i, name in enumerate("xyz"):
            f[f"Coordinates/{name}"] = mesh.coordinates[:, i]
        f["Connectivity/hex->node"] = mesh.cells+1
    (tmp_path/"case.yaml").write_text(yaml.safe_dump(dict(case_id="fixture", reference_scheme="fixture",
        references=dict(rho_ref=record(2., "kg/m^3"), U_ref=record(3., "m/s")))))
    (tmp_path/"manifest.json").write_text(json.dumps(dict(train_ids=["train"], validation_ids=["a","b"])))
    states = []
    for s in (a,b):
        q = np.column_stack([s.fields[n].values for n in NAMES])
        rho = q[:,0]
        u = q[:,1:4]/rho[:,None]
        k = .5*np.sum(u*u, axis=1)
        # Match the independent manufactured AVBP table in avbp_fixture:
        # cv=500 on [0,100], then 600 J/(kg K) above 100 K.
        temperature = (q[:,4]/rho-k)/500.
        q[:,4] = rho*(50000.+600.*(temperature-100.)+k)
        states.append(q/SCALES)
    q = torch.tensor(np.concatenate(states),dtype=torch.float32)
    torch.save(dict(reference_ids=("a","b"), generated_ids=("g0","g1"),
                    node_counts=(64,64),channel_names=CHANNELS,reference_population="validation",
                    generated_reference_pairing=False,target_nondimensional=q,generated_nondimensional=q),
               tmp_path/"gen.pt")
    config = dict(artifact="gen.pt",manifest="manifest.json",case_file="case.yaml",mesh_file="mesh.h5",
                  eos_file="eos/air.json",source_shape=[5,5,5],periodic_lengths_m=[.8]*3,
                  split="validation",endpoint_policy="periodic_quotient",mesh_order_provenance="manufactured",
                  options=dict(enable_b2=True,max_lag=2,num_k_bins="auto",histogram_bins=8,
                               joint_histogram_bins=8,spatial_w1_points=8))
    config_path = tmp_path/"config.json"
    config_path.write_text(json.dumps(config))
    out = tmp_path/"out"
    main(["--config",str(config_path),"--output",str(out),"--hash-artifact"])
    assert "Completed 2 reference and 2 generated" in capsys.readouterr().out
    report = json.loads((out/"summary.json").read_text())
    source = report["b2"]["case"]["eos_source"]
    assert source["sha256"] == cfg["avbp_species_database"]["sha256"]
    assert report["case"]["eos_parameters"]["gas_constant_J_kg_K"] == 200.
    assert report["run_provenance"]["files"]["eos_species_database"]["sha256"] == source["sha256"]
    assert len(report["run_provenance"]["files"]["eos_file"]["sha256"]) == 64
    assert report["options"]["num_k_bins"] == 2
    assert report["b2"]["reference"]["availability"]["thermodynamics/unique"]["admissible_count"] == 2
    stats = report["b2"]["reference"]["thermodynamic_statistics"]["variables"]["temperature_eos"]
    assert stats["mixture"]["mean"] == pytest.approx(300.,abs=1e-4)
    assert report["b2"]["comparisons"]["scalars"]["favre/tke"]["wasserstein_1"] == 0.
    replay = tmp_path/"replay"
    main(["--from-report",str(out/"summary.json"),"--output",str(replay)])
    replay_report = json.loads((replay/"summary.json").read_text())
    assert replay_report["b2"] == report["b2"]
    assert replay_report["comparisons"] == report["comparisons"]
    database.write_text(database.read_text()+"! altered input\n")
    with pytest.raises(ValueError,match="SHA256 mismatch"):
        main(["--config",str(config_path),"--output",str(tmp_path/"bad")])
    assert not (tmp_path/"bad").exists()
    config["options"]["enable_b2"] = False
    config_path.write_text(json.dumps(config))
    with pytest.raises(SystemExit):
        main(["--config",str(config_path),"--output",str(tmp_path/"disabled")])
