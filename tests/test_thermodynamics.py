"""Manufactured constant-caloric states and independent native-field checks."""

import json
from dataclasses import replace

import numpy as np
import pytest

from cfdbenchmark.contracts import CONSERVATIVE_UNITS, Case, Field, Mesh, Snapshot
from cfdbenchmark.metrics.thermodynamics import (
    EOS_MODEL, augment_snapshot_thermodynamics, compare_native_thermodynamics,
    configure_case_thermodynamics, reconstruct_thermodynamics, thermodynamic_report,
)


PARAMETERS = dict(gamma=1.4, gas_constant_J_kg_K=287., internal_energy_offset_J_kg=12345.,
                  entropy_reference_temperature_K=300., entropy_reference_density_kg_m3=1.2)


def configuration(parameters=None, **kwargs):
    return dict(case_id="manufactured", model=EOS_MODEL,
                parameters=PARAMETERS.copy() if parameters is None else parameters,
                provenance="manufactured analytic equation", **kwargs)


def case(parameters=None):
    return configure_case_thermodynamics(Case("manufactured"), configuration(parameters))


def snapshot(rho=(1.2, 2.4), temperature=(300., 600.), velocity=((3., 4., 0.), (0., 0., 10.)),
             *, parameters=None, weights=(1., 3.), native=True):
    c = case(parameters)
    rho, t, u = np.asarray(rho, float), np.asarray(temperature, float), np.asarray(velocity, float)
    p = rho*c.eos_parameters["gas_constant_J_kg_K"]*t
    cv = c.eos_parameters["gas_constant_J_kg_K"]/(c.eos_parameters["gamma"]-1)
    e = c.eos_parameters["internal_energy_offset_J_kg"]+cv*t
    q = np.column_stack((rho, rho[:, None]*u, rho*(e+.5*np.sum(u*u, axis=1))))
    mesh = Mesh("manufactured", np.zeros((len(rho), 3)), node_weights=weights)
    fields = {name: Field(q[:, j], unit, "node") for j, (name, unit) in enumerate(CONSERVATIVE_UNITS.items())}
    if native:
        fields.update(pressure=Field(p, "Pa", "node"), temperature=Field(t, "K", "node"))
    return Snapshot("s", mesh, c, fields)


def test_analytic_reconstruction_and_relative_entropy():
    s = snapshot()
    r = reconstruct_thermodynamics(s)
    cv = 287./.4
    np.testing.assert_allclose(r["specific_internal_energy"].values, 12345.+cv*np.array([300.,600.]))
    np.testing.assert_allclose(r["specific_thermal_energy"].values, cv*np.array([300.,600.]))
    np.testing.assert_allclose(r["pressure_eos"].values, s.fields["pressure"].values)
    np.testing.assert_allclose(r["temperature_eos"].values, [300.,600.])
    a = np.sqrt(1.4*287*np.array([300.,600.]))
    np.testing.assert_allclose(r["sound_speed_eos"].values, a)
    np.testing.assert_allclose(r["mach_local_eos"].values, np.array([5.,10.])/a)
    np.testing.assert_allclose(r["entropy_relative_eos"].values, [0.,(cv-287)*np.log(2)], atol=1e-10)
    assert r["pressure_eos"].unit == "Pa" and r["entropy_relative_eos"].unit == "J/(kg*K)"
    report = thermodynamic_report(s)
    assert report["thermodynamic_admissible"]
    assert report["cv_J_kg_K"] == pytest.approx(cv)
    assert report["cp_J_kg_K"] == pytest.approx(cv+287)
    json.dumps(report, allow_nan=False)


def test_energy_datum_shift_invariance_even_when_raw_e_negative():
    shifted = {**PARAMETERS, "internal_energy_offset_J_kg": -1e6}
    a, b = [reconstruct_thermodynamics(snapshot(parameters=p)) for p in (PARAMETERS, shifted)]
    assert np.all(b["specific_internal_energy"].values < 0)
    for key in a.keys()-{"specific_internal_energy"}:
        np.testing.assert_allclose(a[key].values, b[key].values, atol=1e-10)
    assert thermodynamic_report(snapshot(parameters=shifted))["thermodynamic_admissible"]


def test_galilean_invariance_of_thermodynamic_fields_not_local_mach():
    u = np.array([[3., 4., 0.], [0., 0., 10.]])
    a, b = [reconstruct_thermodynamics(snapshot(velocity=v)) for v in (u, u+[100., -50., 30.])]
    for key in a.keys()-{"mach_local_eos"}:
        np.testing.assert_allclose(a[key].values, b[key].values, atol=1e-10)
    assert not np.allclose(a["mach_local_eos"].values, b["mach_local_eos"].values)


def test_entropy_requires_explicit_reference_pair_and_is_not_absolute():
    p = {k:v for k,v in PARAMETERS.items() if not k.startswith("entropy_")}
    s = snapshot(parameters=p)
    assert "entropy_relative_eos" not in reconstruct_thermodynamics(s)
    assert thermodynamic_report(s)["entropy_status"] == "reference_state_not_supplied"
    with pytest.raises(ValueError, match="entropy requires both"):
        case({**p, "entropy_reference_temperature_K": 300.})


def test_invalid_states_preserved_and_weighted_counts():
    s = snapshot(rho=(1.,1.,-1.,1.), temperature=(300.,-20.,300.,300.),
                 velocity=((0.,0.,0.),)*4, weights=(1.,2.,3.,4.))
    q = s.fields["rhoE"].values.copy()
    q[3] = np.nan
    s = replace(s, fields={**s.fields, "rhoE": Field(q,"J/m^3","node")})
    r = reconstruct_thermodynamics(s)
    np.testing.assert_allclose(r["temperature_eos"].values[:2], [300.,-20.])
    assert r["pressure_eos"].values[1] < 0
    assert np.isnan(r["sound_speed_eos"].values[1:]).all()
    assert np.isnan(r["mach_local_eos"].values[1:]).all()
    assert np.isnan(r["temperature_eos"].values[2:]).all()
    audit = thermodynamic_report(s)
    assert not audit["thermodynamic_admissible"]
    assert audit["fractions"]["density_invalid"]["weighted_fraction"] == .3
    assert audit["fractions"]["thermodynamic_state_invalid"]["weighted_fraction"] == .9
    assert audit["fractions"]["thermodynamic_state_invalid"]["stored_fraction"] == .75
    assert audit["finite_minima"]["temperature_eos"]["value"] == pytest.approx(-20.)
    assert np.isnan(s.fields["rhoE"].values[-1])
    json.dumps(audit, allow_nan=False)


def test_zero_thermal_energy_and_missing_quadrature():
    s = snapshot(temperature=(0.,300.), velocity=((0.,0.,0.),)*2, weights=None)
    r = reconstruct_thermodynamics(s)
    assert r["temperature_eos"].values[0] == 0
    assert r["pressure_eos"].values[0] == 0
    assert np.isnan(r["sound_speed_eos"].values[0])
    f = thermodynamic_report(s)["fractions"]["temperature_eos_invalid"]
    assert f["stored_fraction"] == .5 and f["weighted_fraction"] is None


def test_nonrepresentable_state_is_not_clipped():
    s = snapshot()
    rho = Field(np.array([1e-300, 1.]), "kg/m^3", "node")
    mx = Field(np.array([1e300, 0.]), "kg/(m^2*s)", "node")
    s = replace(s, fields={**s.fields, "rho": rho, "rhou": mx})
    r = reconstruct_thermodynamics(s)
    assert np.isnan(r["pressure_eos"].values[0])
    assert not thermodynamic_report(s)["thermodynamic_admissible"]


def test_cell_supported_state_and_area_measures():
    s = snapshot(rho=(1.2,), temperature=(300.,), velocity=((0.,0.,0.),), weights=(1.,))
    mesh = Mesh("tri", np.array([[0.,0.],[1.,0.],[0.,1.]]), cells=np.array([[0,1,2]]),
                cell_type="tri", cell_weights=[.5])
    s = replace(s, mesh=mesh, fields={k:Field(v.values,v.unit,"cell") for k,v in s.fields.items()})
    assert reconstruct_thermodynamics(s)["pressure_eos"].support == "cell"
    r = thermodynamic_report(s)
    assert r["measure_unit"] == "m^2" and r["support"] == "cell"
    assert r["fractions"]["thermodynamic_state_invalid"]["denominator_measure"] == .5


def test_missing_eos_no_inference_from_reference_scales():
    s = replace(snapshot(), case=Case("manufactured", reference_scales={"T_ref":300., "U_ref":17.}))
    with pytest.raises(ValueError, match="explicit.*EOS required"):
        reconstruct_thermodynamics(s)
    assert thermodynamic_report(s)["status"] == "unavailable"


@pytest.mark.parametrize("key,value", [("gamma",1.), ("gamma",True), ("gamma",np.nan),
    ("gas_constant_J_kg_K",0.), ("internal_energy_offset_J_kg",None),
    ("entropy_reference_temperature_K",-1.), ("entropy_reference_density_kg_m3",0.),
    ("unexpected",1.)])
def test_invalid_parameters_rejected(key,value):
    with pytest.raises(ValueError):
        case({**PARAMETERS,key:value})


def test_missing_datum_rejected_and_conflicting_eos_not_overwritten():
    p = {k:v for k,v in PARAMETERS.items() if k != "internal_energy_offset_J_kg"}
    with pytest.raises(ValueError, match="explicit gamma"):
        case(p)
    with pytest.raises(ValueError, match="conflicts"):
        configure_case_thermodynamics(case(), configuration({**PARAMETERS,"gamma":1.3}))
    for updates in ({"case_id":"other"}, {"model":"unknown"}, {"provenance":""}):
        with pytest.raises(ValueError):
            configure_case_thermodynamics(Case("manufactured"), {**configuration(),**updates})


def test_missing_and_mixed_conservative_support():
    s = snapshot()
    missing = replace(s, fields={"rho":s.fields["rho"]})
    assert "missing conservative fields" in thermodynamic_report(missing)["reason"]
    mesh = replace(s.mesh,cells=[[0,1]],cell_type="edge")
    mixed = replace(s, mesh=mesh, fields={**s.fields,"rhoE":Field(np.array([1.]),"J/m^3","cell")})
    assert "mixed conservative field support" in thermodynamic_report(mixed)["reason"]


def test_augmentation_preserves_native_fields_and_rejects_overwrite():
    s = snapshot()
    a = augment_snapshot_thermodynamics(s)
    assert a.fields["pressure"] is s.fields["pressure"]
    assert a.fields["rhoE"] is s.fields["rhoE"]
    assert "pressure_eos" not in s.fields
    assert a.provenance["thermodynamic_reconstruction"]["eos_provenance"] == "manufactured analytic equation"
    with pytest.raises(ValueError, match="already exist"):
        augment_snapshot_thermodynamics(a)


def test_native_alignment_pass_and_finite_mismatch():
    s = snapshot()
    args = dict(rtol=1e-12, pressure_atol_pa=1e-8, temperature_atol_K=1e-10)
    r = compare_native_thermodynamics(s, **args)
    assert r["pass"] and all(f["valid_count"] == 2 for f in r["fields"].values())
    p = s.fields["pressure"].values.copy()
    p[1] += 100.
    bad = replace(s, fields={**s.fields,"pressure":Field(p,"Pa","node")})
    r = compare_native_thermodynamics(bad, **args)
    assert not r["pass"] and r["fields"]["temperature"]["pass"]
    assert r["fields"]["pressure"]["mismatch_count"] == 1
    assert r["fields"]["pressure"]["max_abs_error"] == pytest.approx(100.)
    json.dumps(r,allow_nan=False)


def test_native_alignment_missing_and_invalid_points_not_omitted():
    args = dict(rtol=1e-5, pressure_atol_pa=.01, temperature_atol_K=.001)
    r = compare_native_thermodynamics(snapshot(native=False),**args)
    assert not r["pass"] and r["fields"]["pressure"]["status"] == "unavailable"
    s = snapshot()
    s = replace(s,fields={**s.fields,"temperature":Field(np.array([300.,np.nan]),"K","node")})
    r = compare_native_thermodynamics(s,**args)
    assert not r["pass"] and r["fields"]["temperature"]["invalid_count"] == 1
    assert r["fields"]["temperature"]["status"] == "unavailable"
    assert "max_abs_error" not in r["fields"]["temperature"]
    with pytest.raises(ValueError,match="nonnegative"):
        compare_native_thermodynamics(s,**{**args,"rtol":-1.})


def test_native_qualification_cli_hdf5_success_and_failure(tmp_path):
    import hashlib
    import os
    from pathlib import Path
    import subprocess
    import sys

    h5py = pytest.importorskip("h5py")
    yaml = pytest.importorskip("yaml")
    s = snapshot(rho=np.linspace(1.,2.,8), temperature=np.linspace(280.,330.,8),
                 velocity=np.tile([3.,4.,0.],(8,1)), weights=None)
    mesh_path, ref_path = tmp_path/"mesh.h5", tmp_path/"ref.h5"
    with h5py.File(mesh_path,"w") as f:
        xyz = np.indices((2,2,2)).reshape(3,-1).astype(float)
        for i,k in enumerate("xyz"):
            f[f"Coordinates/{k}"] = xyz[i]
        f["Connectivity/hex->node"] = np.arange(1,9)[None,:]
    with h5py.File(ref_path,"w") as f:
        for name in CONSERVATIVE_UNITS:
            f[f"GaseousPhase/{name}"] = s.fields[name].values
        for name in ("pressure","temperature"):
            f[f"Additionals/{name}"] = s.fields[name].values
    def record(value, unit):
        return dict(value=value, units=unit, definition="manufactured", provenance="test",
                    inference_available=True)
    case_path, eos_path = tmp_path/"case.yaml", tmp_path/"eos.json"
    case_path.write_text(yaml.safe_dump(dict(case_id="manufactured", reference_scheme="fixture",
        references=dict(rho_ref=record(1.,"kg/m^3"), U_ref=record(5.,"m/s")))))
    eos_path.write_text(json.dumps(configuration()))
    root = Path(__file__).resolve().parents[1]
    env = dict(os.environ, PYTHONPATH=str(root/"src"))
    args = [sys.executable,str(root/"examples"/"verify_thermodynamics.py"),
            "--case-file",str(case_path),"--eos-file",str(eos_path),
            "--mesh-file",str(mesh_path),"--reference-file",str(ref_path),
            "--reference-id","manufactured","--mesh-order-provenance","manufactured native order",
            "--rtol","1e-10","--pressure-atol-pa","1e-8","--temperature-atol-k","1e-9"]
    result = subprocess.run(args,capture_output=True,text=True,env=env,check=True)
    report = json.loads(result.stdout)
    assert report["pass"] and report["admissibility"]["thermodynamic_admissible"]
    assert report["provenance"]["eos_file_sha256"] == hashlib.sha256(eos_path.read_bytes()).hexdigest()
    assert report["alignment"]["fields"]["temperature"]["valid_count"] == 8
    eos_path.write_text(json.dumps(configuration({**PARAMETERS,"internal_energy_offset_J_kg":0.})))
    result = subprocess.run(args,capture_output=True,text=True,env=env)
    assert result.returncode == 1 and not json.loads(result.stdout)["pass"]
