"""Manufactured piecewise caloric states and AVBP species-database qualification."""

import hashlib
import json
from dataclasses import replace

import numpy as np
import pytest

from cfdbenchmark.contracts import CONSERVATIVE_UNITS, Case, Field, Mesh, Snapshot
from cfdbenchmark.io.avbp_thermodynamics import configure_eos
from cfdbenchmark.metrics.thermodynamics import (
    TABULATED_EOS_MODEL, augment_snapshot_thermodynamics, compare_native_thermodynamics,
    configure_case_thermodynamics, reconstruct_thermodynamics, thermodynamic_report,
)


R = 200.
T = np.array([0., 100., 300., 500.])
E = np.array([-1000., 49000., 169000., 309000.])
CV = np.array([500., 600., 700.])


def configuration():
    return dict(case_id="test", model=TABULATED_EOS_MODEL, provenance="manufactured",
                parameters=dict(gas_constant_J_kg_K=R, entropy_reference_temperature_K=50.,
                                entropy_reference_density_kg_m3=1.),
                table=dict(temperature_K=T.tolist(), specific_internal_energy_J_kg=E.tolist()))


def case():
    return configure_case_thermodynamics(Case("test"), configuration())


def snapshot(c, e, *, rho=1., velocity=(0.,0.,0.), weights=None):
    e = np.atleast_1d(np.asarray(e, float))
    rho = np.broadcast_to(np.asarray(rho, float), e.shape)
    u = np.broadcast_to(np.asarray(velocity, float), (len(e), 3))
    q = np.column_stack((rho, rho[:,None]*u, rho*(e+.5*np.sum(u*u, axis=1))))
    mesh = Mesh("test", np.zeros((len(e),3)), node_weights=weights)
    return Snapshot("s", mesh, c, {name:Field(q[:,i],unit,"node")
                    for i,(name,unit) in enumerate(CONSERVATIVE_UNITS.items())})


def test_analytic_intervals_and_knot_convention():
    t = np.array([50.,100.,200.,300.,400.,500.])
    e = np.array([24000.,49000.,109000.,169000.,239000.,309000.])
    cv = np.array([500.,600.,600.,700.,700.,700.])
    s = snapshot(case(), e, rho=2., velocity=(3.,4.,0.))
    r = reconstruct_thermodynamics(s)
    np.testing.assert_allclose(r["temperature_eos"].values,t)
    np.testing.assert_allclose(r["specific_internal_energy"].values,e)
    np.testing.assert_allclose(r["specific_thermal_energy"].values,e+1000.)
    np.testing.assert_allclose(r["pressure_eos"].values,2*R*t)
    np.testing.assert_allclose(r["cv_eos"].values,cv)
    np.testing.assert_allclose(r["cp_eos"].values,cv+R)
    np.testing.assert_allclose(r["gamma_eos"].values,1+R/cv)
    a = np.sqrt((1+R/cv)*R*t)
    np.testing.assert_allclose(r["sound_speed_eos"].values,a)
    np.testing.assert_allclose(r["mach_local_eos"].values,5/a)
    report = thermodynamic_report(s)
    assert report["thermodynamic_admissible"] and report["cv_J_kg_K"] is None
    assert report["protocol"] == "tabulated_ideal_gas_si_v1"
    assert report["eos_table"] == configuration()["table"]
    json.dumps(report,allow_nan=False)


def test_integrated_relative_entropy_across_knots():
    t = np.array([25.,50.,100.,300.,400.,500.])
    r = reconstruct_thermodynamics(snapshot(case(),np.interp(t,T,E),rho=2.))
    base = 500*np.log(2)
    expected = [500*np.log(.5),0.,base,base+600*np.log(3),
                base+600*np.log(3)+700*np.log(4/3),base+600*np.log(3)+700*np.log(5/3)]
    np.testing.assert_allclose(r["entropy_relative_eos"].values,np.array(expected)-R*np.log(2))


def test_reject_out_of_range_no_clipping_and_preserve_signed_energy():
    s = snapshot(case(),[E[0]-1,E[0],E[-1],E[-1]+1,np.nan],weights=[1.,2.,3.,4.,5.])
    r = reconstruct_thermodynamics(s)
    np.testing.assert_allclose(r["specific_thermal_energy"].values,[-1.,0.,310000.,310001.,np.nan],equal_nan=True)
    np.testing.assert_allclose(r["temperature_eos"].values,[np.nan,0.,500.,np.nan,np.nan],equal_nan=True)
    assert np.isnan(r["sound_speed_eos"].values[[0,1,3,4]]).all()
    report = thermodynamic_report(s)
    assert not report["thermodynamic_admissible"]
    assert report["fractions"]["outside_table_energy_range"]["count"] == 2
    assert report["fractions"]["outside_table_energy_range"]["weighted_fraction"] == pytest.approx(5/15)
    assert report["fractions"]["thermodynamic_state_invalid"]["count"] == 4
    json.dumps(report,allow_nan=False)


def test_reference_datum_and_galilean_invariance():
    cfg = configuration()
    cfg["table"]["specific_internal_energy_J_kg"] = (E-1e6).tolist()
    shifted = configure_case_thermodynamics(Case("test"),cfg)
    a = reconstruct_thermodynamics(snapshot(case(),[24000.,109000.]))
    b = reconstruct_thermodynamics(snapshot(shifted,[24000.-1e6,109000.-1e6],velocity=(3.,4.,0.)))
    for key in a.keys()-{"specific_internal_energy","mach_local_eos"}:
        np.testing.assert_allclose(a[key].values,b[key].values,atol=1e-10)
    assert thermodynamic_report(snapshot(shifted,[24000.-1e6]))["thermodynamic_admissible"]


@pytest.mark.parametrize("table", [
    {"temperature_K":[1.,100.],"specific_internal_energy_J_kg":[0.,1.]},
    {"temperature_K":[0.,100.,100.],"specific_internal_energy_J_kg":[0.,1.,2.]},
    {"temperature_K":[0.,100.],"specific_internal_energy_J_kg":[0.,0.]},
    {"temperature_K":[0.,100.],"specific_internal_energy_J_kg":[0.,np.inf]},
    {"temperature_K":[0.,100.],"specific_internal_energy_J_kg":[0.]},
    {"temperature_K":["0","100"],"specific_internal_energy_J_kg":[0.,1.]},
])
def test_invalid_table_rejected(table):
    with pytest.raises(ValueError,match="caloric table"):
        configure_case_thermodynamics(Case("test"),{**configuration(),"table":table})


def test_entropy_reference_outside_table_and_conflicting_table():
    cfg = configuration()
    cfg["parameters"]["entropy_reference_temperature_K"] = 501.
    with pytest.raises(ValueError,match="entropy reference temperature"):
        configure_case_thermodynamics(Case("test"),cfg)
    cfg = configuration()
    cfg["table"]["specific_internal_energy_J_kg"][1] += 1.
    with pytest.raises(ValueError,match="conflicts"):
        configure_case_thermodynamics(case(),cfg)


def avbp_fixture(tmp_path):
    # Manufactured R=200 J/(kg K), W=0.04 kg/mol, Ru=8 J/(mol K).
    # First interval cp=700, subsequent intervals cp=800 J/(kg K).
    t = np.arange(51)*100.
    h = .04*(700*np.minimum(t,100)+800*np.maximum(t-100,0))
    table = " ".join(f"{v:.12E}".replace("E","D") for v in h)
    data = ("$SPECIES\n! ignored\nspecies_name = AIR\nspecies_type = gaseous\n"
            "species_molecular_weight = 4D-2\nspecies_formation_enthalpy = 0.d0\n"
            f"species_enthalpy_table = {table}\n$end_SPECIES\n")
    path = tmp_path/"species.dat"
    path.write_text(data)
    return path, dict(case_id="test", model=TABULATED_EOS_MODEL, parameters={}, provenance="manufactured",
        avbp_species_database=dict(path=path.name,sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                                   species="AIR",universal_gas_constant_J_mol_K=8.))


def test_database_read_hash_and_units(tmp_path):
    path,cfg = avbp_fixture(tmp_path)
    c = configure_eos(Case("test"),cfg,base_dir=tmp_path)
    assert c.eos_parameters == {"gas_constant_J_kg_K":200.}
    assert c.metadata["eos_source"]["sha256"] == cfg["avbp_species_database"]["sha256"]
    assert c.metadata["eos_source"]["molar_mass_kg_mol"] == .04
    assert c.metadata["eos_table"]["specific_internal_energy_J_kg"][2] == pytest.approx(110000.)
    assert "entropy_relative_eos" not in reconstruct_thermodynamics(snapshot(c,[25000.]))
    assert augment_snapshot_thermodynamics(snapshot(c,[25000.])).provenance["thermodynamic_reconstruction"]["eos_source"] == c.metadata["eos_source"]
    path.write_text(path.read_text()+"! changed\n")
    with pytest.raises(ValueError,match="SHA256 mismatch"):
        configure_eos(Case("test"),cfg,base_dir=tmp_path)


@pytest.mark.parametrize("replacement", [
    ("species_type = gaseous","species_type = liquid"),
    ("species_formation_enthalpy = 0.d0","species_formation_enthalpy = 1.d0"),
    ("species_molecular_weight = 4D-2","species_molecular_weight = 0.d0"),
    ("species_name = AIR","species_name = OTHER"),
    ("species_enthalpy_table = ","species_enthalpy_table = 1. "),
])
def test_reject_unsupported_or_malformed_species(tmp_path,replacement):
    path,cfg = avbp_fixture(tmp_path)
    path.write_text(path.read_text().replace(*replacement))
    cfg["avbp_species_database"]["sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    with pytest.raises(ValueError):
        configure_eos(Case("test"),cfg,base_dir=tmp_path)


def test_native_tabulated_alignment_and_composition_cli(tmp_path):
    import os
    from pathlib import Path
    import subprocess
    import sys

    h5py = pytest.importorskip("h5py")
    yaml = pytest.importorskip("yaml")
    _,cfg = avbp_fixture(tmp_path)
    c = configure_eos(Case("test"),cfg,base_dir=tmp_path)
    t = np.linspace(80.,160.,8)
    rho = np.linspace(1.,2.,8)
    # Independent analytical forward model for the manufactured molar table.
    e = 500*np.minimum(t,100)+600*np.maximum(t-100,0)
    s = snapshot(c,e,rho=rho,velocity=(3.,4.,0.))
    mesh_path,ref_path = tmp_path/"mesh.h5",tmp_path/"ref.h5"
    with h5py.File(mesh_path,"w") as f:
        for i,k in enumerate("xyz"):
            f[f"Coordinates/{k}"] = np.indices((2,2,2)).reshape(3,-1)[i].astype(float)
        f["Connectivity/hex->node"] = np.arange(1,9)[None,:]
    with h5py.File(ref_path,"w") as f:
        for name in CONSERVATIVE_UNITS:
            f[f"GaseousPhase/{name}"] = s.fields[name].values
        f["Additionals/pressure"] = rho*R*t
        f["Additionals/temperature"] = t
        f["RhoSpecies/AIR"] = rho
    def record(value,unit):
        return dict(value=value,units=unit,definition="manufactured",provenance="test",inference_available=True)
    case_path,eos_path = tmp_path/"case.yaml",tmp_path/"eos.json"
    case_path.write_text(yaml.safe_dump(dict(case_id="test",reference_scheme="fixture",
        references=dict(rho_ref=record(1.,"kg/m^3"),U_ref=record(5.,"m/s")))))
    eos_path.write_text(json.dumps(cfg))
    root = Path(__file__).resolve().parents[1]
    args = [sys.executable,str(root/"examples"/"verify_thermodynamics.py"),"--case-file",str(case_path),
            "--eos-file",str(eos_path),"--mesh-file",str(mesh_path),"--reference-file",str(ref_path),
            "--reference-id","test","--mesh-order-provenance","manufactured","--rtol","1e-10",
            "--pressure-atol-pa","1e-8","--temperature-atol-k","1e-9"]
    env = dict(os.environ,PYTHONPATH=str(root/"src"))
    result = subprocess.run(args,capture_output=True,text=True,env=env,check=True)
    report = json.loads(result.stdout)
    assert report["pass"] and report["alignment"]["pass"] and report["composition"]["pass"]
    assert report["alignment"]["eos_source"]["sha256"] == cfg["avbp_species_database"]["sha256"]
    with h5py.File(ref_path,"r+") as f:
        f["RhoSpecies/AIR"][0] *= .99
    result = subprocess.run(args,capture_output=True,text=True,env=env)
    assert result.returncode == 1
    report = json.loads(result.stdout)
    assert report["alignment"]["pass"] and not report["composition"]["pass"] and not report["pass"]
