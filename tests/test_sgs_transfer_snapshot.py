"""B4.3 snapshot regression for EOS pressure, support and partial availability."""

import json
from dataclasses import replace

import numpy as np
import pytest

from cfdbenchmark.contracts import Case, Field
from cfdbenchmark.metrics import snapshot_filtered_favre_moments, snapshot_sgs_transfers
from cfdbenchmark.metrics.sgs_transfer import FAMILIES, TRANSFER_UNITS
from test_filtered_favre_snapshot import physical_snapshot


def wave_snapshot(policy="periodic_quotient", *, model="calorically_perfect_gas", seed=42):
    s, grid = physical_snapshot(policy, model=model, seed=seed)
    x = s.mesh.coordinates
    origin = grid.native_mesh.coordinates.min(axis=0)
    i = np.rint((x-origin)/grid.spacing).astype(int)%4
    phase = np.pi/2*i
    rho = 2.+.25*np.sin(phase[:,0])
    u = np.column_stack((1.+np.sin(phase[:,0]), .5*np.cos(phase[:,1]), np.sin(phase[:,2])))
    t = 250.+20.*np.sin(phase[:,0])+10.*np.cos(phase[:,1])
    if model == "tabulated_ideal_gas":
        table = s.case.metadata["eos_table"]
        e = np.interp(t,table["temperature_K"],table["specific_internal_energy_J_kg"])
    else:
        params = s.case.eos_parameters
        e = params["internal_energy_offset_J_kg"]+params["gas_constant_J_kg_K"]/(params["gamma"]-1.)*t
    q = np.column_stack((rho,rho[:,None]*u,rho*(e+.5*np.sum(u*u,axis=1))))
    return replace(s,fields={name:Field(q[:,j],f.unit,"node") for j,(name,f) in enumerate(s.fields.items())}),grid


def evaluate(s,grid,policy="periodic_quotient",*,width=None,kind="top_hat"):
    return snapshot_sgs_transfers(s,grid,policy=policy,width_m=2*grid.spacing[0] if width is None else width,kind=kind)


def derivative(q,j,grid):
    i = np.arange(grid.shape[j])
    return (np.take(q,(i+1)%len(i),axis=j)-np.take(q,(i-1)%len(i),axis=j))/(2*grid.spacing[j])


@pytest.mark.parametrize("model", ["calorically_perfect_gas","tabulated_ideal_gas"])
@pytest.mark.parametrize("policy", ["keep","drop_max","periodic_quotient"])
def test_snapshot_matches_filtered_fields_and_independent_transfer(model,policy):
    s,grid = wave_snapshot(policy,model=model)
    other,other_grid = wave_snapshot(policy,model=model,seed=23)
    n = len(s.mesh.coordinates)
    s = replace(s,fields={**s.fields,"pressure_eos":Field(np.full(n,1e9),"Pa","node"),
                          "u":Field(np.zeros(n),"m/s","node")})
    r = evaluate(s,grid,policy)
    q,f = r["report"],r["fields"]
    original = snapshot_filtered_favre_moments(s,grid,policy=policy,width_m=2*grid.spacing[0])
    assert q["filtered_favre"] == original["report"]
    for key,value in original["fields"].items():
        np.testing.assert_array_equal(f[key],value)
    for value in q["availability"].values():
        assert value["status"] == "ok"
    pi = -sum(f["tau"][...,i,j]*derivative(f["velocity_favre"][...,i],j,grid) for i in range(3) for j in range(3))
    lam = sum(derivative(f["pressure_bar"],j,grid)*f["density_velocity_covariance"][...,j]/f["rho_bar"] for j in range(3))
    pressure = f["pressure_bar"]*sum(derivative(f["velocity_bar"][...,j],j,grid) for j in range(3))
    np.testing.assert_allclose(f["pi"],pi,atol=1e-12)
    np.testing.assert_allclose(f["lambda"],lam,atol=1e-10)
    np.testing.assert_allclose(f["pressure_dilatation_resolved"],pressure,atol=1e-9)
    assert np.max(np.abs(f["lambda"]))>0.
    assert np.max(np.abs(f["pi"]))>0.
    assert abs(q["periodic_pressure_work_mean_closure_error_W_m3"])<1e-8
    other_fields = evaluate(other,other_grid,policy)["fields"]
    for name in TRANSFER_UNITS:
        stat = q["statistics"][name]
        assert stat["status"] == "ok"
        assert stat["point_count"] == 64
        assert stat["physical_volume_m3"] == pytest.approx(.8**3)
        assert stat["mean_rate_W_m3"]["net"] == pytest.approx(np.mean(f[name]),abs=1e-8)
        assert stat["integrated_rate_W"]["net"] == pytest.approx(np.mean(f[name])*.8**3,abs=1e-8)
        np.testing.assert_array_equal(f[name],other_fields[name])
    json.dumps(q,allow_nan=False)


@pytest.mark.parametrize("kind", ["missing_eos","missing_energy","invalid_fine_pressure"])
def test_deformation_remains_available_without_pressure(kind):
    s,grid = wave_snapshot()
    if kind == "missing_eos":
        s = replace(s,case=Case(s.case.case_id))
    elif kind == "missing_energy":
        s = replace(s,fields={k:v for k,v in s.fields.items() if k!="rhoE"})
    else:
        e = s.fields["rhoE"].values.copy(); e[0] = 0.
        s = replace(s,fields={**s.fields,"rhoE":Field(e,"J/m^3","node")})
    r = evaluate(s,grid); q = r["report"]
    assert q["availability"]["deformation"]["status"] == "ok"
    for family,names in FAMILIES.items():
        if family != "deformation":
            assert q["availability"][family]["status"] == "unavailable"
            assert all(q["statistics"][name]["status"]=="unavailable" and name not in r["fields"] for name in names)
    assert q["periodic_pressure_work_mean_closure_error_W_m3"] is None
    json.dumps(q,allow_nan=False)


def test_fine_pressure_available_when_filtered_eos_outside_table():
    s,grid = physical_snapshot(model="tabulated_ideal_gas",hot=True)
    r = evaluate(s,grid,width=.8)
    q = r["report"]
    assert not q["filtered_favre"]["filtered_thermodynamics"]["thermodynamic_admissible"]
    assert np.isnan(r["fields"]["pressure_resolved"]).all()
    assert all(v["status"]=="ok" for v in q["availability"].values())
    assert all(np.isfinite(r["fields"][name]).all() for name in TRANSFER_UNITS)
    json.dumps(q,allow_nan=False)


def test_keep_endpoint_defect_is_audited_not_used_for_transfer():
    s,grid = wave_snapshot("keep")
    expected = evaluate(s,grid,"keep")
    e = s.fields["rhoE"].values.copy()
    i = np.setdiff1d(np.arange(len(e)),grid.retained)[0]; e[i] = np.nan
    s = replace(s,fields={**s.fields,"rhoE":Field(e,"J/m^3","node")})
    r = evaluate(s,grid,"keep")
    assert r["report"]["filtered_favre"]["endpoint_audit"]["rhoE"]["nonfinite_pairs"] == 1
    for key in TRANSFER_UNITS:
        np.testing.assert_array_equal(r["fields"][key],expected["fields"][key])
    assert np.isnan(s.fields["rhoE"].values[i])


def test_invalid_unique_kinematics_and_structural_policy():
    s,grid = wave_snapshot()
    with pytest.raises(ValueError,match="endpoint policy"):
        evaluate(s,grid,"bad")
    rho = s.fields["rho"].values.copy(); rho[0] = -1.
    s = replace(s,fields={**s.fields,"rho":Field(rho,"kg/m^3","node")})
    r = evaluate(s,grid)
    assert all(v["status"]=="unavailable" for v in r["report"]["availability"].values())
    assert r["fields"] == {}
    json.dumps(r["report"],allow_nan=False)
