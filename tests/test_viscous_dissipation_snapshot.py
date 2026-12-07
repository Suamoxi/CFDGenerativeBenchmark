"""B3.3 snapshot transport, EOS and endpoint regression cases."""

import json
from dataclasses import replace

import numpy as np
import pytest

from cfdbenchmark.contracts import Field
from cfdbenchmark.metrics import configure_case_transport, snapshot_viscous_dissipation
from test_pressure_dilatation_snapshot import physical_snapshot
from test_viscous_dissipation import configuration


def configured_snapshot(policy="periodic_quotient", *, model="sutherland_dynamic_viscosity",
                        eos="calorically_perfect_gas", seed=42):
    s, grid = physical_snapshot(policy, model=eos, seed=seed)
    cfg = configuration(model, bulk=2e-6)
    cfg["case_id"] = s.case.case_id
    return replace(s,case=configure_case_transport(s.case,cfg)), grid


@pytest.mark.parametrize("model,eos", [
    ("constant_dynamic_viscosity","calorically_perfect_gas"),
    ("sutherland_dynamic_viscosity","calorically_perfect_gas"),
    ("sutherland_dynamic_viscosity","tabulated_ideal_gas"),
])
@pytest.mark.parametrize("policy", ["keep","drop_max","periodic_quotient"])
def test_snapshot_physical_rates_and_storage_permutation(model,eos,policy):
    s,grid = configured_snapshot(policy,model=model,eos=eos)
    other,other_grid = configured_snapshot(policy,model=model,eos=eos,seed=23)
    n = len(s.mesh.coordinates)
    s = replace(s,fields={**s.fields,"temperature_eos":Field(np.zeros(n),"K","node"),
                          "u":Field(np.zeros(n),"m/s","node"),
                          "dynamic_viscosity":Field(np.ones(n),"Pa*s","node")})
    r = snapshot_viscous_dissipation(s,grid,policy=policy)
    b = snapshot_viscous_dissipation(other,other_grid,policy=policy)
    assert r["status"] == b["status"] == "ok"
    # Independent analytic derivatives of u_i=sin(2*pi*x_i/L_i).
    # All three off-diagonal derivatives vanish. h=.2 m and n=4.
    diagonal = 5.*np.moveaxis(np.cos(np.pi*np.indices(grid.shape)/2),0,-1)
    theta = diagonal.sum(axis=-1)
    s2 = np.sum((diagonal-theta[...,None]/3)**2,axis=-1)
    if model == "constant_dynamic_viscosity":
        mu = 2.
        assert r["temperature_source"] is None
    else:
        t = 300.+5.*np.cos(np.pi*np.indices(grid.shape)[0]/2)
        mu = 1.716e-5*(t/273.15)**1.5*(273.15+110.6)/(t+110.6)
        assert r["temperature_source"] == "reconstructed_eos"
        assert r["eos"] == eos
    shear = np.mean(2*mu*s2)
    bulk = np.mean(2e-6*theta**2)
    rates = r["mean_dissipation_W_m3"]
    assert rates["shear"] == pytest.approx(shear,rel=1e-13)
    assert rates["bulk"] == pytest.approx(bulk,rel=1e-13)
    assert rates["total"] == pytest.approx(shear+bulk,rel=1e-13)
    assert r["integrated_dissipation_W"]["total"] == pytest.approx((shear+bulk)*.8**3)
    assert r["mass_specific_dissipation_m2_s3"]["total"] == pytest.approx((shear+bulk)/2)
    assert r["mean_density_kg_m3"] == pytest.approx(2.)
    assert r["viscosity"]["shear"]["mean"] == pytest.approx(np.mean(mu))
    assert r["point_count"] == 64
    assert r["mean_dissipation_W_m3"] == pytest.approx(b["mean_dissipation_W_m3"],abs=1e-12)
    if policy == "keep":
        names = {"rho","rhou","rhov","rhow"}
        if model == "sutherland_dynamic_viscosity":
            names.add("rhoE")
        assert set(r["endpoint_audit"]) == names
        assert all(v["nonfinite_pairs"]==0 and v["mismatched_finite_pairs"]==0
                   for v in r["endpoint_audit"].values())
    else:
        assert r["endpoint_audit"] is None
    json.dumps(r,allow_nan=False)


def test_native_energy_duplicate_defect_is_separate():
    s,grid = configured_snapshot("keep")
    baseline = snapshot_viscous_dissipation(s,grid,policy="keep")
    i = np.setdiff1d(np.arange(len(s.mesh.coordinates)),grid.retained)[0]
    energy = s.fields["rhoE"].values.copy()
    energy[i] = np.nan
    s = replace(s,fields={**s.fields,"rhoE":Field(energy,"J/m^3","node")})
    r = snapshot_viscous_dissipation(s,grid,policy="keep")
    assert r["status"] == "ok"
    assert r["endpoint_audit"]["rhoE"]["nonfinite_pairs"] == 1
    assert r["mean_dissipation_W_m3"] == baseline["mean_dissipation_W_m3"]
    assert np.isnan(s.fields["rhoE"].values[i])


@pytest.mark.parametrize("kind", ["missing_transport","missing_eos","missing_energy","out_of_table",
                                   "negative_density","missing_momentum","negative_temperature","mixed_support"])
def test_unavailable_prerequisites_without_point_deletion(kind):
    s,grid = configured_snapshot("keep",eos="tabulated_ideal_gas" if kind=="out_of_table" else "calorically_perfect_gas")
    if kind == "missing_transport":
        s = replace(s,case=replace(s.case,metadata={k:v for k,v in s.case.metadata.items() if k!="transport"}))
    elif kind == "missing_eos":
        s = replace(s,case=replace(s.case,eos=None,eos_parameters={}))
    elif kind in ("missing_energy","missing_momentum"):
        name = "rhoE" if kind=="missing_energy" else "rhow"
        s = replace(s,fields={k:v for k,v in s.fields.items() if k!=name})
    elif kind == "mixed_support":
        s = replace(s,fields={**s.fields,"rhoE":Field(np.ones(len(s.mesh.cells)),"J/m^3","cell")})
    else:
        name = "rho" if kind=="negative_density" else "rhoE"
        field = s.fields[name]
        values = field.values.copy()
        values[grid.retained[0]] = 1e9 if kind=="out_of_table" else -1.
        s = replace(s,fields={**s.fields,name:Field(values,field.unit,"node")})
    r = snapshot_viscous_dissipation(s,grid,policy="keep")
    assert r["status"] == "unavailable"
    assert r["reason"]
    assert "mean_dissipation_W_m3" not in r
    assert "rho" in r["endpoint_audit"]
    json.dumps(r,allow_nan=False)


def test_constant_transport_without_eos_or_energy():
    s,grid = configured_snapshot(model="constant_dynamic_viscosity")
    s = replace(s,case=replace(s.case,eos=None,eos_parameters={}),
                fields={k:v for k,v in s.fields.items() if k!="rhoE"})
    r = snapshot_viscous_dissipation(s,grid,policy="periodic_quotient")
    assert r["status"] == "ok"
    assert r["temperature_source"] is None
    assert r["mean_dissipation_W_m3"]["total"] > 0.


def test_wrong_geometry_and_policy_are_structural_errors():
    s,grid = configured_snapshot()
    with pytest.raises(ValueError,match="endpoint policy"):
        snapshot_viscous_dissipation(s,grid,policy="unknown")
    s = replace(s,mesh=replace(s.mesh,coordinates=s.mesh.coordinates[::-1]))
    with pytest.raises(ValueError,match="qualified periodic mesh order"):
        snapshot_viscous_dissipation(s,grid,policy="periodic_quotient")
