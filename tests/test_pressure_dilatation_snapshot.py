"""B3.2 snapshot regression on qualified grids and declared EOS."""

import json
from dataclasses import replace

import numpy as np
import pytest

from cfdbenchmark.contracts import Case, Field
from cfdbenchmark.metrics import configure_case_thermodynamics, snapshot_pressure_dilatation
from test_multiscale import snapshot_fixture


def physical_snapshot(policy="periodic_quotient", *, model="calorically_perfect_gas", seed=42):
    s, grid = snapshot_fixture(policy, seed=seed)
    x = s.mesh.coordinates[:, 0]
    ix = np.rint((x-grid.native_mesh.coordinates[:, 0].min())/.2).astype(int)%4
    p = 120000.+2000.*np.cos(ix*np.pi/2)
    rho = s.fields["rho"].values
    u = np.column_stack([s.fields[name].values/rho for name in ("rhou", "rhov", "rhow")])
    cfg = dict(case_id=s.case.case_id, model=model, provenance="manufactured",
               parameters=dict(gamma=1.4, gas_constant_J_kg_K=200., internal_energy_offset_J_kg=0.))
    if model == "tabulated_ideal_gas":
        cfg["parameters"] = dict(gas_constant_J_kg_K=200.)
        cfg["table"] = dict(temperature_K=[0.,200.,400.,600.],
                            specific_internal_energy_J_kg=[0.,1e5,2e5,3e5])
    case = configure_case_thermodynamics(s.case, cfg)
    # e=cv*T, p=rho*R*T, cv=500 J/(kg K) in both manufactured EOS models.
    energy = p/.4+.5*rho*np.sum(u*u, axis=1)
    return replace(s, case=case, fields={**s.fields,"rhoE":Field(energy,"J/m^3","node")}), grid


@pytest.mark.parametrize("model", ["calorically_perfect_gas","tabulated_ideal_gas"])
@pytest.mark.parametrize("policy", ["keep","drop_max","periodic_quotient"])
def test_snapshot_eos_and_storage_permutation(model, policy):
    s,grid = physical_snapshot(policy,model=model)
    other,other_grid = physical_snapshot(policy,model=model,seed=23)
    # Deliberately incompatible auxiliary fields: the diagnostic must use the EOS
    # and conservative momentum, never independently supplied p or u.
    s = replace(s,fields={**s.fields,"pressure":Field(np.ones(len(s.mesh.coordinates)),"Pa","node"),
                          "pressure_eos":Field(np.ones(len(s.mesh.coordinates)),"Pa","node"),
                          "u":Field(np.zeros(len(s.mesh.coordinates)),"m/s","node")})
    r = snapshot_pressure_dilatation(s,grid,policy=policy)
    b = snapshot_pressure_dilatation(other,other_grid,policy=policy)
    assert r["status"] == b["status"] == "ok"
    assert r["eos"] == model
    assert r["pressure_source"] == "reconstructed_eos"
    assert r["point_count"] == 64
    assert r["physical_volume_m3"] == pytest.approx(.8**3)
    assert r["mean_pressure_Pa"] == pytest.approx(120000.)
    # D_x sin(kx)=cos(kx)/h on this four-node unique grid.
    assert r["mean_conversion_W_m3"]["net"] == pytest.approx(5000.)
    assert r["pressure_divergence_covariance_W_m3"] == pytest.approx(5000.)
    assert r["integrated_conversion_W"]["net"] == pytest.approx(5000.*.8**3)
    assert r["mean_conversion_W_m3"] == pytest.approx(b["mean_conversion_W_m3"],abs=1e-8)
    if policy == "keep":
        assert set(r["endpoint_audit"]) == {"rho","rhou","rhov","rhow","rhoE"}
        assert all(v["mismatched_finite_pairs"]==0 and v["nonfinite_pairs"]==0
                   for v in r["endpoint_audit"].values())
    else:
        assert r["endpoint_audit"] is None
    json.dumps(r,allow_nan=False)


def test_native_duplicate_defect_not_repaired_or_used_in_unique_conversion():
    s,grid = physical_snapshot("keep")
    baseline = snapshot_pressure_dilatation(s,grid,policy="keep")
    i = np.setdiff1d(np.arange(len(s.mesh.coordinates)),grid.retained)[0]
    energy = s.fields["rhoE"].values.copy()
    energy[i] = np.nan
    s = replace(s,fields={**s.fields,"rhoE":Field(energy,"J/m^3","node")})
    r = snapshot_pressure_dilatation(s,grid,policy="keep")
    assert r["status"] == "ok"
    assert r["endpoint_audit"]["rhoE"]["nonfinite_pairs"] == 1
    assert r["mean_conversion_W_m3"] == baseline["mean_conversion_W_m3"]
    assert np.isnan(s.fields["rhoE"].values[i])


@pytest.mark.parametrize("kind", ["missing_eos","missing_energy","negative_pressure","negative_density","mixed_support"])
def test_invalid_snapshot_is_unavailable_without_dropping_points(kind):
    s,grid = physical_snapshot("keep")
    if kind == "missing_eos":
        s = replace(s,case=Case(s.case.case_id))
    elif kind == "missing_energy":
        s = replace(s,fields={k:v for k,v in s.fields.items() if k != "rhoE"})
    elif kind == "mixed_support":
        s = replace(s,fields={**s.fields,"rhoE":Field(np.ones(len(s.mesh.cells)),"J/m^3","cell")})
    else:
        name = "rhoE" if kind == "negative_pressure" else "rho"
        field = s.fields[name]
        values = field.values.copy()
        values[grid.retained[0]] = -1.
        s = replace(s,fields={**s.fields,name:Field(values,field.unit,"node")})
    r = snapshot_pressure_dilatation(s,grid,policy="keep")
    assert r["status"] == "unavailable"
    assert r["reason"]
    assert "mean_conversion_W_m3" not in r
    assert "rho" in r["endpoint_audit"]
    json.dumps(r,allow_nan=False)


def test_out_of_table_pressure_not_replaced():
    s,grid = physical_snapshot(model="tabulated_ideal_gas")
    energy = s.fields["rhoE"].values.copy()
    energy[0] = 1e9
    s = replace(s,fields={**s.fields,"rhoE":Field(energy,"J/m^3","node")})
    r = snapshot_pressure_dilatation(s,grid,policy="periodic_quotient")
    assert r["status"] == "unavailable"
    assert "positive pressure" in r["reason"]


def test_wrong_policy_or_mesh_order_rejected():
    s,grid = physical_snapshot()
    with pytest.raises(ValueError,match="endpoint policy"):
        snapshot_pressure_dilatation(s,grid,policy="bad")
    s = replace(s,mesh=replace(s.mesh,coordinates=s.mesh.coordinates[::-1]))
    with pytest.raises(ValueError,match="qualified periodic mesh order"):
        snapshot_pressure_dilatation(s,grid,policy="periodic_quotient")
