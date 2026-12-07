"""B4.2 qualified snapshot, pressure commutator and EOS availability tests."""

import json
from dataclasses import replace

import numpy as np
import pytest

from cfdbenchmark.contracts import Case, Field
from cfdbenchmark.metrics import configure_case_thermodynamics, snapshot_filtered_favre_moments
from test_multiscale import snapshot_fixture


def physical_snapshot(policy="periodic_quotient", *, model="calorically_perfect_gas", seed=42, hot=False):
    s, grid = snapshot_fixture(policy, seed=seed)
    x = s.mesh.coordinates[:, 0]
    parity = np.rint((x-grid.native_mesh.coordinates[:, 0].min())/grid.spacing[0]).astype(int)%2
    rho = 1.+2.*parity
    velocity = np.zeros((len(x),3)); velocity[:,0] = rho
    t = 100.+200.*parity
    offset = 5000.
    cfg = dict(case_id=s.case.case_id, model=model, provenance="manufactured",
               parameters=dict(gamma=1.4,gas_constant_J_kg_K=200.,internal_energy_offset_J_kg=offset))
    if model == "tabulated_ideal_gas":
        cfg["parameters"] = dict(gas_constant_J_kg_K=200.)
        cfg["table"] = dict(temperature_K=[0.,100.,200.,400.,600.],
                            specific_internal_energy_J_kg=[5000.,55000.,125000.,285000.,485000.])
        if hot:
            t = np.full(len(x),590.)
            velocity[:,0] = 500.*(1.-2.*parity)
        energy = np.interp(t,cfg["table"]["temperature_K"],cfg["table"]["specific_internal_energy_J_kg"])
    else:
        energy = offset+500.*t
    q = np.column_stack((rho, rho[:,None]*velocity, rho*(energy+.5*np.sum(velocity**2,axis=1))))
    case = configure_case_thermodynamics(s.case,cfg)
    fields = {name:Field(q[:,i],f.unit,"node") for i,(name,f) in enumerate(s.fields.items())}
    return replace(s,case=case,fields=fields),grid


def evaluate(s, grid, policy="periodic_quotient", **kwargs):
    width = min(n*h for n,h in zip(grid.shape,grid.spacing))
    return snapshot_filtered_favre_moments(s,grid,policy=policy,width_m=width,**kwargs)


@pytest.mark.parametrize("model", ["calorically_perfect_gas","tabulated_ideal_gas"])
@pytest.mark.parametrize("policy", ["keep","drop_max","periodic_quotient"])
def test_manufactured_pressure_commutator_and_permutation(model,policy):
    s,grid = physical_snapshot(policy,model=model)
    other,other_grid = physical_snapshot(policy,model=model,seed=23)
    # Auxiliary p/T/u cannot override conservative EOS or momentum.
    n = len(s.mesh.coordinates)
    s = replace(s,fields={**s.fields,"pressure_eos":Field(np.ones(n),"Pa","node"),
                          "temperature_eos":Field(np.ones(n),"K","node"),"u":Field(np.zeros(n),"m/s","node")})
    r = evaluate(s,grid,policy); other_result = evaluate(other,other_grid,policy)
    q, f = r["report"], r["fields"]
    assert q["kinematics"]["status"] == "ok"
    assert q["filtered_energy"]["status"] == "ok"
    assert q["fine_thermodynamics"]["thermodynamic_admissible"]
    assert q["filtered_thermodynamics"]["thermodynamic_admissible"]
    assert q["filtered_pressure"]["status"] == q["pressure_commutator"]["status"] == "ok"
    np.testing.assert_allclose(f["rho_bar"],2.,atol=1e-14)
    np.testing.assert_allclose(f["momentum_bar"][...,0],5.,atol=1e-14)
    np.testing.assert_allclose(f["kinetic_sgs"],.75,atol=1e-14)
    np.testing.assert_allclose(f["pressure_bar"],100000.,atol=1e-8)
    if model == "calorically_perfect_gas":
        np.testing.assert_allclose(f["rhoE_bar"],260007.,rtol=0,atol=1e-8)
        np.testing.assert_allclose(f["pressure_resolved"],100000.3,rtol=0,atol=1e-8)
        np.testing.assert_allclose(f["pressure_commutator"],-.3,rtol=0,atol=1e-8)
        assert q["pressure_commutator"]["constant_gamma_identity_max_abs_Pa"] < 1e-8
    else:
        # Mixed caloric intervals: mass-mean internal energy + K_sgs/rho_bar.
        expected_temperature = 200.+(167500.375-125000.)/800.
        np.testing.assert_allclose(f["rhoE_bar"],335007.,rtol=0,atol=1e-8)
        np.testing.assert_allclose(f["temperature_resolved"],expected_temperature,rtol=0,atol=1e-10)
        np.testing.assert_allclose(f["pressure_commutator"],100000.-400.*expected_temperature,rtol=0,atol=1e-8)
        assert q["pressure_commutator"]["constant_gamma_identity_max_abs_Pa"] is None
    for name,value in f.items():
        np.testing.assert_array_equal(value,other_result["fields"][name])
        assert name in q["field_units"]
    if policy == "keep":
        assert len(q["endpoint_audit"]) == 5
        assert all(v["mismatched_finite_pairs"] == 0 and v["nonfinite_pairs"] == 0 for v in q["endpoint_audit"].values())
    else:
        assert q["endpoint_audit"] is None
    json.dumps(q,allow_nan=False)


def test_filtered_pressure_available_even_when_filtered_eos_outside_table():
    s,grid = physical_snapshot(model="tabulated_ideal_gas",hot=True)
    r = evaluate(s,grid); q,f = r["report"],r["fields"]
    assert q["fine_thermodynamics"]["thermodynamic_admissible"]
    assert not q["filtered_thermodynamics"]["thermodynamic_admissible"]
    assert q["filtered_thermodynamics"]["fractions"]["outside_table_energy_range"]["count"] == 64
    assert q["kinematics"]["status"] == q["filtered_pressure"]["status"] == "ok"
    np.testing.assert_allclose(f["pressure_bar"],236000.,rtol=0,atol=1e-7)
    assert np.isnan(f["pressure_resolved"]).all()
    assert q["pressure_commutator"]["status"] == "unavailable"
    assert "pressure_commutator" not in f
    json.dumps(q,allow_nan=False)


def test_invalid_fine_pressure_not_hidden_by_admissible_filtered_state():
    s,grid = physical_snapshot()
    energy = s.fields["rhoE"].values.copy(); energy[0] = 0.
    s = replace(s,fields={**s.fields,"rhoE":Field(energy,"J/m^3","node")})
    r = evaluate(s,grid); q,f = r["report"],r["fields"]
    assert not q["fine_thermodynamics"]["thermodynamic_admissible"]
    assert q["filtered_thermodynamics"]["thermodynamic_admissible"]
    assert q["kinematics"]["status"] == "ok"
    assert q["filtered_pressure"]["status"] == q["pressure_commutator"]["status"] == "unavailable"
    assert "pressure_bar" not in f
    assert np.any(f["pressure_fine"] < 0.)
    assert np.all(f["pressure_resolved"] > 0.)
    json.dumps(q,allow_nan=False)


@pytest.mark.parametrize("kind", ["missing_eos","missing_energy","nonfinite_energy","mixed_support"])
def test_kinematics_remains_available_without_eos_prerequisites(kind):
    s,grid = physical_snapshot()
    if kind == "missing_eos":
        s = replace(s,case=Case(s.case.case_id))
    elif kind == "missing_energy":
        s = replace(s,fields={k:v for k,v in s.fields.items() if k != "rhoE"})
    elif kind == "nonfinite_energy":
        energy = s.fields["rhoE"].values.copy(); energy[0] = np.nan
        s = replace(s,fields={**s.fields,"rhoE":Field(energy,"J/m^3","node")})
    else:
        s = replace(s,fields={**s.fields,"rhoE":Field(np.ones(len(s.mesh.cells)),"J/m^3","cell")})
    r = evaluate(s,grid); q,f = r["report"],r["fields"]
    assert q["kinematics"]["status"] == "ok"
    assert q["filtered_pressure"]["status"] == q["pressure_commutator"]["status"] == "unavailable"
    assert "tau" in f and "pressure_bar" not in f
    assert ("rhoE_bar" in f) == (kind == "missing_eos")
    json.dumps(q,allow_nan=False)


def test_native_defect_audited_not_used_to_repair_source():
    s,grid = physical_snapshot("keep")
    expected = evaluate(s,grid,"keep")
    index = np.setdiff1d(np.arange(len(s.mesh.coordinates)),grid.retained)[0]
    energy = s.fields["rhoE"].values.copy(); energy[index] = np.nan
    s = replace(s,fields={**s.fields,"rhoE":Field(energy,"J/m^3","node")})
    r = evaluate(s,grid,"keep")
    assert r["report"]["endpoint_audit"]["rhoE"]["nonfinite_pairs"] == 1
    assert r["report"]["filtered_pressure"]["status"] == "ok"
    for key,value in r["fields"].items():
        np.testing.assert_array_equal(value,expected["fields"][key])
    assert np.isnan(s.fields["rhoE"].values[index])


@pytest.mark.parametrize("name", ["rho","rhou"])
def test_invalid_unique_kinematic_state_is_unavailable(name):
    s,grid = physical_snapshot("keep")
    f = s.fields[name]; values = f.values.copy()
    values[grid.retained[0]] = -1. if name == "rho" else np.nan
    s = replace(s,fields={**s.fields,name:Field(values,f.unit,"node")})
    r = evaluate(s,grid,"keep")
    assert r["report"]["kinematics"]["status"] == "unavailable"
    assert r["fields"] == {}
    json.dumps(r["report"],allow_nan=False)


def test_wrong_geometry_policy_or_width_is_structural():
    s,grid = physical_snapshot()
    with pytest.raises(ValueError,match="endpoint policy"):
        evaluate(s,grid,"wrong")
    with pytest.raises(ValueError,match="filter width"):
        snapshot_filtered_favre_moments(s,grid,policy="periodic_quotient",width_m=10.)
    s = replace(s,mesh=replace(s.mesh,coordinates=s.mesh.coordinates[::-1]))
    with pytest.raises(ValueError,match="qualified periodic mesh order"):
        evaluate(s,grid)
