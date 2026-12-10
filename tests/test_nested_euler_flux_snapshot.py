"""Qualified nested restriction, both EOS backends and availability regression."""

import json
from dataclasses import replace

import numpy as np
import pytest

from cfdbenchmark.contracts import Case, Field
from cfdbenchmark.metrics import snapshot_restricted_euler_flux
from cfdbenchmark.operators import PeriodicBlockRestriction, qualify_periodic_cartesian
from test_cartesian import fixture
from test_filtered_favre_snapshot import physical_snapshot


def evaluate(s, grid, policy="periodic_quotient", **kwargs):
    return snapshot_restricted_euler_flux(s, grid, policy=policy, factors=(2,2,2), **kwargs)


@pytest.mark.parametrize("model", ["calorically_perfect_gas", "tabulated_ideal_gas"])
@pytest.mark.parametrize("policy", ["keep", "drop_max", "periodic_quotient"])
def test_snapshot_two_state_flux_and_eos(model, policy):
    s,grid = physical_snapshot(policy,model=model)
    other,other_grid = physical_snapshot(policy,model=model,seed=23)
    n = len(s.mesh.coordinates)
    s = replace(s,fields={**s.fields,"pressure_eos":Field(np.ones(n),"Pa","node"),
                          "u":Field(np.zeros(n),"m/s","node")})
    r = evaluate(s,grid,policy); q,f = r["report"],r["fields"]
    expected = evaluate(other,other_grid,policy)["fields"]
    assert q["protocol"] == "nested_euler_flux_si_v1"
    assert q["correction"]["status"] == "ok"
    assert q["fine_thermodynamics"]["thermodynamic_admissible"]
    assert q["coarse_thermodynamics"]["thermodynamic_admissible"]
    assert q["restriction"]["coarse_shape"] == [2,2,2]
    assert q["restriction"]["coarse_origin_m"] == pytest.approx(
        grid.native_mesh.coordinates.min(axis=0)+.5*np.asarray(grid.spacing))
    assert q["correction"]["coarse_point_count"] == 8
    assert q["correction"]["physical_volume_m3"] == pytest.approx(.8**3)
    coarse = r["coarse_snapshot"]
    assert coarse.mesh.coordinates.shape == (8,3)
    assert coarse.mesh.node_weights.sum() == pytest.approx(.8**3)
    for j,name in enumerate(("rho","rhou","rhov","rhow","rhoE")):
        np.testing.assert_array_equal(coarse.fields[name].values,f["coarse_state"][...,j].ravel())
        entry = q["conservative_integrals"][name]
        assert entry["coarse"] == pytest.approx(entry["fine"],abs=1e-9)
    np.testing.assert_allclose(f["rho_bar"],2.)
    np.testing.assert_allclose(f["momentum_bar"][...,0],5.)
    np.testing.assert_allclose(f["kinetic_sgs"],.75)
    np.testing.assert_allclose(f["pressure_bar"],100000.,atol=1e-8,rtol=0.)
    np.testing.assert_allclose(f["flux_correction"][...,0],0.,atol=1e-13)
    np.testing.assert_allclose(f["momentum_split_error"],0.,atol=1e-8)
    if model == "calorically_perfect_gas":
        np.testing.assert_allclose(f["pressure_resolved"],100000.3,atol=1e-8,rtol=0.)
        np.testing.assert_allclose(f["flux_correction"][...,0,1],1.2,atol=1e-8,rtol=0.)
        np.testing.assert_allclose(f["flux_correction"][...,1,2],-.3,atol=1e-8,rtol=0.)
        np.testing.assert_allclose(f["flux_correction"][...,0,4],105002.25,atol=1e-8,rtol=0.)
        assert q["pressure_commutator"]["constant_gamma_identity_max_abs_Pa"] < 1e-8
    else:
        t = 200.+(167500.375-125000.)/800.
        np.testing.assert_allclose(f["pressure_resolved"],400.*t,atol=1e-8,rtol=0.)
        assert q["pressure_commutator"]["constant_gamma_identity_max_abs_Pa"] is None
    for name in f:
        np.testing.assert_array_equal(f[name],expected[name])
        assert name in q["field_units"]
    if policy == "keep":
        assert len(q["endpoint_audit"]) == 5
    else:
        assert q["endpoint_audit"] is None
    json.dumps(q,allow_nan=False)


def test_target_lattice_is_qualified_and_order_is_explicit():
    s,grid = physical_snapshot()
    mesh,_ = fixture((3,)*3,(.4,)*3)
    target = qualify_periodic_cartesian(mesh,(3,)*3)
    with pytest.raises(ValueError,match="nested aggregate"):
        evaluate(s,grid,target_grid=target)
    shifted = replace(mesh,coordinates=mesh.coordinates+.1)
    target = qualify_periodic_cartesian(shifted,(3,)*3)
    q = evaluate(s,grid,target_grid=target)
    assert q["report"]["target_mesh_id"] == target.native_mesh.mesh_id
    assert q["report"]["output_order"] == "Cartesian_C"
    op = PeriodicBlockRestriction.from_grid(grid,factors=(2,)*3)
    np.testing.assert_allclose(q["coarse_snapshot"].mesh.coordinates,op.coordinates(coarse=True))


def test_hot_fine_state_outside_coarse_table():
    s,grid = physical_snapshot(model="tabulated_ideal_gas",hot=True)
    r = evaluate(s,grid); q,f = r["report"],r["fields"]
    assert q["fine_thermodynamics"]["thermodynamic_admissible"]
    assert not q["coarse_thermodynamics"]["thermodynamic_admissible"]
    assert q["coarse_thermodynamics"]["fractions"]["outside_table_energy_range"]["count"] == 8
    assert q["fine_flux"]["status"] == q["filtered_pressure"]["status"] == "ok"
    assert q["coarse_flux"]["status"] == q["correction"]["status"] == "unavailable"
    assert np.isnan(f["pressure_resolved"]).all()
    assert "coarse_state" in f and "flux_correction" not in f
    json.dumps(q,allow_nan=False)


@pytest.mark.parametrize("kind",["missing_eos","missing_energy","nonfinite_energy","negative_fine_pressure"])
def test_unavailable_flux_does_not_remove_conservative_kinematics(kind):
    s,grid = physical_snapshot()
    if kind == "missing_eos":
        s = replace(s,case=Case(s.case.case_id))
    elif kind == "missing_energy":
        s = replace(s,fields={k:v for k,v in s.fields.items() if k!="rhoE"})
    else:
        e = s.fields["rhoE"].values.copy()
        e[0] = np.nan if kind == "nonfinite_energy" else 0.
        s = replace(s,fields={**s.fields,"rhoE":Field(e,"J/m^3","node")})
    r = evaluate(s,grid); q,f = r["report"],r["fields"]
    assert q["kinematics"]["status"] == "ok"
    assert q["correction"]["status"] == q["fine_flux"]["status"] == "unavailable"
    assert "flux_correction" not in f
    assert r["coarse_snapshot"] is not None
    if kind in ("missing_energy","nonfinite_energy"):
        assert q["filtered_energy"]["status"] == "unavailable"
        assert "rhoE" not in r["coarse_snapshot"].fields
    else:
        assert "coarse_state" in f
    if kind == "nonfinite_energy":
        assert not q["fine_thermodynamics"]["thermodynamic_admissible"]
    if kind == "negative_fine_pressure":
        assert q["coarse_flux"]["status"] == "ok"
        assert not q["fine_thermodynamics"]["thermodynamic_admissible"]
    json.dumps(q,allow_nan=False)


def test_duplicate_energy_defect_retained_as_audit_only():
    s,grid = physical_snapshot("keep")
    baseline = evaluate(s,grid,"keep")
    e = s.fields["rhoE"].values.copy()
    i = np.setdiff1d(np.arange(len(e)),grid.retained)[0]; e[i] = np.nan
    s = replace(s,fields={**s.fields,"rhoE":Field(e,"J/m^3","node")})
    r = evaluate(s,grid,"keep")
    assert r["report"]["endpoint_audit"]["rhoE"]["nonfinite_pairs"] == 1
    assert r["report"]["correction"]["status"] == "ok"
    np.testing.assert_array_equal(r["fields"]["flux_correction"],baseline["fields"]["flux_correction"])


def test_invalid_unique_density_and_geometry():
    s,grid = physical_snapshot()
    with pytest.raises(ValueError,match="endpoint policy"):
        evaluate(s,grid,"bad")
    rho = s.fields["rho"].values.copy(); rho[0] = -1.
    s = replace(s,fields={**s.fields,"rho":Field(rho,"kg/m^3","node")})
    q = evaluate(s,grid)
    assert q["report"]["kinematics"]["status"] == "unavailable"
    assert q["fields"] == {} and q["coarse_snapshot"] is None
    json.dumps(q["report"],allow_nan=False)
