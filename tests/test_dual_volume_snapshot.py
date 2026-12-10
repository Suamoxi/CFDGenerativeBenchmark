"""Direct target-matched EOS/flux snapshot regression on qualified meshes."""

import json
from dataclasses import replace

import numpy as np
import pytest

from cfdbenchmark.contracts import Case, Field
from cfdbenchmark.metrics import snapshot_projected_euler_flux, snapshot_restricted_euler_flux
from cfdbenchmark.operators import PeriodicDualVolumeRestriction, qualify_periodic_cartesian
from test_cartesian import fixture
from test_dual_volume import dense_project
from test_filtered_favre_snapshot import physical_snapshot
from test_nested_euler_flux import direct_flux


def target_for(grid, shape=(3,2,3), *, shift=(.05,-.13,.07), seed=42):
    native_shape=tuple(n+1 for n in shape)
    mesh,_=fixture(native_shape,tuple(np.asarray(grid.native_mesh.periodic_lengths)/shape),seed=seed)
    return qualify_periodic_cartesian(replace(mesh,mesh_id="target",coordinates=mesh.coordinates+shift),native_shape)


def pressure(U,model):
    rho=U[...,0]; v=U[...,1:4]/rho[...,None]
    e=U[...,4]/rho-.5*np.sum(v*v,axis=-1)
    if model=="tabulated_ideal_gas":
        t=np.interp(e,[5000.,55000.,125000.,285000.,485000.],[0.,100.,200.,400.,600.])
    else:
        t=(e-5000.)/500.
    return 200.*rho*t


@pytest.mark.parametrize("model",["calorically_perfect_gas","tabulated_ideal_gas"])
@pytest.mark.parametrize("policy",["keep","drop_max","periodic_quotient"])
def test_target_geometry_eos_flux_and_order(model,policy):
    s,grid=physical_snapshot(policy,model=model)
    other,other_grid=physical_snapshot(policy,model=model,seed=23)
    target=target_for(grid); other_target=target_for(other_grid,seed=23)
    op=PeriodicDualVolumeRestriction.from_grids(grid,target)
    result=snapshot_projected_euler_flux(s,grid,policy=policy,target_grid=target)
    again=snapshot_projected_euler_flux(other,other_grid,policy=policy,target_grid=other_target)
    r,f=result["report"],result["fields"]
    assert r["protocol"]=="direct_dual_volume_euler_flux_si_v1"
    assert r["target_mesh_id"]==target.native_mesh.mesh_id and r["output_order"]=="Cartesian_C"
    assert r["correction"]["status"]=="ok"
    assert r["fine_thermodynamics"]["thermodynamic_admissible"]
    assert r["coarse_thermodynamics"]["thermodynamic_admissible"]
    assert r["restriction"]["coarse_shape"]==list(target.shape)
    assert r["correction"]["coarse_point_count"]==18
    assert r["restriction"]["prolongation"] is None
    assert (r["endpoint_audit"] is not None)==(policy=="keep")
    channels=("rho","rhou","rhov","rhow","rhoE")
    values=[s.fields[name].values for name in channels]
    if policy=="keep":
        values=[grid.unique_values(x,require_matching_endpoints=False) for x in values]
    U=grid.to_grid(np.column_stack(values),support="unique")
    Uc=dense_project(op,U); pf=pressure(U,model); pc=pressure(Uc,model)
    np.testing.assert_allclose(f["coarse_state"],Uc,rtol=3e-14,atol=1e-10)
    np.testing.assert_allclose(f["pressure_bar"],dense_project(op,pf),atol=1e-8,rtol=0.)
    np.testing.assert_allclose(f["pressure_resolved"],pc,atol=1e-8,rtol=0.)
    np.testing.assert_allclose(f["flux_correction"],dense_project(op,direct_flux(U,pf))-direct_flux(Uc,pc),
                               atol=1e-8,rtol=2e-12)
    coarse=result["coarse_snapshot"]
    expected_coords=target.to_grid(target.native_mesh.coordinates[target.retained],support="unique").reshape(-1,3)
    np.testing.assert_allclose(coarse.mesh.coordinates,expected_coords,atol=1e-15,rtol=0.)
    assert coarse.mesh.node_weights.sum()==pytest.approx(grid.volume)
    for i,name in enumerate(channels):
        np.testing.assert_array_equal(coarse.fields[name].values,f["coarse_state"][...,i].ravel())
        entry=r["conservative_integrals"][name]
        assert entry["coarse"]==pytest.approx(entry["fine"],abs=1e-9)
    for name in f:
        np.testing.assert_array_equal(f[name],again["fields"][name])
    json.dumps(r,allow_nan=False)


@pytest.mark.parametrize("model",["calorically_perfect_gas","tabulated_ideal_gas"])
def test_nested_snapshot_limit(model):
    s,grid=physical_snapshot(model=model)
    target=target_for(grid,(2,)*3,shift=tuple(.5*np.asarray(grid.spacing)))
    a=snapshot_restricted_euler_flux(s,grid,policy="periodic_quotient",factors=(2,)*3,target_grid=target)
    b=snapshot_projected_euler_flux(s,grid,policy="periodic_quotient",target_grid=target)
    for key in a["fields"]:
        np.testing.assert_allclose(a["fields"][key],b["fields"][key],atol=5e-9,rtol=2e-11)
    assert a["report"]["protocol"]=="nested_euler_flux_si_v1"
    assert b["report"]["protocol"]=="direct_dual_volume_euler_flux_si_v1"


@pytest.mark.parametrize("kind",["missing_eos","missing_energy","nonfinite_energy","negative_fine_pressure"])
def test_independent_kinematic_availability(kind):
    s,grid=physical_snapshot()
    if kind=="missing_eos":
        s=replace(s,case=Case(s.case.case_id))
    elif kind=="missing_energy":
        s=replace(s,fields={k:v for k,v in s.fields.items() if k!="rhoE"})
    else:
        e=s.fields["rhoE"].values.copy(); e[0]=np.nan if kind=="nonfinite_energy" else 0.
        s=replace(s,fields={**s.fields,"rhoE":Field(e,"J/m^3","node")})
    a=snapshot_projected_euler_flux(s,grid,policy="periodic_quotient",target_grid=target_for(grid))
    r=a["report"]
    assert r["kinematics"]["status"]=="ok" and a["coarse_snapshot"] is not None
    assert r["fine_flux"]["status"]==r["correction"]["status"]=="unavailable"
    assert "flux_correction" not in a["fields"]
    if kind in ("missing_energy","nonfinite_energy"):
        assert "rhoE" not in a["coarse_snapshot"].fields
    json.dumps(r,allow_nan=False)


def test_coarse_outside_table_does_not_remove_fine_flux():
    s,grid=physical_snapshot(model="tabulated_ideal_gas",hot=True)
    a=snapshot_projected_euler_flux(s,grid,policy="periodic_quotient",
        target_grid=target_for(grid,(2,)*3,shift=(0.,)*3))
    r=a["report"]
    assert r["fine_thermodynamics"]["thermodynamic_admissible"]
    assert not r["coarse_thermodynamics"]["thermodynamic_admissible"]
    assert r["fine_flux"]["status"]==r["filtered_pressure"]["status"]=="ok"
    assert r["coarse_flux"]["status"]==r["correction"]["status"]=="unavailable"
    json.dumps(r,allow_nan=False)


def test_target_geometry_mismatch():
    s,grid=physical_snapshot()
    mesh,_=fixture((3,)*3,(.41,)*3)
    bad=qualify_periodic_cartesian(mesh,(3,)*3)
    with pytest.raises(ValueError,match="periodic lengths"):
        snapshot_projected_euler_flux(s,grid,policy="periodic_quotient",target_grid=bad)
    with pytest.raises(ValueError,match="qualified fine and target"):
        snapshot_projected_euler_flux(s,grid,policy="periodic_quotient",target_grid=mesh)


def test_native_duplicate_defect_remains_audit_only():
    s,grid=physical_snapshot("keep"); target=target_for(grid)
    a=snapshot_projected_euler_flux(s,grid,policy="keep",target_grid=target)
    energy=s.fields["rhoE"].values.copy()
    energy[np.setdiff1d(np.arange(len(energy)),grid.retained)[0]]=np.nan
    s=replace(s,fields={**s.fields,"rhoE":Field(energy,"J/m^3","node")})
    b=snapshot_projected_euler_flux(s,grid,policy="keep",target_grid=target)
    assert b["report"]["endpoint_audit"]["rhoE"]["nonfinite_pairs"]==1
    np.testing.assert_array_equal(a["fields"]["flux_correction"],b["fields"]["flux_correction"])


def test_target_identity_snapshot():
    s,grid=physical_snapshot()
    a=snapshot_projected_euler_flux(s,grid,policy="periodic_quotient",target_grid=grid)
    assert a["report"]["restriction"]["identity"]
    assert a["report"]["correction"]["status"]=="ok"
    np.testing.assert_array_equal(a["fields"]["flux_correction"],0.)
    np.testing.assert_array_equal(a["fields"]["tau"],0.)
