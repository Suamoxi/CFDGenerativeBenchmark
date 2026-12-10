"""Manufactured conservative conditioning, geometry, residual and identity tests."""

import json
from dataclasses import replace
from itertools import product

import numpy as np
import pytest

from cfdbenchmark.contracts import Case, Field, Mesh, Population, Snapshot, CONSERVATIVE_UNITS
from cfdbenchmark.metrics import conditional_sr_consistency, snapshot_sr_consistency
from cfdbenchmark.operators.cartesian import qualify_periodic_cartesian
from cfdbenchmark.operators.restriction import PeriodicBlockRestriction
from cfdbenchmark.operators.dual_volume import PeriodicDualVolumeRestriction
from cfdbenchmark.b45_sr import evaluate_sr_consistency


def block():
    return PeriodicBlockRestriction((4,2,2),(.25,.5,.5),origin=(0.,)*3,factors=(2,1,1))


def test_orthogonal_residual_partition_and_signed_integral():
    q=block(); scales=np.array([1.,-2.,3.,-4.,5.])
    coarse=np.broadcast_to(np.array([10.,1.,0.,0.,1e5]),(*q.coarse_shape,5)).copy()
    r=np.broadcast_to(np.array([1.,-1.,1.,-1.])[:,None,None,None]*scales,(*q.shape,5)).copy()
    delta=np.broadcast_to(2*scales,coarse.shape)
    u=q.prolong(coarse+delta)+r; before=u.copy()
    result=conditional_sr_consistency(u,coarse,q)
    for i,name in enumerate(CONSERVATIVE_UNITS):
        f=result["fields"][name]; p=result["report"]["channels"][name]
        np.testing.assert_array_equal(f["intrinsic_residual"],r[...,i])
        np.testing.assert_array_equal(f["mismatch"],delta[...,i])
        np.testing.assert_array_equal(f["conditioned_restricted"],delta[...,i])
        np.testing.assert_array_equal(f["residual_split_error"],0.)
        np.testing.assert_array_equal(f["restriction_closure_error"],0.)
        np.testing.assert_array_equal(f["intrinsic_restricted"],0.)
        assert p["mismatch"]["integrated_error"]==pytest.approx(2*scales[i]*q.volume)
        assert p["conditioned_residual"]["rms"]==pytest.approx(np.sqrt(5.)*abs(scales[i]))
        assert p["residual_partition"]["coarse_leakage_mean_square_fraction"]==pytest.approx(.8)
        assert abs(p["residual_partition"]["normalized_mean_square_closure_error"])<1e-14
    assert result["report"]["channels"]["rhov"]["mismatch"]["rms_over_condition_rms"] is None
    np.testing.assert_array_equal(u,before)
    json.dumps(result["report"],allow_nan=False)


def test_matched_coarse_but_nonzero_fine_fluctuations():
    q=block(); u=np.random.default_rng(42).normal(size=(*q.shape,5))
    p=conditional_sr_consistency(u,q(u),q)
    for name in CONSERVATIVE_UNITS:
        f=p["fields"][name]; r=p["report"]["channels"][name]
        np.testing.assert_array_equal(f["mismatch"],0.)
        assert r["intrinsic_residual"]["rms"]>0.
        assert r["residual_partition"]["coarse_leakage_mean_square_fraction"]==0.
        np.testing.assert_allclose(f["intrinsic_restricted"],0.,atol=2e-16)


def test_zero_global_error_is_not_pointwise_consistency():
    q=block(); condition=np.ones((*q.coarse_shape,5)); delta=np.zeros_like(condition)
    delta[0,...,0]=1.; delta[1,...,0]=-1.
    r=conditional_sr_consistency(q.prolong(condition+delta),condition,q)["report"]["channels"]["rho"]
    assert r["mismatch"]["integrated_error"]==0. and r["mismatch"]["rms"]==1.
    assert r["residual_partition"]["coarse_leakage_mean_square_fraction"]==1.


def test_nonnested_impulse_no_inferred_residual():
    q=PeriodicDualVolumeRestriction((8,2,2),(1.,)*3,origin=(0.,)*3,target_shape=(2,2,2),target_spacing=(4.,1.,1.),target_origin=(0.,)*3)
    u=np.ones((*q.shape,5));u[1,...,0]+=1.
    condition=np.ones((*q.coarse_shape,5));r=conditional_sr_consistency(u,condition,q)
    np.testing.assert_array_equal(r["fields"]["rho"]["mismatch"][:,0,0],[.25,0.])
    assert not r["report"]["nested_residual_supported"]
    assert set(r["fields"]["rho"])=={"restricted","condition","mismatch"}
    assert r["report"]["channels"]["rho"]["mismatch"]["rms"]==pytest.approx(.25/np.sqrt(2.))
    json.dumps(r["report"],allow_nan=False)


def test_identity_and_zero_denominators():
    q=PeriodicBlockRestriction((2,2,2),(1.,)*3,origin=(0.,)*3,factors=(1,)*3)
    u=np.zeros((*q.shape,5));r=conditional_sr_consistency(u,u,q)
    for p in r["report"]["channels"].values():
        assert p["mismatch"]["rms"]==0.
        assert p["mismatch"]["rms_over_condition_rms"] is None
        assert p["residual_partition"]["coarse_leakage_mean_square_fraction"] is None
        assert p["residual_partition"]["normalized_mean_square_closure_error"]==0.
    json.dumps(r["report"],allow_nan=False)


@pytest.mark.parametrize("side",["fine","condition"])
def test_nonfinite_channel_independence(side):
    q=block();u=np.ones((*q.shape,5));c=q(u)
    (u if side=="fine" else c)[0,0,0,4]=np.nan
    r=conditional_sr_consistency(u,c,q)["report"]["channels"]
    assert r["rhoE"]["mismatch"]["status"]=="unavailable"
    assert r["rhoE"]["intrinsic_residual"]["status"]==("unavailable" if side=="fine" else "ok")
    assert r["rho"]["mismatch"]["rms"]==0.
    json.dumps(r,allow_nan=False)


@pytest.mark.parametrize("defect",["shape","dtype","operator"])
def test_structural_array_rejection(defect):
    q=block();u=np.ones((*q.shape,5));c=q(u)
    if defect=="shape":c=c[...,:4]
    elif defect=="dtype":u=u.astype(complex)
    else:q=None
    with pytest.raises(ValueError):conditional_sr_consistency(u,c,q)


def grid_for(shape,spacing,origin,seed=42):
    native=tuple(n+1 for n in shape)
    ijk=np.array(list(product(*(range(n) for n in native))))
    offsets=np.array(list(product((0,1),repeat=3)))
    cells=np.array([np.ravel_multi_index((np.array(a)+offsets).T,native) for a in product(*(range(n) for n in shape))])
    order=np.random.default_rng(seed).permutation(len(ijk))
    mesh=Mesh("mesh",ijk[order]*spacing+origin,cells=np.argsort(order)[cells],cell_type="hex",
              periodic_lengths=tuple(n*h for n,h in zip(shape,spacing,strict=True)))
    return qualify_periodic_cartesian(mesh,native)


def physical(model="calorically_perfect_gas"):
    grid=grid_for((4,4,4),(.125,.25,.5),(1.,-2.,.5))
    rho=np.broadcast_to((2.+.25*(-1.)**np.arange(4))[:,None,None],grid.shape)
    u=np.zeros((*grid.shape,3));u[...,0]=1.+rho
    params=dict(gamma=1.4,gas_constant_J_kg_K=200.,internal_energy_offset_J_kg=5000.)
    meta={"eos_provenance":"manufactured"}
    e=105000.
    if model=="tabulated_ideal_gas":
        params={"gas_constant_J_kg_K":200.};meta["eos_table"]=dict(temperature_K=[0.,100.,200.,400.],specific_internal_energy_J_kg=[5000.,55000.,125000.,285000.]);e=125000.
    U=np.concatenate((rho[...,None],rho[...,None]*u,(rho*(e+.5*np.sum(u*u,axis=-1)))[...,None]),axis=-1)
    return grid,U,Case("HIT",model,params,metadata=meta)


def snap(grid,U,case,policy,sid):
    values=U.reshape(-1,5)[grid.unique_linear]
    if policy=="keep":values=grid.lift(values)
    return Snapshot(sid,grid.mesh_for(policy),case,{k:Field(values[:,i],unit,"node") for i,(k,unit) in enumerate(CONSERVATIVE_UNITS.items())})


def canonical(q,U,case,sid="condition"):
    coords=q.coordinates(coarse=True)
    return Snapshot(sid,Mesh("coarse",coords,node_weights=np.full(len(coords),q.coarse_cell_volume),periodic_lengths=q.lengths),case,
                    {k:Field(U[...,i].ravel(),unit,"node") for i,(k,unit) in enumerate(CONSERVATIVE_UNITS.items())})


@pytest.mark.parametrize("model",["calorically_perfect_gas","tabulated_ideal_gas"])
@pytest.mark.parametrize("kind",["nested","direct"])
@pytest.mark.parametrize("policy,cp",[("keep","drop_max"),("periodic_quotient","keep"),("drop_max","periodic_quotient")])
def test_qualified_snapshot_order_and_eos(model,kind,policy,cp):
    g,U,case=physical(model);a=snap(g,U,case,policy,"draw")
    if kind=="nested":
        q=PeriodicBlockRestriction.from_grid(g,factors=(2,)*3)
        t=grid_for(q.coarse_shape,q.coarse_spacing,q.coarse_origin,seed=23);kw={"factors":(2,)*3,"target_grid":t}
    else:
        t=grid_for((3,2,3),tuple(np.asarray(g.native_mesh.periodic_lengths)/(3,2,3)),(1.03,-2.1,.63),seed=23)
        q=PeriodicDualVolumeRestriction.from_grids(g,t);kw={"target_grid":t}
    c=snap(t,q(U),case,cp,"actual-condition")
    result=snapshot_sr_consistency(a,c,g,policy=policy,condition_policy=cp,**kw);r=result["report"]
    assert r["sample_id"]=="draw" and r["condition_id"]=="actual-condition"
    assert all(v["thermodynamic_admissible"] for v in r["thermodynamics"].values())
    for name in CONSERVATIVE_UNITS:
        np.testing.assert_array_equal(result["fields"][name]["mismatch"],0.)
    assert (r["endpoint_audit"]["fine"] is not None)==(policy=="keep")
    assert (r["endpoint_audit"]["condition"] is not None)==(cp=="keep")
    json.dumps(r,allow_nan=False)


def test_negative_fine_density_can_match_condition_without_admissibility():
    g,U,case=physical();q=PeriodicBlockRestriction.from_grid(g,factors=(2,)*3)
    U[0,0,0,0]=-1.;a=snap(g,U,case,"periodic_quotient","draw");c=canonical(q,q(U),case)
    r=snapshot_sr_consistency(a,c,g,policy="periodic_quotient",condition_policy="periodic_quotient",factors=(2,)*3)["report"]
    assert r["channels"]["rho"]["mismatch"]["rms"]==0.
    assert r["state_audit"]["fine"]["density_invalid_fraction"]==1/64
    assert not r["thermodynamics"]["fine"]["thermodynamic_admissible"]
    assert r["thermodynamics"]["condition"]["thermodynamic_admissible"]
    json.dumps(r,allow_nan=False)


def test_missing_energy_does_not_remove_other_channels():
    g,U,case=physical();q=PeriodicBlockRestriction.from_grid(g,factors=(2,)*3)
    a=snap(g,U,case,"periodic_quotient","draw");c=canonical(q,q(U),case)
    c=replace(c,fields={k:v for k,v in c.fields.items() if k!="rhoE"})
    r=snapshot_sr_consistency(a,c,g,policy="periodic_quotient",condition_policy="periodic_quotient",factors=(2,)*3)["report"]
    assert r["channels"]["rhoE"]["mismatch"]["status"]=="unavailable"
    assert r["channels"]["rhoE"]["intrinsic_residual"]["status"]=="ok"
    assert r["channels"]["rho"]["mismatch"]["rms"]==0.
    assert r["thermodynamics"]["condition"]["status"]=="unavailable"
    json.dumps(r,allow_nan=False)


def test_duplicate_endpoint_audit_does_not_change_constraint():
    g,U,case=physical();q=PeriodicBlockRestriction.from_grid(g,factors=(2,)*3)
    t=grid_for(q.coarse_shape,q.coarse_spacing,q.coarse_origin)
    a=snap(g,U,case,"keep","draw");c=snap(t,q(U),case,"keep","condition")
    for s,grid in ((a,g),(c,t)):
        s.fields["rhoE"].values[np.setdiff1d(np.arange(len(s.mesh.coordinates)),grid.retained)[0]]=np.nan
    r=snapshot_sr_consistency(a,c,g,policy="keep",condition_policy="keep",factors=(2,)*3,target_grid=t)["report"]
    for k in ("fine","condition"):assert r["endpoint_audit"][k]["rhoE"]["nonfinite_pairs"]==1
    assert r["channels"]["rhoE"]["mismatch"]["rms"]==0.


@pytest.mark.parametrize("defect",["case","canonical_order","weights","wrong_target","policy","missing_target"])
def test_reject_incompatible_condition(defect):
    g,U,case=physical();q=PeriodicBlockRestriction.from_grid(g,factors=(2,)*3)
    a=snap(g,U,case,"periodic_quotient","draw");c=canonical(q,q(U),case);kw={"factors":(2,)*3}
    cp="periodic_quotient"
    if defect=="case":c=replace(c,case=replace(case,case_id="other"))
    elif defect=="canonical_order":c=replace(c,mesh=replace(c.mesh,coordinates=c.mesh.coordinates[::-1]))
    elif defect=="weights":c=replace(c,mesh=replace(c.mesh,node_weights=c.mesh.node_weights*2))
    elif defect=="wrong_target":kw["target_grid"]=grid_for(q.coarse_shape,q.coarse_spacing,q.origin)
    elif defect=="policy":cp="keep"
    else:kw={}
    with pytest.raises(ValueError):snapshot_sr_consistency(a,c,g,policy="periodic_quotient",condition_policy=cp,**kw)


def pop(role,snapshots,split="validation"):
    records={s.sample_id:s for s in snapshots};calls=[]
    def load(sid):calls.append(sid);return records[sid]
    return Population(role,role,split,tuple(records),load),calls


def test_condition_weighted_and_draw_weighted_are_distinct():
    g,U,case=physical();q=PeriodicBlockRestriction.from_grid(g,factors=(2,)*3)
    ca=q(U);cb=2*ca
    conditions,cc=pop("reference",[canonical(q,ca,case,"A"),canonical(q,cb,case,"B"),canonical(q,ca,case,"unused")])
    states=[]
    for sid,c,delta in (("b0",cb,0.),("a4",ca,4.),("b1",cb,1.),("b2",cb,1.)):
        fine=q.prolong(c);fine[...,0]+=delta;states.append(snap(g,fine,case,"periodic_quotient",sid))
    draws,dc=pop("generated",states)
    r=evaluate_sr_consistency(draws,conditions,g,condition_ids={"b0":"B","a4":"A","b1":"B","b2":"B"},policy="periodic_quotient",condition_policy="periodic_quotient",factors=(2,)*3)
    assert cc==["A","B"] and dc==["a4","b0","b1","b2"]
    assert [row["sample_id"] for row in r["per_draw"]]==list(draws.sample_ids)
    assert r["unused_condition_ids"]==["unused"]
    k="rho/mismatch/rms"
    assert r["draw_weighted"][k]["mean"]==pytest.approx(1.5)
    assert r["equal_condition"][k]["mean"]==pytest.approx(7/3)
    assert r["equal_condition"][k]["total_count"]==2 and r["draw_weighted"][k]["total_count"]==4
    json.dumps(r,allow_nan=False)


@pytest.mark.parametrize("defect",["missing","unknown","extra","split","loader"])
def test_explicit_pairing_rejects_bad_mapping_or_identity(defect):
    g,U,case=physical();q=PeriodicBlockRestriction.from_grid(g,factors=(2,)*3)
    s=snap(g,U,case,"periodic_quotient","draw");c=canonical(q,q(U),case,"condition")
    draws,dc=pop("generated",[s]);conditions,cc=pop("reference",[c],split="test" if defect=="split" else "validation")
    ids={"draw":"condition"}
    if defect=="missing":ids={}
    elif defect=="unknown":ids={"draw":"draw"}
    elif defect=="extra":ids["extra"]="condition"
    elif defect=="loader":draws=replace(draws,loader=lambda _:replace(s,sample_id="other"))
    with pytest.raises(ValueError):evaluate_sr_consistency(draws,conditions,g,condition_ids=ids,policy="periodic_quotient",condition_policy="periodic_quotient",factors=(2,)*3)
    if defect!="loader":assert not dc and not cc


@pytest.mark.parametrize("kind",["nested","direct"])
def test_population_independent_availability_and_physical_audit(kind):
    g,U,case=physical()
    if kind=="nested":
        q=PeriodicBlockRestriction.from_grid(g,factors=(2,)*3);kw={"factors":(2,)*3}
        condition=canonical(q,q(U),case,"C")
    else:
        t=grid_for((3,2,3),tuple(np.asarray(g.native_mesh.periodic_lengths)/(3,2,3)),(1.03,-2.1,.63))
        q=PeriodicDualVolumeRestriction.from_grids(g,t);kw={"target_grid":t}
        condition=snap(t,q(U),case,"periodic_quotient","C")
    a=snap(g,U,case,"periodic_quotient","valid")
    bad=replace(a,sample_id="missing",fields={k:v for k,v in a.fields.items() if k!="rhoE"})
    draws,_=pop("generated",[a,bad]);conditions,_=pop("reference",[condition])
    r=evaluate_sr_consistency(draws,conditions,g,condition_ids={"valid":"C","missing":"C"},policy="periodic_quotient",condition_policy="periodic_quotient",**kw)
    x=r["draw_weighted"]
    assert x["rho/mismatch/rms"]["available_count"]==2 and x["rho/mismatch/rms"]["mean"]==0.
    assert x["rhoE/mismatch/rms"]["available_count"]==1
    assert x["rho/mismatch/integrated_error"]["unit"]=="kg"
    assert x["thermodynamics/fine/thermodynamic_admissible"]["available_count"]==1
    assert x["thermodynamics/condition/thermodynamic_admissible"]["mean"]==1.
    assert x["rho/intrinsic_residual/rms"]["available_count"]==(2 if kind=="nested" else 0)
    json.dumps(r,allow_nan=False)


def test_missing_eos_does_not_infer_default_or_suppress_consistency():
    g,U,_=physical();case=Case("HIT");q=PeriodicBlockRestriction.from_grid(g,factors=(2,)*3)
    s=snap(g,U,case,"periodic_quotient","draw");c=canonical(q,q(U),case)
    r=snapshot_sr_consistency(s,c,g,policy="periodic_quotient",condition_policy="periodic_quotient",factors=(2,)*3)["report"]
    assert all(v["status"]=="unavailable" for v in r["thermodynamics"].values())
    assert all(v["mismatch"]["rms"]==0. for v in r["channels"].values())
