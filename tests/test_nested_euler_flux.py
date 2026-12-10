"""Manufactured nested volume geometry, SR residuals and Euler commutators."""

import json
from itertools import product

import numpy as np
import pytest

from cfdbenchmark.operators.restriction import PeriodicBlockRestriction
from cfdbenchmark.metrics.euler_flux import (
    euler_flux, restricted_favre_moments, restricted_euler_flux_correction,
    flux_correction_statistics,
)


def operator(shape=(8,12,8), factors=(2,3,2)):
    return PeriodicBlockRestriction(shape, (.125,.25,.375), origin=(1.,-2.,.5), factors=factors)


def direct_blocks(q, x):
    out = np.empty((*q.coarse_shape,*x.shape[3:]))
    for i in np.ndindex(q.coarse_shape):
        block = tuple(slice(k*r,(k+1)*r) for k,r in zip(i,q.factors))
        out[i] = np.mean(x[block],axis=(0,1,2))
    return out


def state(q, *, nonlinear=False, seed=42):
    rng = np.random.default_rng(seed)
    rho = rng.uniform(.5,3.,size=q.shape)
    u = rng.normal(size=(*q.shape,3))+[1.,2.,-3.]
    t = rng.uniform(100.,500.,size=q.shape)
    e = 5000.+500.*t+(.25*t*t if nonlinear else 0.)
    return np.concatenate((rho[...,None],rho[...,None]*u,(rho*(e+.5*np.sum(u*u,axis=-1)))[...,None]),axis=-1)


def pressure(U, nonlinear=False):
    rho = U[...,0]; u = U[...,1:4]/rho[...,None]
    e = U[...,4]/rho-.5*np.sum(u*u,axis=-1)-5000.
    # Manufactured nonlinear caloric relation: e=500 T + .25 T^2.
    t = 2*e/(500.+np.sqrt(500.**2+e)) if nonlinear else e/500.
    return 200.*rho*t


def direct_flux(U,p):
    rho=U[...,0]; u=U[...,1:4]/rho[...,None]
    f=np.empty((*rho.shape,3,5))
    f[..., :,0]=U[...,1:4]
    f[..., :,1:4]=rho[...,None,None]*u[..., :,None]*u[...,None,:]+p[...,None,None]*np.eye(3)
    f[..., :,4]=(U[...,4]+p)[...,None]*u
    return f


@pytest.mark.parametrize("factors", [(1,1,1),(2,3,2),(4,2,1)])
def test_geometry_conservation_right_inverse_and_bounds(factors):
    q=operator(factors=factors)
    rng=np.random.default_rng(42)
    x=rng.normal(size=(*q.shape,2,3)); before=x.copy()
    y=q(x)
    np.testing.assert_allclose(y,direct_blocks(q,x),atol=2e-15)
    np.testing.assert_allclose(y.mean((0,1,2)),x.mean((0,1,2)),atol=2e-15)
    assert q.coarse_cell_volume*np.prod(q.coarse_shape)==pytest.approx(q.volume)
    np.testing.assert_allclose(q(np.ones(q.shape)),1.)
    assert y.min()>=x.min() and y.max()<=x.max()
    np.testing.assert_array_equal(x,before)
    assert not np.shares_memory(x,y)
    np.testing.assert_allclose(q(q.prolong(y)),y,atol=2e-15)
    np.testing.assert_allclose(q.residual(x)+q.prolong(y),x,atol=2e-15)
    np.testing.assert_allclose(q(q.residual(x)),0.,atol=2e-15)
    centers=q.coordinates(coarse=True).reshape(*q.coarse_shape,3)
    fine=q.coordinates(coarse=False).reshape(*q.shape,3)
    np.testing.assert_allclose(centers,direct_blocks(q,fine),atol=2e-15)
    q.require_target(q.coarse_shape,q.coarse_spacing,q.coarse_origin)
    q.require_target(q.coarse_shape,q.coarse_spacing,np.array(q.coarse_origin)+q.lengths)
    json.dumps(q.metadata(),allow_nan=False)


def test_target_same_origin_and_index_shift_rejected():
    q=operator()
    with pytest.raises(ValueError,match="nested aggregate"):
        q.require_target(q.coarse_shape,q.coarse_spacing,q.origin)
    with pytest.raises(ValueError,match="nested aggregate"):
        q.require_target(q.coarse_shape,q.coarse_spacing,np.array(q.coarse_origin)+q.coarse_spacing)
    with pytest.raises(ValueError,match="nested aggregate"):
        q.require_target((4,4,3),q.coarse_spacing,q.coarse_origin)
    with pytest.raises(ValueError,match="nested aggregate"):
        q.require_target(q.coarse_shape,np.array(q.coarse_spacing)*1.01,q.coarse_origin)


def test_three_level_geometry_and_conservative_residual_partition():
    fm=operator()
    mc=PeriodicBlockRestriction(fm.coarse_shape,fm.coarse_spacing,origin=fm.coarse_origin,factors=(2,2,2))
    fc=operator(factors=tuple(a*b for a,b in zip(fm.factors,mc.factors)))
    assert fc.coarse_shape==mc.coarse_shape
    assert fc.coarse_origin==mc.coarse_origin
    assert fc.coarse_spacing==mc.coarse_spacing
    u=state(fm)
    middle=fm(u); coarse=mc(middle)
    np.testing.assert_allclose(fc(u),coarse,rtol=2e-15,atol=2e-10)
    np.testing.assert_array_equal(fc.prolong(coarse),fm.prolong(mc.prolong(coarse)))
    np.testing.assert_allclose(fc.residual(u),fm.residual(u)+fm.prolong(mc.residual(middle)),atol=3e-10)
    np.testing.assert_allclose(fc(fc.residual(u)),0.,atol=3e-10)


@pytest.mark.parametrize("nonlinear", [False, True])
def test_flux_and_favre_partition_with_explicit_caloric_law(nonlinear):
    q=operator(); U=state(q,nonlinear=nonlinear); Uc=q(U)
    pf,pc=pressure(U,nonlinear),pressure(Uc,nonlinear)
    before=U.copy()
    result=restricted_euler_flux_correction(U,q,pressure_fine=pf,pressure_coarse=pc)
    expected=direct_blocks(q,direct_flux(U,pf))-direct_flux(Uc,pc)
    np.testing.assert_allclose(euler_flux(U,pf),direct_flux(U,pf),rtol=1e-14,atol=1e-10)
    np.testing.assert_allclose(result["flux_correction"],expected,atol=2e-9,rtol=2e-12)
    np.testing.assert_allclose(result["flux_correction"][...,0],0.,atol=1e-14)
    np.testing.assert_allclose(result["momentum_split_error"],0.,atol=2e-10)
    np.testing.assert_allclose(result["kinetic_filtered"],result["kinetic_resolved"]+result["kinetic_sgs"],atol=1e-13)
    assert np.linalg.eigvalsh(result["tau"]).min()>=-1e-13
    assert np.max(np.abs(result["flux_correction"][...,4]))>0.
    if nonlinear:
        assert np.max(np.abs(result["pressure_commutator"]+.4*result["kinetic_sgs"]))>1.
    else:
        np.testing.assert_allclose(result["pressure_commutator"],-.4*result["kinetic_sgs"],atol=2e-10)
    # Independently centered parent covariance at every aggregate.
    u=U[...,1:4]/U[...,:1]
    for i in np.ndindex(q.coarse_shape):
        b=tuple(slice(k*r,(k+1)*r) for k,r in zip(i,q.factors))
        v=u[b]-result["velocity_favre"][i]
        expected_tau=np.mean(U[b][...,0,None,None]*v[..., :,None]*v[...,None,:],axis=(0,1,2))
        np.testing.assert_allclose(result["tau"][i],expected_tau,atol=2e-14)
    stats=flux_correction_statistics(result["flux_correction"],q)
    for name,sl,unit in (("mass",slice(0,1),"kg/(m^2*s)"),("momentum",slice(1,4),"Pa"),("total_energy",slice(4,5),"W/m^2")):
        entry=stats["groups"][name]; a=result["flux_correction"][...,sl]
        assert entry["unit"]==unit
        assert entry["rms"]==pytest.approx(np.sqrt(np.mean(a*a)))
        np.testing.assert_allclose(entry["mean_by_direction_channel"],a.mean((0,1,2)),atol=1e-10)
    json.dumps(stats,allow_nan=False)
    np.testing.assert_array_equal(U,before)


@pytest.mark.parametrize("nonlinear",[False,True])
def test_nested_favre_stress_and_euler_flux_telescope(nonlinear):
    fm=operator(); mc=PeriodicBlockRestriction(fm.coarse_shape,fm.coarse_spacing,origin=fm.coarse_origin,factors=(2,2,2))
    fc=operator(factors=(4,6,4))
    U=state(fm,nonlinear=nonlinear); Um=fm(U); Uc=mc(Um)
    pf,pm,pc=(pressure(x,nonlinear) for x in (U,Um,Uc))
    a=restricted_euler_flux_correction(U,fm,pressure_fine=pf,pressure_coarse=pm)
    b=restricted_euler_flux_correction(Um,mc,pressure_fine=pm,pressure_coarse=pc)
    c=restricted_euler_flux_correction(U,fc,pressure_fine=pf,pressure_coarse=pressure(fc(U),nonlinear))
    np.testing.assert_allclose(c["tau"],mc(a["tau"])+b["tau"],atol=1e-13)
    np.testing.assert_allclose(c["kinetic_sgs"],mc(a["kinetic_sgs"])+b["kinetic_sgs"],atol=1e-13)
    np.testing.assert_allclose(c["flux_correction"],mc(a["flux_correction"])+b["flux_correction"],atol=3e-9,rtol=1e-12)
    np.testing.assert_allclose(c["pressure_commutator"],mc(a["pressure_commutator"])+b["pressure_commutator"],atol=3e-10)


def test_identity_and_constant_state():
    q=operator(factors=(1,1,1)); U=state(q); p=pressure(U)
    r=restricted_euler_flux_correction(U,q,pressure_fine=p,pressure_coarse=p)
    for name in ("tau","kinetic_sgs","flux_correction","momentum_split_error","pressure_commutator"):
        np.testing.assert_array_equal(r[name],0.)
    q=operator(); U=np.broadcast_to(np.array([2.,4.,-2.,0.,500005.]),(*q.shape,5)); p=pressure(U)
    r=restricted_euler_flux_correction(U,q,pressure_fine=p,pressure_coarse=pressure(q(U)))
    np.testing.assert_array_equal(r["flux_correction"],0.)


def test_galilean_invariant_restricted_covariance():
    q=operator(); rng=np.random.default_rng(3)
    rho=rng.integers(1,5,size=q.shape)*.5
    u=rng.integers(-16,17,size=(*q.shape,3))*.125
    a=restricted_favre_moments(rho,rho[...,None]*u,q)
    b=restricted_favre_moments(rho,rho[...,None]*(u+[2.**24,-2.**23,2.**22]),q)
    for key in ("tau","kinetic_sgs","density_velocity_covariance","shifted_kinetic_closure_error"):
        np.testing.assert_array_equal(a[key],b[key])


@pytest.mark.parametrize("kind",["noninteger","bool","negative","nondivisible","coarse_one","bad_shape","bad_spacing","bad_origin","overflow"])
def test_invalid_geometry(kind):
    shape,spacing,origin,factors=(8,12,8),(.2,.3,.4),(0.,)*3,(2,3,2)
    if kind=="noninteger": factors=(2.,3,2)
    elif kind=="bool": factors=(True,3,2)
    elif kind=="negative": factors=(-2,3,2)
    elif kind=="nondivisible": factors=(3,3,2)
    elif kind=="coarse_one": factors=(8,3,2)
    elif kind=="bad_shape": shape=(8,12)
    elif kind=="bad_spacing": spacing=(.2,np.nan,.4)
    elif kind=="bad_origin": origin=(0.,0.,np.inf)
    else: spacing=(1e308,.3,.4)
    with pytest.raises(ValueError):
        PeriodicBlockRestriction(shape,spacing,origin=origin,factors=factors)


@pytest.mark.parametrize("kind",["complex","nan","inf","shape","empty","overflow"])
def test_invalid_restriction_fields(kind):
    q=operator(); x=np.ones(q.shape)
    if kind=="complex": x=x.astype(complex)
    elif kind=="nan": x.flat[0]=np.nan
    elif kind=="inf": x.flat[0]=np.inf
    elif kind=="shape": x=x[:2]
    elif kind=="empty": x=np.empty((*q.shape,0))
    else: x.fill(1e308)
    with pytest.raises(ValueError): q(x)


@pytest.mark.parametrize("kind",["negative_rho","nan_p","zero_p","negative_pc","bad_shape","complex_state","invalid_energy","overflow_flux"])
def test_invalid_flux_inputs(kind):
    q=operator(); U=state(q); p=pressure(U); pc=pressure(q(U))
    if kind=="negative_rho": U[...,0]=-1.
    elif kind=="nan_p": p.flat[0]=np.nan
    elif kind=="zero_p": p.flat[0]=0.
    elif kind=="negative_pc": pc.flat[0]=-1.
    elif kind=="bad_shape": pc=pc[...,None]
    elif kind=="complex_state": U=U.astype(complex)
    elif kind=="invalid_energy": U[...,4]=np.inf
    else: U[...,4]=1e307; U[...,1]=1e100
    with pytest.raises(ValueError): restricted_euler_flux_correction(U,q,pressure_fine=p,pressure_coarse=pc)
