"""Physical Favre moments and Euler flux on qualified nonnested volumes."""

import json

import numpy as np
import pytest

from cfdbenchmark.metrics.euler_flux import (
    restricted_favre_moments, restricted_euler_flux_correction, flux_correction_statistics,
)
from cfdbenchmark.operators.dual_volume import PeriodicDualVolumeRestriction
from cfdbenchmark.operators.restriction import PeriodicBlockRestriction
from test_dual_volume import operator, dense_axis, dense_project
from test_nested_euler_flux import state, pressure, direct_flux


@pytest.mark.parametrize("nonlinear",[False,True])
def test_direct_nonnested_flux_and_centered_covariance(nonlinear):
    q=operator(); U=state(q,nonlinear=nonlinear); Uc=dense_project(q,U)
    pf=pressure(U,nonlinear); pc=pressure(q(U),nonlinear)
    r=restricted_euler_flux_correction(U,q,pressure_fine=pf,pressure_coarse=pc)
    np.testing.assert_allclose(r["coarse_state"],Uc,rtol=3e-14,atol=1e-10)
    np.testing.assert_allclose(r["flux_correction"],dense_project(q,direct_flux(U,pf))-
                               direct_flux(Uc,pressure(Uc,nonlinear)),rtol=1e-11,atol=5e-9)
    np.testing.assert_allclose(r["flux_correction"][...,0],0.,atol=1e-13)
    np.testing.assert_allclose(r["momentum_split_error"],0.,atol=3e-10)
    rho=U[...,0]; u=U[...,1:4]/rho[...,None]
    mats=[dense_axis(q,j) for j in range(3)]
    for i,j,k in np.ndindex(q.coarse_shape):
        weights=np.einsum("i,j,k->ijk",mats[0][i],mats[1][j],mats[2][k])*rho
        center=np.einsum("ijk,ijkl->l",weights,u)/weights.sum()
        v=u-center
        covariance=np.einsum("ijk,ijkl,ijkm->lm",weights,v,v)
        np.testing.assert_allclose(r["tau"][i,j,k],covariance,atol=3e-14)
    assert np.linalg.eigvalsh(r["tau"]).min()>=-1e-13
    np.testing.assert_allclose(r["kinetic_filtered"],r["kinetic_resolved"]+r["kinetic_sgs"],atol=1e-13)
    if nonlinear:
        assert np.max(np.abs(r["pressure_commutator"]+.4*r["kinetic_sgs"]))>1.
    else:
        np.testing.assert_allclose(r["pressure_commutator"],-.4*r["kinetic_sgs"],atol=3e-10)
    report=flux_correction_statistics(r["flux_correction"],q)
    assert report["coarse_point_count"]==np.prod(q.coarse_shape)
    assert report["physical_volume_m3"]==q.volume
    for name,sl,unit in (("mass",slice(0,1),"kg/(m^2*s)"),("momentum",slice(1,4),"Pa"),
                         ("total_energy",slice(4,5),"W/m^2")):
        assert report["groups"][name]["unit"]==unit
        assert report["groups"][name]["rms"]==pytest.approx(np.sqrt(np.mean(r["flux_correction"][...,sl]**2)))
    json.dumps(report,allow_nan=False)


@pytest.mark.parametrize("nonlinear",[False,True])
def test_nested_physical_limit(nonlinear):
    a=PeriodicBlockRestriction((8,12,8),(.125,.25,.375),origin=(1.,-2.,.5),factors=(2,3,2))
    b=PeriodicDualVolumeRestriction(a.shape,a.spacing,origin=a.origin,target_shape=a.coarse_shape,
        target_spacing=a.coarse_spacing,target_origin=a.coarse_origin)
    U=state(a,nonlinear=nonlinear); pf=pressure(U,nonlinear)
    r=[restricted_euler_flux_correction(U,q,pressure_fine=pf,pressure_coarse=pressure(q(U),nonlinear))
       for q in (a,b)]
    for key in r[0]:
        np.testing.assert_allclose(r[0][key],r[1][key],rtol=2e-11,atol=5e-9)


def test_identity_and_nontrivial_shift():
    a=operator((4,6,8),(4,6,8),shift=(0.,)*3)
    U=state(a); p=pressure(U)
    r=restricted_euler_flux_correction(U,a,pressure_fine=p,pressure_coarse=p)
    for key in ("tau","kinetic_sgs","flux_correction","momentum_split_error","pressure_commutator"):
        np.testing.assert_array_equal(r[key],0.)
    b=operator((4,6,8),(4,6,8),shift=(.0625,.125,.1875))
    assert not b.is_identity
    r=restricted_favre_moments(U[...,0],U[...,1:4],b)
    assert np.max(r["kinetic_sgs"])>0.


def test_galilean_invariance_of_covariance():
    q=operator(); rng=np.random.default_rng(42)
    rho=rng.integers(1,5,size=q.shape)*.5
    u=rng.integers(-16,17,size=(*q.shape,3))*.125
    a=restricted_favre_moments(rho,rho[...,None]*u,q)
    b=restricted_favre_moments(rho,rho[...,None]*(u+[2.**24,-2.**23,2.**22]),q)
    for key in ("tau","kinetic_sgs","density_velocity_covariance","shifted_kinetic_closure_error"):
        np.testing.assert_array_equal(a[key],b[key])
