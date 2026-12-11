"""Independent dense SVD and analytical checks for signed constraint controls."""

import json
from math import prod

import numpy as np
import pytest

from cfdbenchmark.operators.constraint_projection import PeriodicConstraintProjector
from cfdbenchmark.operators.dual_volume import PeriodicDualVolumeRestriction
from cfdbenchmark.operators.restriction import PeriodicBlockRestriction


def overlap(shape=(7,5,4),target=(3,3,2),shift=(.17,-.23,.32)):
    return PeriodicDualVolumeRestriction(shape,(1.,)*3,origin=(0.,)*3,target_shape=target,
        target_spacing=np.asarray(shape)/target,target_origin=shift)


def dense(q):
    """Independent dense operator from physical interval intersections."""
    axes=[]
    for n,m,h,H,L,o,O in zip(q.shape,q.coarse_shape,q.spacing,q.coarse_spacing,q.lengths,q.origin,q.coarse_origin,strict=True):
        f=h*np.arange(n)
        c=np.mod(O-o+H*np.arange(m),L)
        d=f[None,:]-c[:,None]
        w=np.zeros((m,n))
        for shift in (-L,0.,L):
            w+=np.maximum(0.,np.minimum(d+shift+h/2.,H/2.)-np.maximum(d+shift-h/2.,-H/2.))/H
        axes.append(w)
    return np.kron(np.kron(*axes[:2]),axes[2])


@pytest.mark.parametrize("shape,target,shift", [((7,5,4),(3,3,2),(.17,-.23,.32)),
    ((6,4,4),(3,2,2),(.5,.5,.5)),((5,4,3),(5,3,3),(.11,-.37,.12)),
    ((5,5,4),(3,4,3),(7.13,-9.41,12.25))])
def test_dense_minimum_norm_oracle(shape,target,shift):
    q=overlap(shape,target,shift); p=PeriodicConstraintProjector(q); rng=np.random.default_rng(42)
    u=rng.normal(size=(*shape,2,3)); c=rng.normal(size=(*target,2,3)); before=u.copy(); cb=c.copy()
    D=dense(q); B=np.linalg.pinv(D); x=u.reshape(prod(shape),-1); y=c.reshape(prod(target),-1)
    baseline=p.right_inverse(c); projected=p.project(u,c); residual=p.nullspace(u)
    np.testing.assert_allclose(baseline.reshape(x.shape),B@y,atol=2e-13,rtol=2e-12)
    np.testing.assert_allclose(projected.reshape(x.shape),x+B@(y-D@x),atol=2e-13,rtol=2e-12)
    np.testing.assert_allclose(residual.reshape(x.shape),x-B@D@x,atol=2e-13,rtol=2e-12)
    np.testing.assert_allclose(q(projected),c,atol=2e-13,rtol=2e-12)
    np.testing.assert_allclose(q(residual),0.,atol=2e-13)
    np.testing.assert_allclose(projected-baseline,residual,atol=2e-13)
    np.testing.assert_allclose(np.mean((projected-u)*residual,axis=(0,1,2)),0.,atol=2e-13)
    np.testing.assert_allclose(p.project(projected,c),projected,atol=2e-13)
    np.testing.assert_allclose(p.right_inverse(np.ones(target)),1.,atol=2e-13)
    np.testing.assert_allclose(projected.mean((0,1,2)),c.mean((0,1,2)),atol=2e-13)
    assert p.condition_number==pytest.approx(np.linalg.cond(D),rel=2e-12)
    assert p.metadata()["positive_filter"] is False
    np.testing.assert_array_equal(u,before);np.testing.assert_array_equal(c,cb)
    json.dumps(p.metadata(),allow_nan=False)


@pytest.mark.parametrize("factors",[(1,1,1),(2,2,1),(4,2,2)])
def test_nested_parity(factors):
    q=PeriodicBlockRestriction((8,4,4),(.125,.25,.5),origin=(1.,-2.,.5),factors=factors)
    p=PeriodicConstraintProjector(q); rng=np.random.default_rng(23)
    u=rng.normal(size=(*q.shape,5)); c=rng.normal(size=(*q.coarse_shape,5))
    np.testing.assert_array_equal(p.right_inverse(c),q.prolong(c))
    np.testing.assert_array_equal(p.nullspace(u),q.residual(u))
    np.testing.assert_allclose(p.project(u,c),q.prolong(c)+q.residual(u),atol=2e-15)
    np.testing.assert_allclose(q(p.project(u,c)),c,atol=2e-15)


def test_positive_restriction_can_have_signed_inverse():
    q=overlap((4,2,2),(4,2,2),(.25,0.,0.));p=PeriodicConstraintProjector(q)
    c=np.ones(q.coarse_shape);c[0]=10.
    v=p.right_inverse(c)
    assert v.min()<0. and c.min()>0.
    np.testing.assert_allclose(q(v),c,atol=2e-14)
    assert p.metadata()["axis_qualification"][0]["minimum_inverse_weight"]<0.


def test_rank_deficient_restriction_still_valid_for_averaging():
    q=overlap((4,2,2),(4,2,2),(.5,0.,0.))
    np.testing.assert_array_equal(q(np.ones(q.shape)),1.)
    with pytest.raises(ValueError,match="rank deficient"):PeriodicConstraintProjector(q)


def test_full_condition_limit_not_just_axis_limit():
    q=overlap((4,4,4),(4,4,4),(.4,.4,.4)) # axis cond=5, product=125
    with pytest.raises(ValueError,match="full tensor-product"):PeriodicConstraintProjector(q,max_condition=100.)
    assert PeriodicConstraintProjector(q,max_condition=200.).condition_number==pytest.approx(125.)


@pytest.mark.parametrize("limit",[True,0.,np.nan,np.inf,1e6])
def test_invalid_condition_limit(limit):
    with pytest.raises(ValueError):PeriodicConstraintProjector(overlap(),max_condition=limit)


@pytest.mark.parametrize("defect",["fine_shape","coarse_shape","trailing","nonfinite","complex","empty"])
def test_invalid_fields(defect):
    q=overlap();p=PeriodicConstraintProjector(q);x=np.ones((*q.shape,2));c=np.ones((*q.coarse_shape,2))
    if defect=="fine_shape":x=x[:2]
    elif defect=="coarse_shape":c=c[:1]
    elif defect=="trailing":c=c[...,0]
    elif defect=="nonfinite":x.flat[0]=np.nan
    elif defect=="complex":c=c.astype(complex)
    else:c=np.empty((*q.coarse_shape,0))
    with pytest.raises(ValueError):p.project(x,c)
