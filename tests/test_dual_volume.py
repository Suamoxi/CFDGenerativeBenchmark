"""Independent overlap, conservation and nonnested geometry regression."""

import json

import numpy as np
import pytest

from cfdbenchmark.operators.dual_volume import PeriodicDualVolumeRestriction
from cfdbenchmark.operators.restriction import PeriodicBlockRestriction


def operator(shape=(8, 7, 6), target=(3, 4, 5), *, shift=(.13, -.27, .49),
             spacing=(.125, .25, .375), origin=(1., -2., .5)):
    lengths = np.asarray(shape)*spacing
    return PeriodicDualVolumeRestriction(shape, spacing, origin=origin, target_shape=target,
        target_spacing=lengths/target, target_origin=np.asarray(origin)+shift)


def dense_axis(q, axis):
    """Independent physical minimum-image interval-intersection oracle."""
    n, m = q.shape[axis], q.coarse_shape[axis]
    h, H, L = q.spacing[axis], q.coarse_spacing[axis], q.lengths[axis]
    fine = h*np.arange(n)
    coarse = np.mod(q.coarse_origin[axis]-q.origin[axis]+H*np.arange(m), L)
    d = fine[None, :]-coarse[:, None]
    out = np.zeros((m,n))
    for shift in (-L, 0., L):
        out += np.maximum(0., np.minimum(d+shift+h/2., H/2.)-
                               np.maximum(d+shift-h/2., -H/2.))
    return out/H


def dense_project(q, x):
    a,b,c = (dense_axis(q,j) for j in range(3))
    return np.einsum("ai,bj,ck,ijk...->abc...", a,b,c,x, optimize=True)


@pytest.mark.parametrize("shape,target,shift", [
    ((8,7,6),(3,4,5),(.13,-.27,.49)),
    ((9,8,7),(2,3,4),(2.3,-4.2,9.1)),
    ((5,6,7),(5,6,7),(.07,.12,-.17)),
    ((4,9,6),(4,3,4),(0.,.25,.1)),
])
def test_overlap_reference_conservation_and_bounds(shape,target,shift):
    q = operator(shape,target,shift=shift)
    x = np.random.default_rng(42).normal(size=(*shape,2,3)); before=x.copy()
    y = q(x)
    np.testing.assert_allclose(y,dense_project(q,x),atol=2e-14,rtol=2e-13)
    np.testing.assert_allclose(y.mean((0,1,2)),x.mean((0,1,2)),atol=2e-14)
    np.testing.assert_allclose(q(np.ones(shape)),1.,atol=2e-15,rtol=0.)
    assert y.min()>=x.min()-1e-14 and y.max()<=x.max()+1e-14
    assert q.coarse_cell_volume*np.prod(target)==pytest.approx(q.volume)
    for j,rows in enumerate(q.stencils):
        matrix = np.zeros((target[j],shape[j]))
        for k,(indices,weights) in enumerate(rows):
            assert np.all(weights>0.) and not weights.flags.writeable
            matrix[k,indices] = weights
        np.testing.assert_allclose(matrix,dense_axis(q,j),atol=2e-14)
        np.testing.assert_allclose(matrix.sum(1),1.,atol=2e-15,rtol=0.)
        np.testing.assert_allclose(matrix.sum(0)*shape[j]/target[j],1.,atol=2e-14,rtol=0.)
    np.testing.assert_array_equal(x,before)
    assert not np.shares_memory(x,y)
    json.dumps(q.metadata(),allow_nan=False)


@pytest.mark.parametrize("shape,target,shift,expected", [
    ((4,2,2),(2,2,2),(0.,0.,0.),[1.,2.]),
    ((4,2,2),(2,2,2),(.5,0.,0.),[.5,2.5]),
    ((4,2,2),(4,2,2),(.5,0.,0.),[.5,1.5,2.5,1.5]),
    ((4,2,2),(4,2,2),(1.,0.,0.),[1.,2.,3.,0.]),
])
def test_analytic_seam_overlap(shape,target,shift,expected):
    q=operator(shape,target,shift=shift,spacing=(1.,)*3,origin=(0.,)*3)
    x=np.broadcast_to(np.arange(4.)[:,None,None],shape)
    np.testing.assert_array_equal(q(x)[:,0,0],expected)


@pytest.mark.parametrize("factors",[(1,1,1),(2,3,2),(4,2,1)])
def test_nested_geometry_parity(factors):
    a=PeriodicBlockRestriction((8,12,8),(.125,.25,.375),origin=(1.,-2.,.5),factors=factors)
    b=PeriodicDualVolumeRestriction(a.shape,a.spacing,origin=a.origin,target_shape=a.coarse_shape,
        target_spacing=a.coarse_spacing,target_origin=a.coarse_origin)
    x=np.random.default_rng(43).normal(size=(*a.shape,5))
    np.testing.assert_allclose(a(x),b(x),atol=2e-15,rtol=1e-14)
    np.testing.assert_array_equal(a.coordinates(coarse=True),b.coordinates(coarse=True))
    assert b.is_identity == (factors==(1,1,1))


def test_identity_and_whole_period_translation():
    a=operator((4,6,8),(4,6,8),shift=(0.,)*3)
    x=np.arange(np.prod(a.shape)).reshape(a.shape)
    assert a.is_identity
    np.testing.assert_array_equal(a(x),x)
    b=operator((4,6,8),(4,6,8),shift=a.lengths)
    assert b.is_identity
    np.testing.assert_array_equal(b(x),x)
    f=x.astype(float)
    assert not np.shares_memory(a(f),f)


def test_nonnested_composition_is_not_direct_restriction():
    a=operator((8,2,2),(4,2,2),shift=(0.,)*3,spacing=(1.,)*3,origin=(0.,)*3)
    b=operator((4,2,2),(2,2,2),shift=(0.,)*3,spacing=(2.,1.,1.),origin=(0.,)*3)
    c=operator((8,2,2),(2,2,2),shift=(0.,)*3,spacing=(1.,)*3,origin=(0.,)*3)
    x=np.zeros(a.shape); x[1]=1.
    np.testing.assert_array_equal(c(x)[:,0,0],[.25,0.])
    np.testing.assert_array_equal(b(a(x))[:,0,0],[.1875,.0625])
    assert not hasattr(c,"prolong") and not hasattr(c,"residual")


def test_declared_spacing_canonicalization_is_reported():
    a=operator(); declared=np.array(a.coarse_spacing)*(1.+2e-13)
    b=PeriodicDualVolumeRestriction(a.shape,a.spacing,origin=a.origin,target_shape=a.coarse_shape,
        target_spacing=declared,target_origin=a.coarse_origin)
    assert b.metadata()["declared_target_spacing_m"]==declared.tolist()
    assert b.coarse_spacing==a.coarse_spacing


@pytest.mark.parametrize("change", [
    {"target_shape":(9,4,5)}, {"target_shape":(1,4,5)}, {"target_shape":(3.,4,5)},
    {"target_shape":(True,4,5)}, {"target_spacing":(.3,.4,.5)},
    {"target_spacing":(.1,np.nan,.2)}, {"target_origin":(0.,0.,np.inf)},
    {"origin":(1e30,0.,0.)}, {"spacing":(1e308,.25,.375)}, {"shape":(0,7,6)},
])
def test_invalid_geometry(change):
    q=operator(); kw=dict(shape=q.shape,spacing=q.spacing,origin=q.origin,target_shape=q.coarse_shape,
        target_spacing=q.coarse_spacing,target_origin=q.coarse_origin)
    with pytest.raises(ValueError):
        PeriodicDualVolumeRestriction(**{**kw,**change})


@pytest.mark.parametrize("kind",["nan","inf","complex","empty","shape","bool"])
def test_invalid_fields(kind):
    q=operator(); x=np.ones(q.shape)
    if kind=="nan": x.flat[0]=np.nan
    elif kind=="inf": x.flat[0]=np.inf
    elif kind=="complex": x=x.astype(complex)
    elif kind=="empty": x=np.empty((*q.shape,0))
    elif kind=="shape": x=x[:1]
    else: x=x.astype(bool)
    with pytest.raises(ValueError): q(x)
