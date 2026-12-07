"""Positive filter geometry, transfer response, and manufactured identities."""

import numpy as np
import pytest

from cfdbenchmark.operators.filtering import PeriodicSpatialFilter


def dense_reference(x, spacing, width, kind):
    """Independent dense target/source weights using periodic physical intervals."""
    result = np.asarray(x, dtype=np.float64)
    for axis, (n, h) in enumerate(zip(x.shape[:3], spacing)):
        nodes = np.arange(n)*h
        length = n*h
        distance = nodes[None, :]-nodes[:, None]
        if kind == "top_hat":
            weights = np.zeros((n, n))
            for image in (-length, 0., length):
                shifted = distance+image
                hi = np.minimum(shifted+h/2, width/2)
                lo = np.maximum(shifted-h/2, -width/2)
                weights += np.maximum(hi-lo, 0.)/width
        else:
            d = (distance+length/2)%length-length/2
            weights = np.exp(-.5*(d/(width/np.sqrt(12.)))**2)
        weights[weights <= 1e-15] = 0.
        weights /= weights.sum(axis=1, keepdims=True)
        result = np.moveaxis(np.tensordot(weights, result, axes=(1, axis)), 0, axis)
    return result


@pytest.mark.parametrize("kind", ["top_hat", "gaussian"])
@pytest.mark.parametrize("ratio", [.25, 1., 1.7, 3.2, 6.])
def test_dense_reference_positive_bounds_and_conservation(kind, ratio):
    shape, spacing = (6, 7, 8), (.2, .2, .3)
    width = min(ratio*.2, min(n*h for n,h in zip(shape,spacing)))
    op = PeriodicSpatialFilter(shape, spacing, width_m=width, kind=kind)
    x = np.random.default_rng(42).normal(size=(*shape, 3, 2))
    original = x.copy()
    y = op(x)
    np.testing.assert_allclose(y, dense_reference(x,spacing,width,kind), rtol=2e-13, atol=2e-14)
    np.testing.assert_allclose(y.mean((0,1,2)), x.mean((0,1,2)), atol=2e-14)
    np.testing.assert_allclose(op(np.ones(shape)), 1., atol=3e-15)
    assert np.all(y.min((0,1,2)) >= x.min((0,1,2))-1e-14)
    assert np.all(y.max((0,1,2)) <= x.max((0,1,2))+1e-14)
    assert all(not w.flags.writeable and np.all(w >= 0.) and np.isclose(w.sum(),1.) for w in op.axis_weights)
    np.testing.assert_array_equal(x, original)
    assert not np.shares_memory(x,y)


@pytest.mark.parametrize("width", [.05, .2])
def test_top_hat_identity_at_or_below_one_cell(width):
    op = PeriodicSpatialFilter((6,7,8),(.2,)*3,width_m=width)
    x = np.arange(6*7*8, dtype=np.int32).reshape(6,7,8)
    y = op(x)
    np.testing.assert_array_equal(y,x)
    assert y.dtype == np.float64 and not np.shares_memory(x,y)


@pytest.mark.parametrize("n", [5,6])
def test_full_domain_top_hat_has_uniform_weights(n):
    op = PeriodicSpatialFilter((n,)*3,(.25,)*3,width_m=n*.25)
    x = np.random.default_rng(42).normal(size=(n,)*3)
    np.testing.assert_allclose(op(x), x.mean(), atol=2e-15)
    for w in op.axis_weights:
        np.testing.assert_allclose(w, np.full(n,1./n), atol=1e-15)


def test_two_cell_top_hat_fourier_response():
    n = 16
    h = .2
    op = PeriodicSpatialFilter((n,)*3,(h,)*3,width_m=2*h)
    expected = np.zeros(n); expected[[0,1,-1]] = [.5,.25,.25]
    np.testing.assert_allclose(op.axis_weights[0],expected,atol=1e-15)
    for mode in (1,3,n//2):
        phase = 2*np.pi*mode*np.indices((n,)*3)[0]/n
        x = np.cos(phase)
        gain = .5+.5*np.cos(2*np.pi*mode/n)
        np.testing.assert_allclose(op(x),gain*x,atol=2e-14)


@pytest.mark.parametrize("kind", ["top_hat","gaussian"])
def test_commutes_with_translation_and_centered_derivative(kind):
    shape, spacing = (8,9,10), (.2,.3,.4)
    op = PeriodicSpatialFilter(shape,spacing,width_m=.73,kind=kind)
    rng = np.random.default_rng(18)
    x, y = rng.normal(size=(2,*shape))
    np.testing.assert_allclose(op(2*x-3*y),2*op(x)-3*op(y),atol=1e-14)
    for j,h in enumerate(spacing):
        def derivative(a):
            return (np.roll(a,-1,j)-np.roll(a,1,j))/(2*h)
        np.testing.assert_allclose(op(np.roll(x,2,j)),np.roll(op(x),2,j),atol=1e-14)
        np.testing.assert_allclose(op(derivative(x)),derivative(op(x)),atol=1e-14)


@pytest.mark.parametrize("kind", ["top_hat","gaussian"])
def test_positive_favre_stress_and_conservative_mean(kind):
    shape = (6,7,8)
    rng = np.random.default_rng(42)
    rho = rng.uniform(.5,2.,size=shape)
    u = rng.normal(size=(*shape,3))
    op = PeriodicSpatialFilter(shape,(.2,)*3,width_m=.6,kind=kind)
    r, m = op(rho), op(rho[...,None]*u)
    second = op(rho[...,None,None]*u[..., :,None]*u[...,None,:])
    stress = second-m[..., :,None]*m[...,None,:]/r[...,None,None]
    assert np.min(r)>0.
    assert np.linalg.eigvalsh(stress).min() >= -1e-13
    np.testing.assert_allclose(m.mean((0,1,2)), (rho[...,None]*u).mean((0,1,2)),atol=1e-14)


@pytest.mark.parametrize("shape,spacing,width,kind", [
    ((1,4,4),(1.,)*3,1.,"top_hat"), ((True,4,4),(1.,)*3,1.,"top_hat"),
    ((4.,4,4),(1.,)*3,1.,"top_hat"), ((4,4),(1.,)*3,1.,"top_hat"),
    ((4,)*3,(1.,1.),1.,"top_hat"), ((4,)*3,(1.,0.,1.),1.,"top_hat"),
    ((4,)*3,(1.,np.nan,1.),1.,"top_hat"), ((4,)*3,(1.,)*3,0.,"top_hat"),
    ((4,)*3,(1.,)*3,5.,"top_hat"), ((4,)*3,(1.,)*3,np.inf,"gaussian"),
    ((4,)*3,(1.,)*3,True,"gaussian"), ((4,)*3,(1.,)*3,1.,"spectral"),
])
def test_invalid_geometry_or_width(shape,spacing,width,kind):
    with pytest.raises(ValueError):
        PeriodicSpatialFilter(shape,spacing,width_m=width,kind=kind)


@pytest.mark.parametrize("field", [np.ones((4,4)),np.ones((4,4,5)),np.ones((4,4,4),complex),
                                   np.full((4,4,4),np.nan),np.full((4,4,4),np.inf),np.empty((4,4,4,0))])
def test_invalid_field(field):
    with pytest.raises(ValueError):
        PeriodicSpatialFilter((4,)*3,(1.,)*3,width_m=2.)(field)
