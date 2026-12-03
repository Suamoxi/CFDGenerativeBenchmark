"""Manufactured velocity gradients and kinematic identities."""

import numpy as np
import pytest

from cfdbenchmark.operators.differential import (
    gradient_divcurl, periodic_divcurl, periodic_velocity_gradient, strain_rate,
)


def wave(shape, spacing, modes, amplitude):
    x = np.indices(shape, dtype=float)
    phase = 2*np.pi*np.einsum("i,ijkl->jkl", np.asarray(modes)/shape, x)
    k = 2*np.pi*np.asarray(modes)/(np.asarray(shape)*spacing)
    effective_k = np.sin(k*spacing)/spacing
    u = np.sin(phase)[..., None]*np.asarray(amplitude)
    exact = np.cos(phase)[..., None, None]*np.outer(amplitude, k)
    discrete = np.cos(phase)[..., None, None]*np.outer(amplitude, effective_k)
    return u, exact, discrete


@pytest.mark.parametrize("shape,spacing", [((8, 8, 8), (.2,)*3), ((9, 10, 11), (.2, .4, .3))])
def test_all_nine_derivatives_of_oblique_waves(shape, spacing):
    u, _, expected = wave(shape, spacing, (1, -2, 1), (2., -3., .7))
    v, _, second = wave(shape, spacing, (2, 1, -2), (-.4, .6, 1.5))
    original = u+v+[4., -8., 2.]
    before = original.copy()
    gradient = periodic_velocity_gradient(original, spacing)
    assert gradient.shape == (*shape, 3, 3)
    assert gradient.dtype == np.float64
    np.testing.assert_allclose(gradient, expected+second, rtol=1e-13, atol=1e-13)
    np.testing.assert_array_equal(original, before)


@pytest.mark.parametrize("shape,spacing", [((8, 8, 8), (.2,)*3), ((5, 6, 7), (.1, .2, .3))])
def test_gradient_divcurl_matches_legacy_bitwise(shape, spacing):
    u = np.random.default_rng(42).normal(size=(*shape, 3))
    gradient = periodic_velocity_gradient(u, spacing)
    div, curl = gradient_divcurl(gradient)
    expected_div, expected_curl = periodic_divcurl(u, spacing)
    np.testing.assert_array_equal(div, expected_div)
    np.testing.assert_array_equal(curl, expected_curl)


def test_second_order_convergence_for_full_tensor():
    errors = []
    for n in (16, 32, 64):
        shape, spacing = (n,)*3, (1/n,)*3
        u, exact, _ = wave(shape, spacing, (1, -1, 1), (2., -3., .7))
        gradient = periodic_velocity_gradient(u, spacing)
        errors.append(np.sqrt(np.mean((gradient-exact)**2)))
    for coarse, fine in zip(errors, errors[1:]):
        assert coarse/fine == pytest.approx(4., rel=.01)


def test_constant_and_galilean_invariance():
    shape, spacing = (5, 6, 7), (.2, .4, .3)
    u = np.ones((*shape, 3), dtype=np.float32)*[1.2, -4.3, 7.]
    np.testing.assert_array_equal(periodic_velocity_gradient(u, spacing), 0.)
    v = np.random.default_rng(3).normal(size=u.shape)
    np.testing.assert_allclose(periodic_velocity_gradient(v+[12., -3., 20.], spacing),
                               periodic_velocity_gradient(v, spacing), atol=1e-13)


def test_nyquist_blindness_is_preserved():
    indices = np.indices((8, 6, 10))
    u = np.moveaxis((-1.)**indices, 0, -1)
    np.testing.assert_array_equal(periodic_velocity_gradient(u, (.2, .4, .3)), 0.)


def test_linear_field_interior_and_periodic_wrap():
    shape, spacing = (5, 6, 7), (.2, .4, .3)
    x = np.moveaxis(np.indices(shape), 0, -1)*spacing
    matrix = np.arange(1., 10.).reshape(3, 3)
    u = np.einsum("ij,...j->...i", matrix, x)
    a = periodic_velocity_gradient(u, spacing)
    np.testing.assert_allclose(a[1:-1, 1:-1, 1:-1], np.broadcast_to(matrix, (3, 4, 5, 3, 3)))
    # The affine field is not periodic: do not hide the resulting wrap jump.
    np.testing.assert_allclose(a[0, 2, 2, :, 0], (2-shape[0])*matrix[:, 0]/2)


def test_symmetric_deviatoric_and_rotation_algebra():
    a = np.array([[3., 2., -1.], [4., -2., 6.], [5., 8., 1.]])
    before = a.copy()
    d, w = gradient_divcurl(a)
    s = strain_rate(a)
    sd = strain_rate(a, deviatoric=True)
    rotation = .5*(a-a.T)
    assert d == 2.
    np.testing.assert_array_equal(w, [2., -6., 2.])
    np.testing.assert_array_equal(s, .5*(a+a.T))
    np.testing.assert_allclose(sd, s-2*np.eye(3)/3)
    np.testing.assert_allclose(np.trace(sd), 0., atol=1e-14)
    np.testing.assert_allclose(a, sd+rotation+d*np.eye(3)/3)
    assert np.sum(s*rotation) == pytest.approx(0., abs=1e-14)
    assert np.sum(rotation**2) == pytest.approx(.5*np.dot(w,w))
    np.testing.assert_array_equal(a, before)


@pytest.mark.parametrize("value", [-4., 0., 4.])
def test_pure_isotropic_dilatation_has_zero_deviatoric_strain(value):
    a = value*np.eye(3)
    div, curl = gradient_divcurl(a)
    assert div == 3*value
    np.testing.assert_array_equal(curl, 0.)
    np.testing.assert_array_equal(strain_rate(a, deviatoric=True), 0.)


def test_rigid_rotation_and_simple_shear():
    rotation = np.array([[0., -3., 0.], [3., 0., 0.], [0., 0., 0.]])
    np.testing.assert_array_equal(strain_rate(rotation), 0.)
    d, w = gradient_divcurl(rotation)
    assert d == 0.
    np.testing.assert_array_equal(w, [0., 0., 6.])
    shear = np.zeros((3, 3)); shear[0, 1] = 4.
    d, w = gradient_divcurl(shear)
    assert d == 0.
    np.testing.assert_array_equal(w, [0., 0., -4.])
    assert 2*np.sum(strain_rate(shear, deviatoric=True)**2) == 16.


@pytest.mark.parametrize("shape", [(7, 9, 11), (8, 10, 12)])
def test_periodic_discrete_integral_identities(shape):
    u = np.random.default_rng(42).normal(size=(*shape, 3))
    a = periodic_velocity_gradient(u, (.2, .4, .3))
    d, w = gradient_divcurl(a)
    s = strain_rate(a, deviatoric=True)
    theta2 = np.mean(d*d)
    omega2 = np.mean(np.sum(w*w, axis=-1))
    grad2 = np.mean(np.sum(a*a, axis=(-2, -1)))
    assert grad2 == pytest.approx(theta2+omega2, rel=1e-13)
    assert 2*np.mean(np.sum(s*s, axis=(-2,-1))) == pytest.approx(omega2+4*theta2/3, rel=1e-13)
    np.testing.assert_allclose(a.mean(axis=(0, 1, 2)), 0., atol=1e-14)
    np.testing.assert_allclose(np.trace(s, axis1=-2, axis2=-1), 0., atol=1e-14)


@pytest.mark.parametrize("kind", ["complex", "nonfinite", "shape", "size", "zero_spacing", "nan_spacing",
                                   "spacing_length", "overflow_spacing", "overflow_derivative"])
def test_invalid_velocity_or_spacing(kind):
    u, h = np.ones((4, 4, 4, 3)), (1.,)*3
    if kind == "complex": u = u.astype(complex)
    elif kind == "nonfinite": u.flat[0] = np.nan
    elif kind == "shape": u = u[..., :2]
    elif kind == "size": u = u[:2]
    elif kind == "zero_spacing": h = (1., 0., 1.)
    elif kind == "nan_spacing": h = (1., np.nan, 1.)
    elif kind == "spacing_length": h = (1., 1.)
    elif kind == "overflow_spacing": h = (1., 1e308, 1.)
    else:
        u[0, ..., 0] = 1e308
        u[2, ..., 0] = -1e308
    with pytest.raises(ValueError):
        periodic_velocity_gradient(u, h)


@pytest.mark.parametrize("a", [np.ones((3, 2)), np.empty((0, 3, 3)), np.ones((3, 3), complex),
                               np.full((3, 3), np.inf)])
def test_invalid_gradient_rejected(a):
    for fn in (gradient_divcurl, strain_rate):
        with pytest.raises(ValueError):
            fn(a)


def test_nonrepresentable_contractions_are_rejected():
    with pytest.raises(ValueError, match="nonfinite gradient-derived"):
        gradient_divcurl(np.eye(3)*1e308)
    with pytest.raises(ValueError, match="nonfinite strain"):
        strain_rate(np.eye(3)*1e308, deviatoric=True)
    with pytest.raises(ValueError, match="boolean"):
        strain_rate(np.eye(3), deviatoric=1)
    # Symmetrizing a large but representable off-diagonal entry need not overflow.
    a = np.zeros((3, 3)); a[0, 1] = a[1, 0] = 1e308
    np.testing.assert_array_equal(strain_rate(a), a)
