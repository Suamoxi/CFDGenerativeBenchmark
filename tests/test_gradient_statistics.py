"""Analytic compressible gradient invariants and uniform periodic budgets."""

import json

import numpy as np
import pytest

from cfdbenchmark.metrics.gradient_statistics import (
    GRADIENT_UNITS, periodic_gradient_budget, velocity_gradient_fields,
)
from cfdbenchmark.operators.differential import periodic_velocity_gradient


@pytest.mark.parametrize("a,expected", [
    (np.eye(3)*2., (6., 0., 12., 12., 0., 12., -8.)),
    (np.eye(3)*-2., (-6., 0., 12., 12., 0., 12., 8.)),
    (np.diag([3., 0., 0.]), (3., 0., 9., 9., 6., 0., 0.)),
    (np.array([[0., 4., 0.], [0., 0., 0.], [0., 0., 0.]]), (0., 16., 16., 8., 8., 0., 0.)),
    (np.array([[0., -3., 0.], [3., 0., 0.], [0., 0., 0.]]), (0., 36., 18., 0., 0., 9., 0.)),
    (np.diag([2., -2., 0.]), (0., 0., 8., 8., 8., -4., 0.)),
])
def test_analytic_compressible_invariants(a, expected):
    before = a.copy()
    r = velocity_gradient_fields(a)
    assert set(r) == set(GRADIENT_UNITS)
    names = ("divergence", "vorticity_squared", "gradient_squared", "strain_squared",
             "deviatoric_strain_squared", "Q_gradient", "R_gradient")
    np.testing.assert_allclose([r[n] for n in names], expected, atol=1e-14)
    for i, u in enumerate("uvw"):
        for j, x in enumerate("xyz"):
            assert r[f"grad_{u}_{x}"] == a[i, j]
    np.testing.assert_array_equal(a, before)


def test_random_characteristic_polynomial_and_strain():
    rng = np.random.default_rng(42)
    a = rng.normal(size=(5, 6, 7, 3, 3))
    r = velocity_gradient_fields(a)
    s = .5*(a+np.swapaxes(a, -1, -2))
    theta = np.trace(a, axis1=-2, axis2=-1)
    np.testing.assert_allclose(r["strain_squared"], np.sum(s*s, axis=(-2,-1)), atol=1e-14)
    np.testing.assert_allclose(r["Q_gradient"], .5*(theta**2-np.einsum("...ij,...ji->...", a,a)), atol=1e-14)
    for lam in (-3., 0., 1., 5.):
        expected = np.linalg.det(lam*np.eye(3)-a)
        actual = lam**3-theta*lam**2+r["Q_gradient"]*lam+r["R_gradient"]
        np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("shape", [(7,9,11), (8,10,12)])
def test_discrete_periodic_budget(shape):
    u = np.random.default_rng(42).normal(size=(*shape,3))
    r = velocity_gradient_fields(periodic_velocity_gradient(u, (.2,.3,.4)))
    b = periodic_gradient_budget(r)
    assert b["gradient_closure_error"] == pytest.approx(0., abs=1e-12)
    assert b["strain_closure_error"] == pytest.approx(0., abs=1e-12)
    assert np.mean(r["Q_gradient"]) == pytest.approx(0., abs=1e-12)
    json.dumps(b,allow_nan=False)


@pytest.mark.parametrize("a", [np.ones((3,2)), np.ones((3,3),complex), np.full((3,3),np.nan),
                               np.empty((0,3,3)), np.eye(3)*1e200])
def test_invalid_or_nonrepresentable_tensor(a):
    with pytest.raises(ValueError):
        velocity_gradient_fields(a)
