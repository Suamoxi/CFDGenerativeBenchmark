"""Manufactured signed conversion budgets and periodic pressure coupling."""

import json

import numpy as np
import pytest

from cfdbenchmark.metrics.pressure_dilatation import pressure_dilatation, pressure_dilatation_statistics
from cfdbenchmark.operators.differential import periodic_divcurl


def test_analytic_weighted_conversion_and_coupling():
    p, theta, w = np.array([2., 4., 8., 1.]), np.array([-3., 2., 0., -1.]), np.array([1., 2., 3., 4.])
    expected = np.array([-6., 8., 0., -1.])
    np.testing.assert_array_equal(pressure_dilatation(p, theta), expected)
    r = pressure_dilatation_statistics(p, theta, volume_weights=w)
    a = r["mean_conversion_W_m3"]
    assert r["unit"] == "W/m^3" and r["physical_volume_m3"] == 10.
    assert a["net"] == pytest.approx(.6)
    assert a["expansion"] == pytest.approx(1.6)
    assert a["compression"] == pytest.approx(-1.)
    assert a["mean_absolute"] == pytest.approx(2.6)
    assert a["sign_split_closure_error"] == pytest.approx(0., abs=1e-14)
    assert r["integrated_conversion_W"]["net"] == pytest.approx(6.)
    assert r["integrated_conversion_W"]["compression"] == pytest.approx(-10.)
    assert r["rms_W_m3"] == pytest.approx(np.sqrt(np.average(expected**2, weights=w)))
    assert r["net_over_absolute"] == pytest.approx(.6/2.6)
    assert r["volume_fractions"] == pytest.approx(dict(expansion=.2, compression=.5, zero=.3))
    cov = np.cov(np.stack((p, theta)), aweights=w, ddof=0)
    assert r["pressure_divergence_covariance_W_m3"] == pytest.approx(cov[0, 1])
    assert r["pressure_divergence_correlation"] == pytest.approx(cov[0,1]/np.sqrt(cov[0,0]*cov[1,1]))
    assert r["mean_decomposition_closure_error_W_m3"] == pytest.approx(0., abs=1e-14)
    json.dumps(r, allow_nan=False)


@pytest.mark.parametrize("amplitude", [-2000., 0., 2000.])
def test_periodic_wave_with_known_net_conversion(amplitude):
    shape, h = (16, 5, 7), (.1, .2, .3)
    phase = 2*np.pi*np.indices(shape)[0]/shape[0]
    u = np.zeros((*shape, 3)); u[...,0] = 3.*np.sin(phase)
    p = 1e5+amplitude*np.cos(phase)
    theta = periodic_divcurl(u, h)[0]
    k_eff = np.sin(2*np.pi/shape[0])/h[0]
    r = pressure_dilatation_statistics(p, theta, volume_weights=np.full(shape, np.prod(h)))
    expected = 1.5*amplitude*k_eff
    assert r["mean_conversion_W_m3"]["net"] == pytest.approx(expected, abs=1e-9)
    assert r["pressure_divergence_covariance_W_m3"] == pytest.approx(expected, abs=1e-9)
    assert r["integrated_conversion_W"]["net"] == pytest.approx(expected*np.prod(np.asarray(shape)*h), abs=1e-9)
    assert r["mean_conversion_W_m3"]["expansion"] > 0
    assert r["mean_conversion_W_m3"]["compression"] < 0
    assert r["product_of_means_W_m3"] == pytest.approx(0., abs=1e-9)
    if amplitude == 0:
        assert r["pressure_divergence_correlation"] is None
        assert abs(r["net_over_absolute"]) < 1e-14
    else:
        assert r["pressure_divergence_correlation"] == pytest.approx(np.sign(amplitude))


@pytest.mark.parametrize("shape", [(5, 7, 9), (8, 6, 10)])
def test_periodic_summation_by_parts_and_galilean_invariance(shape):
    rng = np.random.default_rng(42)
    h = (.13, .23, .31)
    u = rng.normal(size=(*shape, 3))
    p = 1e5+500.*rng.normal(size=shape)
    theta = periodic_divcurl(u, h)[0]
    w = np.full(shape, np.prod(h))
    r = pressure_dilatation_statistics(p, theta, volume_weights=w)
    # Independent pressure gradient using the same mathematical stencil.
    grad_p = np.stack([(np.roll(p, -1, axis=j)-np.roll(p, 1, axis=j))/(2*h[j])
                       for j in range(3)], axis=-1)
    net = r["mean_conversion_W_m3"]["net"]
    assert net == pytest.approx(-np.mean(np.sum(u*grad_p, axis=-1)), abs=1e-9)
    shifted = periodic_divcurl(u+[2., -4., 8.], h)[0]
    np.testing.assert_allclose(pressure_dilatation(p, shifted), pressure_dilatation(p, theta), atol=1e-8)
    shifted_pressure = pressure_dilatation_statistics(p+2e5, theta, volume_weights=w)
    assert shifted_pressure["mean_conversion_W_m3"]["net"] == pytest.approx(net, abs=1e-9)
    assert shifted_pressure["mean_conversion_W_m3"]["mean_absolute"] > r["mean_conversion_W_m3"]["mean_absolute"]


def test_zero_dilatation_and_exact_cancellation():
    p = np.array([1., 2.]); w = np.ones(2)
    zero = pressure_dilatation_statistics(p, np.zeros(2), volume_weights=w)
    assert all(v == 0. for v in zero["mean_conversion_W_m3"].values())
    assert zero["net_over_absolute"] is None
    assert zero["pressure_divergence_correlation"] is None
    assert zero["volume_fractions"]["zero"] == 1.
    r = pressure_dilatation_statistics(p, [-2., 1.], volume_weights=w)
    assert r["mean_conversion_W_m3"]["net"] == 0.
    assert r["mean_conversion_W_m3"]["mean_absolute"] == 2.
    assert r["net_over_absolute"] == 0.
    json.dumps((zero, r), allow_nan=False)


def test_pointwise_shape_dtype_and_no_input_mutation():
    p = np.full((2,3), 4, dtype=np.int32)
    theta = np.arange(6, dtype=np.float32).reshape(2,3)-3.
    before = theta.copy()
    r = pressure_dilatation(p, theta)
    assert r.dtype == np.float64 and r.shape == p.shape
    np.testing.assert_array_equal(r, 4*before)
    np.testing.assert_array_equal(theta, before)
    np.testing.assert_array_equal(p, 4)


@pytest.mark.parametrize("kind", ["zero_p", "negative_p", "nan_p", "inf_theta", "complex_p", "complex_theta",
                                   "shape", "empty", "scalar", "overflow_product"])
def test_invalid_pressure_or_divergence_rejected(kind):
    p, theta = np.ones(4), np.ones(4)
    if kind == "zero_p": p[0] = 0.
    elif kind == "negative_p": p[0] = -1.
    elif kind == "nan_p": p[0] = np.nan
    elif kind == "inf_theta": theta[0] = np.inf
    elif kind == "complex_p": p = p.astype(complex)
    elif kind == "complex_theta": theta = theta.astype(complex)
    elif kind == "shape": theta = theta[:,None]
    elif kind == "empty": p, theta = p[:0], theta[:0]
    elif kind == "scalar": p, theta = 1., 1.
    else: p[0], theta[0] = 1e308, 2.
    with pytest.raises(ValueError):
        pressure_dilatation(p, theta)
    with pytest.raises(ValueError):
        pressure_dilatation_statistics(p, theta, volume_weights=np.ones(np.shape(p)))


@pytest.mark.parametrize("weights", [[1.,0.], [1.,-1.], [1.,np.nan], [1.,np.inf], [1.,1.,1.],
                                     [1.+0j,2.+0j], [1e-300,1e300], [1e308,1e308], None])
def test_invalid_volume_measure_rejected(weights):
    with np.errstate(over="ignore", invalid="ignore", under="ignore"):
        with pytest.raises(ValueError):
            pressure_dilatation_statistics([1.,2.], [1.,-1.], volume_weights=weights)


def test_nonrepresentable_reduction_rejected():
    with pytest.raises(ValueError):
        pressure_dilatation_statistics([1e150,1e150], [1e10,-1e10], volume_weights=[1.,1.])
    with pytest.raises(ValueError):
        pressure_dilatation_statistics([1e100,1e100], [1.,1.], volume_weights=[1e250,1e250])
