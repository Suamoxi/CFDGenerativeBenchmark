"""Explicit transport and analytic Newtonian molecular dissipation tests."""

import json
from dataclasses import replace

import numpy as np
import pytest

from cfdbenchmark.contracts import Case
from cfdbenchmark.metrics.dissipation import viscous_dissipation, viscous_dissipation_statistics
from cfdbenchmark.metrics.transport import configure_case_transport, dynamic_viscosities, sutherland_viscosity
from cfdbenchmark.operators.differential import periodic_divcurl, periodic_velocity_gradient


SUTHERLAND = dict(reference_dynamic_viscosity_Pa_s=1.716e-5, reference_temperature_K=273.15,
                  sutherland_temperature_K=110.6)


def configuration(model="constant_dynamic_viscosity", bulk=0.):
    parameters = dict(dynamic_viscosity_Pa_s=2.) if model == "constant_dynamic_viscosity" else dict(SUTHERLAND)
    return dict(case_id="test", model=model, parameters={**parameters, "bulk_viscosity_Pa_s": bulk},
                provenance="manufactured test declaration")


def test_sutherland_reference_and_independent_formula():
    t = np.array([100., 273.15, 300., 600., 1200.])
    mu = sutherland_viscosity(t, **SUTHERLAND)
    expected = 1.716e-5*(t/273.15)**1.5*(273.15+110.6)/(t+110.6)
    np.testing.assert_allclose(mu, expected, rtol=2e-15, atol=0.)
    assert mu[1] == pytest.approx(1.716e-5)
    assert np.all(np.diff(mu) > 0)


@pytest.mark.parametrize("model", ["constant_dynamic_viscosity", "sutherland_dynamic_viscosity"])
def test_transport_explicit_and_idempotent(model):
    original = Case("test", metadata={"other": "preserve"})
    config = configuration(model, bulk=.5)
    case = configure_case_transport(original, config)
    assert "transport" not in original.metadata
    assert case.metadata["other"] == "preserve"
    assert configure_case_transport(case, config) == case
    mu, zeta = dynamic_viscosities(case, temperature=np.array([273.15, 300.]))
    assert zeta == .5
    if model == "constant_dynamic_viscosity":
        assert mu == 2.
        assert dynamic_viscosities(case) == (2., .5)
    else:
        np.testing.assert_allclose(mu, sutherland_viscosity([273.15, 300.], **SUTHERLAND))
        with pytest.raises(ValueError):
            dynamic_viscosities(case)
    with pytest.raises(ValueError, match="conflicts"):
        configure_case_transport(case, configuration(model, bulk=1.))
    json.dumps(case.metadata, allow_nan=False)


@pytest.mark.parametrize("kind", ["case", "model", "missing_bulk", "extra", "negative_bulk", "negative_mu",
                                   "nan", "boolean", "no_provenance", "missing_configuration", "bad_reference",
                                   "bad_sutherland"])
def test_invalid_transport_declaration(kind):
    c = configuration()
    if kind == "case": c["case_id"] = "other"
    elif kind == "model": c["model"] = "unknown"
    elif kind == "missing_bulk": del c["parameters"]["bulk_viscosity_Pa_s"]
    elif kind == "extra": c["parameters"]["extra"] = 1.
    elif kind == "negative_bulk": c["parameters"]["bulk_viscosity_Pa_s"] = -1.
    elif kind == "negative_mu": c["parameters"]["dynamic_viscosity_Pa_s"] = -1.
    elif kind == "nan": c["parameters"]["dynamic_viscosity_Pa_s"] = np.nan
    elif kind == "boolean": c["parameters"]["dynamic_viscosity_Pa_s"] = True
    elif kind == "no_provenance": c["provenance"] = " "
    elif kind == "missing_configuration": c = None
    elif kind == "bad_reference":
        c = configuration("sutherland_dynamic_viscosity"); c["parameters"]["reference_temperature_K"] = 0.
    else:
        c = configuration("sutherland_dynamic_viscosity"); c["parameters"]["sutherland_temperature_K"] = -1.
    with pytest.raises(ValueError):
        configure_case_transport(Case("test"), c)
    with pytest.raises(ValueError):
        dynamic_viscosities(replace(Case("test"), metadata={"transport": c}))


@pytest.mark.parametrize("temperature", [[0.], [-1.], [np.nan], [np.inf], [1.+0j], [], None])
def test_invalid_temperature(temperature):
    with pytest.raises(ValueError):
        sutherland_viscosity(temperature, **SUTHERLAND)


@pytest.mark.parametrize("a,mu,zeta,expected", [
    (np.array([[0.,4.,0.],[0.,0.,0.],[0.,0.,0.]]), 2., 3., (32.,0.)),
    (np.diag([2.,-2.,0.]), 2., 3., (32.,0.)),
    (np.array([[0.,-3.,0.],[3.,0.,0.],[0.,0.,0.]]), 2., 3., (0.,0.)),
    (2.*np.eye(3), 2., 3., (0.,108.)),
    (-2.*np.eye(3), 2., 3., (0.,108.)),
    (2.*np.eye(3), 2., 0., (0.,0.)),
    (np.diag([3.,0.,0.]), 2., 0., (24.,0.)),
    (np.ones((3,3)), 0., 0., (0.,0.)),
])
def test_manufactured_tensor_rates(a, mu, zeta, expected):
    before = a.copy()
    r = viscous_dissipation(a, shear_viscosity=mu, bulk_viscosity=zeta)
    assert r["shear"] == pytest.approx(expected[0])
    assert r["bulk"] == pytest.approx(expected[1])
    assert r["total"] == pytest.approx(sum(expected))
    np.testing.assert_array_equal(a, before)


def test_variable_viscosity_stress_contraction_and_weighted_statistics():
    rng = np.random.default_rng(42)
    a = rng.normal(size=(4, 5, 6, 3, 3))
    mu = rng.uniform(.1,2.,size=a.shape[:-2]); zeta = rng.uniform(0.,1.,size=mu.shape)
    theta = np.trace(a, axis1=-2, axis2=-1)
    stress = mu[...,None,None]*(a+np.swapaxes(a,-1,-2))+(zeta-2*mu/3)[...,None,None]*theta[...,None,None]*np.eye(3)
    direct = np.sum(stress*a, axis=(-2,-1))
    local = viscous_dissipation(a, shear_viscosity=mu, bulk_viscosity=zeta)
    np.testing.assert_allclose(local["total"], direct, rtol=1e-14, atol=1e-14)
    assert all(np.all(v>=0.) for v in local.values())
    w = rng.uniform(.1,2.,size=mu.shape)
    r = viscous_dissipation_statistics(a, shear_viscosity=mu, bulk_viscosity=zeta, volume_weights=w)
    assert r["physical_volume_m3"] == pytest.approx(w.sum())
    for key, value in local.items():
        assert r["mean_dissipation_W_m3"][key] == pytest.approx(np.average(value, weights=w))
        assert r["integrated_dissipation_W"][key] == pytest.approx(np.sum(value*w))
    assert r["mean_dissipation_W_m3"]["closure_error"] == pytest.approx(0., abs=1e-13)
    assert r["rms_total_W_m3"] == pytest.approx(np.sqrt(np.average(direct**2, weights=w)))
    assert r["viscosity"]["shear"]["mean"] == pytest.approx(np.average(mu, weights=w))
    assert r["bulk_fraction"] == pytest.approx(np.sum(local["bulk"]*w)/np.sum(direct*w))
    json.dumps(r, allow_nan=False)


@pytest.mark.parametrize("shape", [(7,9,11),(8,10,12)])
def test_uniform_periodic_constant_viscosity_identity(shape):
    u = np.random.default_rng(42).normal(size=(*shape,3)); h = (.2,.3,.4)
    a = periodic_velocity_gradient(u,h)
    d,w = periodic_divcurl(u,h)
    mu,zeta = 1.8e-5,2.e-6
    r = viscous_dissipation_statistics(a,shear_viscosity=mu,bulk_viscosity=zeta,
                                       volume_weights=np.full(shape,np.prod(h)))
    expected = mu*np.mean(np.sum(w*w,axis=-1))+(4*mu/3+zeta)*np.mean(d*d)
    assert r["mean_dissipation_W_m3"]["total"] == pytest.approx(expected,rel=1e-13)


def test_zero_dissipation_undefined_fraction():
    r = viscous_dissipation_statistics(np.zeros((2,3,3)),shear_viscosity=1.,bulk_viscosity=0.,volume_weights=[1.,2.])
    assert r["bulk_fraction"] is None
    assert r["mean_dissipation_W_m3"] == dict(shear=0.,bulk=0.,total=0.,closure_error=0.)
    assert r["moments"]["total"]["skewness"] is None
    json.dumps(r,allow_nan=False)


@pytest.mark.parametrize("mu,zeta", [(-1.,0.), (1.,-1.), (np.nan,0.), (1.,np.inf), (1.+0j,0.),
                                      (True,0.), ([1.],0.), (1.,np.ones((2,1)))])
def test_invalid_viscosity(mu,zeta):
    with pytest.raises(ValueError):
        viscous_dissipation(np.ones((2,3,3)),shear_viscosity=mu,bulk_viscosity=zeta)


@pytest.mark.parametrize("weights", [[1.,0.],[1.,-1.],[1.,np.inf],[1.,np.nan],[1.],None,[1e-300,1e300]])
def test_invalid_weights(weights):
    with pytest.raises(ValueError):
        viscous_dissipation_statistics(np.ones((2,3,3)),shear_viscosity=1.,bulk_viscosity=0.,volume_weights=weights)


def test_overflow_rejected_and_small_viscosity_scaled_first():
    a = np.zeros((3,3)); a[0,1] = 1e200
    with pytest.raises(ValueError):
        viscous_dissipation(a,shear_viscosity=1.,bulk_viscosity=0.)
    r = viscous_dissipation(a,shear_viscosity=1e-200,bulk_viscosity=0.)
    assert r["total"] == pytest.approx(1e200)
