"""Manufactured local Favre covariance, Galilean invariance and energy closure."""

import json

import numpy as np
import pytest

from cfdbenchmark.metrics.filtered_favre import filtered_favre_moments, _kinematic_report
from cfdbenchmark.operators.filtering import PeriodicSpatialFilter


@pytest.mark.parametrize("kind", ["top_hat", "gaussian"])
@pytest.mark.parametrize("shape", [(5, 6, 7), (8, 8, 8)])
def test_direct_raw_second_moments_and_kinetic_partition(kind, shape):
    rng = np.random.default_rng(42)
    rho = rng.uniform(.5, 3., size=shape)
    u = rng.normal(size=(*shape, 3))+[1., -2., 4.]
    m = rho[..., None]*u
    g = PeriodicSpatialFilter(shape, (.2, .3, .4), width_m=.83, kind=kind)
    before = m.copy()
    r = filtered_favre_moments(rho, m, g)
    rb, mb = g(rho), g(m)
    uf = mb/rb[..., None]
    second = g(m[..., :, None]*u[..., None, :])
    direct = second-rb[..., None, None]*uf[..., :, None]*uf[..., None, :]
    np.testing.assert_array_equal(r["rho_bar"], rb)
    np.testing.assert_array_equal(r["momentum_bar"], mb)
    np.testing.assert_allclose(r["velocity_favre"], uf)
    np.testing.assert_allclose(r["velocity_bar"], g(u), atol=2e-14)
    np.testing.assert_allclose(r["density_velocity_covariance"], mb-rb[..., None]*g(u), atol=2e-14)
    np.testing.assert_allclose(r["tau"], direct, atol=6e-14, rtol=2e-13)
    np.testing.assert_array_equal(r["tau"], np.swapaxes(r["tau"], -1, -2))
    assert np.linalg.eigvalsh(r["tau"]).min() >= -1e-13
    np.testing.assert_allclose(r["kinetic_sgs"], .5*np.trace(direct, axis1=-2, axis2=-1), atol=8e-14)
    np.testing.assert_allclose(r["kinetic_filtered"], r["kinetic_resolved"]+r["kinetic_sgs"], atol=8e-14)
    np.testing.assert_allclose(r["shifted_kinetic_closure_error"], 0., atol=3e-14)
    np.testing.assert_allclose(rb.mean(), rho.mean(), atol=1e-14)
    np.testing.assert_allclose(mb.mean((0,1,2)), m.mean((0,1,2)), atol=1e-14)
    np.testing.assert_array_equal(m, before)


def test_exact_two_state_density_weighted_covariance():
    shape = (4,)*3
    rho = 1.+2.*(np.indices(shape)[0]%2)
    u = np.zeros((*shape, 3)); u[...,0] = rho
    g = PeriodicSpatialFilter(shape, (.25,)*3, width_m=1.)
    r = filtered_favre_moments(rho, rho[...,None]*u, g)
    np.testing.assert_array_equal(r["rho_bar"], 2.)
    np.testing.assert_array_equal(r["momentum_bar"][...,0], 5.)
    np.testing.assert_array_equal(r["velocity_favre"][...,0], 2.5)
    np.testing.assert_array_equal(r["velocity_bar"][...,0], 2.)
    np.testing.assert_array_equal(r["density_velocity_covariance"][...,0], 1.)
    np.testing.assert_array_equal(r["tau"][...,0,0], 1.5)
    np.testing.assert_array_equal(r["kinetic_filtered"], 7.)
    np.testing.assert_array_equal(r["kinetic_resolved"], 6.25)
    np.testing.assert_array_equal(r["kinetic_sgs"], .75)
    q = _kinematic_report(r, g)
    assert q["physical_volume_m3"] == 1.
    assert q["mean_kinetic_energy_J_m3"] == dict(filtered=7., resolved=6.25, sgs=.75)
    assert q["integrated_kinetic_energy_J"] == q["mean_kinetic_energy_J_m3"]
    assert q["minimum_stress_eigenvalue_Pa"] == 0.
    assert q["raw_negative_eigenvalue_fraction"] == 0.
    json.dumps(q, allow_nan=False)


@pytest.mark.parametrize("kind", ["top_hat", "gaussian"])
def test_galilean_invariance_of_centered_covariance(kind):
    # Dyadic rho and velocities make the large uniform shift representable.
    rng = np.random.default_rng(42)
    shape = (6,7,8)
    rho = rng.integers(1,5,size=shape)*.5
    u = rng.integers(-16,17,size=(*shape,3))*.125
    g = PeriodicSpatialFilter(shape,(.2,)*3,width_m=.7,kind=kind)
    base = filtered_favre_moments(rho,rho[...,None]*u,g)
    shift = np.array([2.**24,-2.**23,2.**22])
    shifted = filtered_favre_moments(rho,rho[...,None]*(u+shift),g)
    for key in ("tau", "kinetic_sgs", "density_velocity_covariance", "shifted_kinetic_closure_error"):
        np.testing.assert_array_equal(base[key], shifted[key])
    np.testing.assert_allclose(shifted["velocity_favre"],base["velocity_favre"]+shift,rtol=0,atol=2e-8)
    assert np.max(np.abs(shifted["shifted_kinetic_closure_error"])) < 2e-14


@pytest.mark.parametrize("kind", ["top_hat", "gaussian"])
def test_uniform_velocity_variable_density_zero_stress(kind):
    shape = (6,7,8)
    rho = np.random.default_rng(42).integers(1,5,size=shape)*.25
    u = np.array([2.,-3.,5.])
    g = PeriodicSpatialFilter(shape,(.2,)*3,width_m=.6,kind=kind)
    r = filtered_favre_moments(rho,rho[...,None]*u,g)
    for name in ("tau","kinetic_sgs","density_velocity_covariance","shifted_kinetic_closure_error"):
        np.testing.assert_array_equal(r[name],0.)


def test_identity_filter_has_no_subfilter_energy():
    rng = np.random.default_rng(3)
    shape = (5,6,7)
    rho = rng.uniform(.5,2.,size=shape)
    m = rng.normal(size=(*shape,3))
    g = PeriodicSpatialFilter(shape,(.2,)*3,width_m=.2)
    r = filtered_favre_moments(rho,m,g)
    np.testing.assert_array_equal(r["rho_bar"],rho)
    np.testing.assert_array_equal(r["momentum_bar"],m)
    for key in ("tau", "kinetic_sgs", "density_velocity_covariance", "kinetic_closure_error",
                "shifted_kinetic_closure_error"):
        np.testing.assert_array_equal(r[key],0.)


@pytest.mark.parametrize("kind", ["top_hat", "gaussian"])
def test_positive_stress_is_local_favre_covariance(kind):
    rng = np.random.default_rng(5)
    shape = (4,5,6)
    rho = rng.uniform(.3,2.,size=shape)
    u = rng.normal(size=(*shape,3))
    g = PeriodicSpatialFilter(shape,(.3,)*3,width_m=.91,kind=kind)
    r = filtered_favre_moments(rho,rho[...,None]*u,g)
    # Independent explicitly centered local covariance at selected output nodes.
    for node in [(0,0,0),(1,3,5),(3,4,0)]:
        indices = np.indices(shape)
        w = np.ones(shape)
        for axis in range(3):
            w *= g.axis_weights[axis][(node[axis]-indices[axis])%shape[axis]]
        dv = u-r["velocity_favre"][node]
        expected = np.einsum("xyz,xyzi,xyzj->ij",w*rho,dv,dv)
        np.testing.assert_allclose(r["tau"][node],expected,atol=5e-15)


@pytest.mark.parametrize("kind", ["density_shape","momentum_shape","complex_density","complex_momentum",
                                   "nan_density","inf_momentum","zero_density","negative_density",
                                   "nonrepresentable_velocity","overflow_second_moment","bad_operator"])
def test_invalid_inputs_are_not_repaired(kind):
    shape = (4,)*3
    rho = np.ones(shape); m = np.ones((*shape,3))
    g = PeriodicSpatialFilter(shape,(.25,)*3,width_m=.5)
    if kind == "density_shape": rho = rho[...,None]
    elif kind == "momentum_shape": m = m[...,:2]
    elif kind == "complex_density": rho = rho.astype(complex)
    elif kind == "complex_momentum": m = m.astype(complex)
    elif kind == "nan_density": rho.flat[0] = np.nan
    elif kind == "inf_momentum": m.flat[0] = np.inf
    elif kind == "zero_density": rho.flat[0] = 0.
    elif kind == "negative_density": rho.flat[0] = -1.
    elif kind == "nonrepresentable_velocity": rho.flat[0] = 1e-300; m.flat[0] = 1e300
    elif kind == "overflow_second_moment": m.flat[0] = 1e200
    else: g = lambda x: x
    with pytest.raises(ValueError):
        filtered_favre_moments(rho,m,g)


def test_roundoff_negativity_is_reported_not_clipped():
    shape = (3,)*3
    g = PeriodicSpatialFilter(shape,(.2,)*3,width_m=.4)
    fields = filtered_favre_moments(np.ones(shape),np.zeros((*shape,3)),g)
    # Manufactured diagnostic input to check that the reporting path preserves signs.
    fields["tau"][0,0,0,0,0] = -1e-15
    fields["kinetic_sgs"][0,0,0] = -5e-16
    q = _kinematic_report(fields,g)
    assert q["minimum_stress_eigenvalue_Pa"] == -1e-15
    assert q["raw_negative_eigenvalue_fraction"] == 1/27
    assert q["raw_negative_sgs_energy_fraction"] == 1/27
    assert q["mean_kinetic_energy_J_m3"]["sgs"] < 0.
