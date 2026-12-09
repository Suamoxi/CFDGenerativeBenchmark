"""Manufactured SGS work, pressure conversion and signed power budgets."""

import json

import numpy as np
import pytest

from cfdbenchmark.metrics.filtered_favre import filtered_favre_moments
from cfdbenchmark.metrics.sgs_transfer import (
    FAMILIES, TRANSFER_UNITS, baropycnal_work, deformation_work,
    filtered_transfer_fields, signed_rate_statistics,
)
from cfdbenchmark.operators.filtering import PeriodicSpatialFilter


@pytest.mark.parametrize("tau,a,expected", [
    (np.diag([3., 2., 1.]), np.diag([4., 0., 0.]), (-12., -4., -8.)),
    (np.diag([3., 2., 1.]), -2.*np.eye(3), (12., 0., 12.)),
    (np.diag([3., 2., 1.]), 2.*np.eye(3), (-12., 0., -12.)),
    (np.eye(3)*2., np.diag([3., -3., 0.]), (0., 0., 0.)),
    (np.array([[3., 2., 0.], [2., 3., 0.], [0., 0., 1.]]),
     np.array([[0., 4., 0.], [0., 0., 0.], [0., 0., 0.]]), (-8., -8., 0.)),
    (np.array([[3., 2., 0.], [2., 3., 0.], [0., 0., 1.]]),
     np.array([[0., -4., 0.], [4., 0., 0.], [0., 0., 0.]]), (0., 0., 0.)),
    (np.diag([-1., 0., 0.]), np.diag([3., 0., 0.]), (3., 2., 1.)),
])
def test_analytic_deformation_and_raw_stress(tau, a, expected):
    before = tau.copy(), a.copy()
    r = deformation_work(tau, a)
    np.testing.assert_allclose([r[k] for k in ("pi", "pi_deviatoric", "pi_dilatational")], expected, atol=1e-14)
    assert r["pi_closure_error"] == pytest.approx(0., abs=1e-14)
    np.testing.assert_array_equal(tau, before[0])
    np.testing.assert_array_equal(a, before[1])


def test_random_tensor_split_independent_of_rotation():
    rng = np.random.default_rng(42)
    m, a = rng.normal(size=(2, 4, 5, 3, 3)), rng.normal(size=(2, 4, 5, 3, 3))
    tau = m @ np.swapaxes(m, -1, -2)
    trace = np.trace(tau, axis1=-2, axis2=-1)
    theta = np.trace(a, axis1=-2, axis2=-1)
    td = tau-trace[...,None,None]*np.eye(3)/3.
    sd = .5*(a+np.swapaxes(a,-1,-2))-theta[...,None,None]*np.eye(3)/3.
    r = deformation_work(tau,a)
    np.testing.assert_allclose(r["pi_deviatoric"], -np.sum(td*sd,axis=(-1,-2)), atol=3e-14)
    np.testing.assert_allclose(r["pi_dilatational"], -trace*theta/3., atol=3e-14)
    np.testing.assert_allclose(r["pi"], -np.sum(tau*a,axis=(-1,-2)), atol=3e-14)
    np.testing.assert_allclose(r["pi_closure_error"], 0., atol=3e-14)


def test_baropycnal_analytic_and_sign():
    rho = np.array([2., 4.])
    b = np.array([[1.,2.,3.],[-1.,2.,0.]])
    grad = np.array([[4.,-2.,2.],[8.,1.,0.]])
    np.testing.assert_array_equal(baropycnal_work(rho,b,grad), [3.,-1.5])


def manufactured_wave():
    g = PeriodicSpatialFilter((8,5,6), (.25,.4,.5), width_m=.6)
    x = 2*np.pi*np.indices(g.shape)[0]/g.shape[0]
    u = np.zeros((*g.shape,3)); u[...,0] = np.sin(x)
    p = 100.+4*np.cos(x)
    m = dict(rho_bar=np.full(g.shape,2.), velocity_favre=u, velocity_bar=.5*u,
             density_velocity_covariance=u.copy(), tau=np.broadcast_to(np.diag([3.,2.,1.]),(*g.shape,3,3)),
             pressure_bar=p, pressure_resolved=np.full(g.shape,1e6))
    return g,x,m


def test_discrete_wave_and_periodic_pressure_identity():
    g,x,m = manufactured_wave()
    r = filtered_transfer_fields(m,g)
    f = r["fields"]
    k = np.sin(2*np.pi/g.shape[0])/g.spacing[0]
    np.testing.assert_allclose(f["pi"], -3*k*np.cos(x), atol=1e-14)
    np.testing.assert_allclose(f["pi_deviatoric"], -k*np.cos(x), atol=1e-14)
    np.testing.assert_allclose(f["pi_dilatational"], -2*k*np.cos(x), atol=1e-14)
    np.testing.assert_allclose(f["lambda"], -2*k*np.sin(x)**2, atol=3e-14)
    np.testing.assert_allclose(f["pi_plus_lambda"], f["pi"]+f["lambda"])
    np.testing.assert_allclose(f["pressure_dilatation_resolved"], m["pressure_bar"]*.5*k*np.cos(x), atol=1e-12)
    np.testing.assert_allclose(f["pressure_dilatation_favre"], m["pressure_bar"]*k*np.cos(x), atol=1e-12)
    assert f["lambda"].mean() == pytest.approx(-k)
    assert np.mean(f["pressure_dilatation_favre"]-f["pressure_dilatation_resolved"]+f["lambda"]) == pytest.approx(0.,abs=1e-13)
    assert r["availability"]["filtered_fine_pressure_conversion"]["status"] == "unavailable"
    assert r["availability"]["subfilter_pressure_conversion"]["status"] == "unavailable"


def fields(kind, width=.6, shift=0., constant_density=False):
    g = PeriodicSpatialFilter((7,8,9), (.2,.25,.3), width_m=width, kind=kind)
    rng = np.random.default_rng(42)
    rho = np.ones(g.shape) if constant_density else rng.uniform(.5,2.,size=g.shape)
    m = rho[...,None]*(rng.normal(size=(*g.shape,3))+shift)
    u = m/rho[...,None]
    p = 100000.+rng.normal(size=g.shape)*200.
    moments = filtered_favre_moments(rho,m,g)
    moments.update(pressure_fine=p,pressure_bar=g(p),pressure_resolved=np.full(g.shape,np.nan))
    return g,u,moments


def derivative(q,j,g):
    # Independent indexed FD2, not the production derivative helper.
    i = np.arange(g.shape[j])
    return (np.take(q,(i+1)%len(i),axis=j)-np.take(q,(i-1)%len(i),axis=j))/(2*g.spacing[j])


@pytest.mark.parametrize("kind", ["top_hat","gaussian"])
def test_actual_filtered_moments_against_direct_rates(kind):
    g,u,m = fields(kind)
    r = filtered_transfer_fields(m,g,fine_velocity=u)
    f = r["fields"]
    assert set(f) == set(TRANSFER_UNITS)
    assert all(v["status"] == "ok" for v in r["availability"].values())
    a = np.stack([np.stack([derivative(m["velocity_favre"][...,i],j,g) for j in range(3)],axis=-1)
                  for i in range(3)],axis=-2)
    np.testing.assert_allclose(f["pi"], -np.sum(m["tau"]*a,axis=(-1,-2)), atol=1e-13)
    lam = sum(derivative(m["pressure_bar"],j,g)*m["density_velocity_covariance"][...,j]/m["rho_bar"] for j in range(3))
    np.testing.assert_allclose(f["lambda"], lam, atol=1e-12)
    resolved = m["pressure_bar"]*sum(derivative(m["velocity_bar"][...,j],j,g) for j in range(3))
    fine = m["pressure_fine"]*sum(derivative(u[...,j],j,g) for j in range(3))
    np.testing.assert_allclose(f["pressure_dilatation_resolved"], resolved, atol=1e-10)
    np.testing.assert_allclose(f["pressure_dilatation_filtered_fine"], g(fine), atol=1e-10)
    np.testing.assert_allclose(f["pressure_dilatation_subfilter"], g(fine)-resolved, atol=1e-10)
    assert np.mean(f["pressure_dilatation_filtered_fine"]) == pytest.approx(np.mean(fine),abs=1e-10)
    assert np.mean(f["pressure_dilatation_favre"]-resolved+lam) == pytest.approx(0.,abs=1e-10)


@pytest.mark.parametrize("kind", ["top_hat","gaussian"])
def test_galilean_invariance_and_constant_density(kind):
    g,u,m = fields(kind)
    _,v,n = fields(kind,shift=1e5)
    a = filtered_transfer_fields(m,g,fine_velocity=u)["fields"]
    b = filtered_transfer_fields(n,g,fine_velocity=v)["fields"]
    for key in a:
        np.testing.assert_allclose(a[key],b[key],rtol=1e-7,atol=2e-4 if "pressure_dilatation" in key else 1e-7)
    g,u,m = fields(kind,constant_density=True)
    c = filtered_transfer_fields(m,g,fine_velocity=u)["fields"]
    np.testing.assert_allclose(c["lambda"],0.,atol=1e-10)


def test_identity_filter_exact_zero_transfer():
    g,u,m = fields("top_hat",width=.1)
    f = filtered_transfer_fields(m,g,fine_velocity=u)["fields"]
    for key in ("pi","pi_deviatoric","pi_dilatational","lambda","pi_plus_lambda","pressure_dilatation_subfilter"):
        np.testing.assert_array_equal(f[key],0.)
    np.testing.assert_array_equal(f["pressure_dilatation_resolved"],f["pressure_dilatation_filtered_fine"])


def test_full_domain_top_hat_zero_transfer_nonzero_stress():
    g = PeriodicSpatialFilter((6,)*3,(.25,)*3,width_m=1.5)
    rng = np.random.default_rng(42)
    rho = rng.uniform(.5,2.,size=g.shape); m = rng.normal(size=(*g.shape,3))
    p = 1e5+rng.normal(size=g.shape)*100.
    moments = filtered_favre_moments(rho,m,g)
    moments.update(pressure_fine=p,pressure_bar=g(p))
    assert moments["kinetic_sgs"].mean()>0.
    r = filtered_transfer_fields(moments,g,fine_velocity=m/rho[...,None])["fields"]
    for key in ("pi","lambda","pi_plus_lambda","pressure_dilatation_resolved"):
        np.testing.assert_allclose(r[key],0.,atol=1e-9)


@pytest.mark.parametrize("bad", ["missing_pressure","negative_pressure","nan_pressure","missing_stress","negative_density","missing_fine_pressure"])
def test_independent_availability(bad):
    g,u,m = fields("top_hat")
    if bad == "missing_pressure": del m["pressure_bar"]
    elif bad == "negative_pressure": m["pressure_bar"][0,0,0] = -1.
    elif bad == "nan_pressure": m["pressure_bar"][0,0,0] = np.nan
    elif bad == "missing_stress": del m["tau"]
    elif bad == "negative_density": m["rho_bar"][0,0,0] = -1.
    else: del m["pressure_fine"]
    r = filtered_transfer_fields(m,g,fine_velocity=u)
    a = r["availability"]
    assert a["deformation"]["status"] == ("unavailable" if bad=="missing_stress" else "ok")
    pressure_bad = bad in ("missing_pressure","negative_pressure","nan_pressure")
    assert a["baropycnal"]["status"] == ("unavailable" if pressure_bad or bad=="negative_density" else "ok")
    assert a["resolved_pressure_conversion"]["status"] == ("unavailable" if pressure_bad else "ok")
    assert a["favre_pressure_conversion"]["status"] == a["resolved_pressure_conversion"]["status"]
    assert a["filtered_fine_pressure_conversion"]["status"] == ("unavailable" if bad=="missing_fine_pressure" else "ok")
    assert a["subfilter_pressure_conversion"]["status"] == ("unavailable" if pressure_bad or bad=="missing_fine_pressure" else "ok")
    for family,names in FAMILIES.items():
        assert all((name in r["fields"]) == (a[family]["status"]=="ok") for name in names)
    json.dumps(a,allow_nan=False)


@pytest.mark.parametrize("kind", ["asymmetric","bad_shape","nan","complex","overflow"])
def test_invalid_deformation(kind):
    tau,a = np.eye(3),np.eye(3)
    if kind == "asymmetric": tau[0,1] = 1.
    elif kind == "bad_shape": tau = tau[:2]
    elif kind == "nan": a[0,0] = np.nan
    elif kind == "complex": tau = tau.astype(complex)
    else: tau *= 1e200; a *= 1e200
    with pytest.raises(ValueError):
        deformation_work(tau,a)


@pytest.mark.parametrize("rho,b,grad", [(0.,[1.,2.,3.],[1.,2.,3.]),(-1.,[1.,2.,3.],[1.,2.,3.]),
    (1.,[1.,2.],[1.,2.,3.]),(1.,[1.,np.nan,3.],[1.,2.,3.]),(1.,[1.,2.,3.],[1.,np.inf,3.]),
    (1e-200,[1e200,0.,0.],[1.,2.,3.])])
def test_invalid_baropycnal(rho,b,grad):
    with pytest.raises(ValueError):
        baropycnal_work(rho,b,grad)


def test_structural_filter_requirements():
    with pytest.raises(ValueError,match="qualified positive"):
        filtered_transfer_fields({},lambda x:x)
    with pytest.raises(ValueError,match="three points"):
        filtered_transfer_fields({},PeriodicSpatialFilter((2,4,4),(1.,)*3,width_m=1.))


def test_signed_weighted_statistics_and_zero():
    r = signed_rate_statistics([-6.,8.,0.,-1.],volume_weights=[1.,2.,3.,4.])
    assert r["mean_rate_W_m3"] == pytest.approx(dict(net=.6,positive=1.6,negative=-1.,mean_absolute=2.6,sign_split_closure_error=0.),abs=1e-14)
    assert r["integrated_rate_W"]["net"] == pytest.approx(6.)
    assert r["volume_fractions"] == pytest.approx(dict(positive=.2,negative=.5,zero=.3))
    assert r["rms_W_m3"] == pytest.approx(np.sqrt(16.8))
    assert r["net_over_absolute"] == pytest.approx(.6/2.6)
    z = signed_rate_statistics([0.,0.],volume_weights=[1.,2.])
    assert z["net_over_absolute"] is None
    assert z["volume_fractions"]["zero"] == pytest.approx(1.)
    json.dumps((r,z),allow_nan=False)


@pytest.mark.parametrize("weights", [[1.,0.],[1.,-1.],[1.,np.inf],[1.,np.nan],[1.],None,[1e-300,1e300],[1e308,1e308]])
def test_invalid_weights(weights):
    with np.errstate(over="ignore",under="ignore"):
        with pytest.raises(ValueError):
            signed_rate_statistics([1.,-1.],volume_weights=weights)


def test_invalid_rate_and_nonrepresentable_power():
    for x,w in (([1.,np.nan],[1.,1.]),([1e100,1e100],[1e250,1e250])):
        with pytest.raises(ValueError):
            signed_rate_statistics(x,volume_weights=w)
