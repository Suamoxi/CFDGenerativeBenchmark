"""Favre spectra: analytic zero modes, shell budgets and qualified support."""

import json
from dataclasses import replace

import numpy as np
import pytest

from cfdbenchmark.contracts import CONSERVATIVE_UNITS, Case, Field, Snapshot
from cfdbenchmark.metrics.favre import favre_velocity_report
from cfdbenchmark.metrics.favre_spectrum import favre_energy_spectrum, snapshot_favre_energy_spectrum
from cfdbenchmark.metrics.multiscale import velocity_energy_spectrum
from cfdbenchmark.operators import qualify_periodic_cartesian
from test_cartesian import fixture as cartesian_fixture


def test_variable_density_nonzero_transformed_zero_mode():
    parity = np.indices((4,)*3)[0] % 2
    rho = np.where(parity, 4., 1.)
    u = np.zeros((*rho.shape, 3))
    u[..., 0] = 5.*parity
    r = favre_energy_spectrum(rho, u, (1.,)*3, num_k_bins=4)
    a = r["accounting"]
    # u_tilde=4, w=-4 or 2, mean(w)=-1. A mean-free transform loses 0.5 J/m^3.
    np.testing.assert_allclose(r["favre_mean_velocity_m_per_s"], [4., 0., 0.])
    np.testing.assert_allclose(r["field_mean"], [-1., 0., 0.])
    assert r["mean_density_kg_m3"] == 2.5
    assert r["favre_tke_m2_s2"] == pytest.approx(2.)
    assert r["direct_fluctuation_energy_J_m3"] == pytest.approx(5.)
    assert a["zero_mode"] == pytest.approx(.5)
    assert a["retained"] == pytest.approx(4.5)
    assert a["nyquist_plane_union"] == pytest.approx(4.5)
    assert a["outside_sphere"] == pytest.approx(0.)
    assert a["fourier_total"] == pytest.approx(5.)
    assert r["subtract_mean"] is False
    assert r["energy_unit"] == "J/m^3" and r["density_unit"] == "J/m^2"
    assert abs(r["relative_favre_closure_error"]) < 1e-14
    json.dumps(r, allow_nan=False)


def test_constant_density_reynolds_equivalence():
    x = np.indices((8,)*3)
    u = np.moveaxis(np.sin(2*np.pi*x/8), 0, -1)*[2., 3., 4.]+[3., -7., 8.]
    rho = np.full(u.shape[:3], 2.5)
    legacy = velocity_energy_spectrum(u, (.5,)*3, num_k_bins=8)
    r = favre_energy_spectrum(rho, u, (.5,)*3, num_k_bins=8)
    np.testing.assert_allclose(r["shell_power"], 2.5*np.asarray(legacy["shell_power"]), atol=1e-13)
    assert r["favre_tke_m2_s2"] == pytest.approx(29/4)
    assert r["accounting"]["zero_mode"] == pytest.approx(0., abs=1e-26)
    assert r["mode_count"] == legacy["mode_count"]


def test_outside_sphere_and_overlapping_nyquist_budget():
    i, j, k = np.indices((8,)*3)
    rho = np.full(i.shape, 2.)
    u = np.zeros((*i.shape,3))
    u[...,0] = 3. + 2*(-1.)**i + 4*(-1.)**(i+j+k)
    r = favre_energy_spectrum(rho,u,(1.,)*3,num_k_bins=4)
    a = r["accounting"]
    assert a["retained"] == pytest.approx(4.)
    assert a["outside_sphere"] == pytest.approx(16.)
    assert a["nyquist_plane_union"] == pytest.approx(20.)
    assert a["fourier_total"] == pytest.approx(20.)
    assert a["zero_mode"] == pytest.approx(0.,abs=1e-26)
    assert np.dot(r["density"],np.diff(r["k_edges_rad_m"])) == pytest.approx(4.)


@pytest.mark.parametrize("shape,spacing", [((5,7,9),(.2,.3,.4)), ((4,6,8),(.2,.4,.3))])
def test_independent_fft_reference_and_mode_support(shape,spacing):
    rng = np.random.default_rng(42)
    rho = np.exp(rng.normal(size=shape))
    u = rng.normal(size=(*shape,3))
    r = favre_energy_spectrum(rho,u,spacing,num_k_bins=64)
    mean = np.sum(rho[...,None]*u,axis=(0,1,2))/rho.sum()
    w = np.sqrt(rho)[...,None]*(u-mean)
    power = .5*np.sum(abs(np.fft.fftn(w,axes=(0,1,2),norm="forward"))**2,axis=-1)
    k = np.linalg.norm(np.stack(np.meshgrid(*[2*np.pi*np.fft.fftfreq(n,h)
                                        for n,h in zip(shape,spacing,strict=True)],indexing="ij"),axis=-1),axis=-1)
    sphere = (k>0)&(k<=min(np.pi/h for h in spacing))
    edge = np.asarray(r["k_edges_rad_m"])
    expected = np.histogram(k[sphere],bins=edge,weights=power[sphere])[0]
    counts = np.histogram(k[sphere],bins=edge)[0]
    np.testing.assert_allclose(r["shell_power"],expected,atol=1e-14)
    np.testing.assert_array_equal(r["mode_count"],counts)
    a = r["accounting"]
    assert a["zero_mode"] == pytest.approx(power[0,0,0])
    assert a["outside_sphere"] == pytest.approx(power[(k>0)&~sphere].sum())
    assert a["fourier_total"] == pytest.approx(power.sum())
    assert a["fourier_total"] == pytest.approx(.5*np.mean(rho*np.sum((u-mean)**2,axis=-1)))
    assert abs(r["relative_favre_closure_error"]) < 1e-13
    assert sum(counts==0)>0
    assert all(v==0 for v,n in zip(r["shell_power"],counts,strict=True) if n==0)
    if all(n%2 for n in shape):
        assert a["nyquist_plane_union"] == 0.


def test_galilean_invariance_and_density_scaling():
    rng = np.random.default_rng(8)
    rho = np.exp(rng.normal(size=(5,)*3))
    u = rng.normal(size=(*rho.shape,3))
    a = favre_energy_spectrum(rho,u,(1.,)*3)
    b = favre_energy_spectrum(7*rho,u+[10.,-20.,40.],(1.,)*3)
    assert b["favre_tke_m2_s2"] == pytest.approx(a["favre_tke_m2_s2"])
    np.testing.assert_allclose(b["shell_power"],7*np.asarray(a["shell_power"]),atol=1e-12)
    for key in ("physical_quadratic_mean","retained","zero_mode","outside_sphere","nyquist_plane_union","fourier_total"):
        assert b["accounting"][key] == pytest.approx(7*a["accounting"][key])


def test_uniform_velocity_zero_energy():
    rho = np.arange(1.,65.).reshape((4,)*3)
    u = np.broadcast_to(np.array([1.2,-4.3,7.]),(*rho.shape,3))
    r = favre_energy_spectrum(rho,u,(1.,)*3)
    assert r["favre_tke_m2_s2"] == 0.
    assert r["accounting"]["fourier_total"] == 0.
    assert r["relative_favre_closure_error"] is None
    assert all(v==0 for v in r["shell_power"])


@pytest.mark.parametrize("kind",["zero_density","negative_density","nonfinite_density","complex_density",
    "nonfinite_velocity","complex_velocity","velocity_shape","density_shape","spacing","bins","mass_overflow","mass_underflow"])
def test_invalid_array_input(kind):
    rho = np.ones((4,)*3)
    u = np.ones((*rho.shape,3))
    spacing,bins = (1.,)*3,4
    if kind == "zero_density": rho.flat[0] = 0.
    elif kind == "negative_density": rho.flat[0] = -1.
    elif kind == "nonfinite_density": rho.flat[0] = np.nan
    elif kind == "complex_density": rho = rho.astype(complex)
    elif kind == "nonfinite_velocity": u.flat[0] = np.inf
    elif kind == "complex_velocity": u = u.astype(complex)
    elif kind == "velocity_shape": u = u[...,:2]
    elif kind == "density_shape": rho = rho[0]
    elif kind == "spacing": spacing = (1.,0.,1.)
    elif kind == "bins": bins = 0
    elif kind == "mass_overflow": rho.fill(1e308)
    elif kind == "mass_underflow": rho.flat[0],rho.flat[1] = 1e-300,1e300
    with pytest.raises(ValueError):
        favre_energy_spectrum(rho,u,spacing,num_k_bins=bins)


def fixture(policy="keep",seed=42):
    shape = (5,5,5)
    spacing = (.2,.3,.4)
    mesh, ijk = cartesian_fixture(shape, spacing, seed=seed)
    grid = qualify_periodic_cartesian(mesh, shape)
    x = ijk%4
    rho = 1.+(x[:,0]%2)*3.
    u = np.column_stack((5.*(x[:,0]%2),np.sin(2*np.pi*x[:,1]/4),np.cos(2*np.pi*x[:,2]/4)))
    q = np.column_stack((rho,rho[:,None]*u))
    if policy != "keep":
        q = grid.unique_values(q)
    fields = {name:Field(q[:,i],CONSERVATIVE_UNITS[name],"node")
              for i,name in enumerate(("rho","rhou","rhov","rhow"))}
    return Snapshot("s",grid.mesh_for(policy),Case("test"),fields),grid


@pytest.mark.parametrize("policy",["keep","drop_max","periodic_quotient"])
def test_snapshot_policy_permutation_and_direct_favre_closure(policy):
    s,grid = fixture(policy)
    other,other_grid = fixture(policy,seed=23)
    r = snapshot_favre_energy_spectrum(s,grid,policy=policy,num_k_bins=8)
    b = snapshot_favre_energy_spectrum(other,other_grid,policy=policy,num_k_bins=8)
    assert r["status"] == "ok" and b["status"] == "ok"
    np.testing.assert_allclose(r["shell_power"],b["shell_power"],atol=1e-14)
    direct = favre_velocity_report(s)
    assert r["favre_tke_m2_s2"] == pytest.approx(direct["favre"]["tke_m2_s2"])
    assert r["accounting"]["fourier_total"] == pytest.approx(direct["kinetic_energy"]["mean_density_J_m3"]["fluctuation"])
    if policy == "keep":
        assert set(r["endpoint_audit"]) == {"rho","rhou","rhov","rhow"}
        assert r["endpoint_audit"]["rho"]["mismatched_finite_pairs"] == 0
    else:
        assert r["endpoint_audit"] is None
    json.dumps(r,allow_nan=False)


def test_duplicate_defects_reported_without_repairing_source():
    s,grid = fixture()
    original = snapshot_favre_energy_spectrum(s,grid,policy="keep")
    i = np.setdiff1d(np.arange(len(s.mesh.coordinates)),grid.retained)[0]
    rho = s.fields["rho"].values.copy(); rho[i] = np.nan
    mx = s.fields["rhou"].values.copy(); mx[i] += 5.
    s = replace(s,fields={**s.fields,"rho":Field(rho,"kg/m^3","node"),
                            "rhou":Field(mx,"kg/(m^2*s)","node")})
    r = snapshot_favre_energy_spectrum(s,grid,policy="keep")
    assert r["status"] == "ok"
    assert r["endpoint_audit"]["rho"]["nonfinite_pairs"] == 1
    assert r["endpoint_audit"]["rhou"]["mismatched_finite_pairs"] == 1
    assert r["shell_power"] == original["shell_power"]
    assert np.isnan(s.fields["rho"].values[i])


def test_invalid_unique_density_or_missing_momentum_audited():
    s,grid = fixture()
    rho = s.fields["rho"].values.copy(); rho[grid.retained[0]] = -1.
    bad = replace(s,fields={**s.fields,"rho":Field(rho,"kg/m^3","node")})
    r = snapshot_favre_energy_spectrum(bad,grid,policy="keep")
    assert r["status"] == "unavailable" and "positive density" in r["reason"]
    assert set(r["endpoint_audit"]) == {"rho","rhou","rhov","rhow"}
    assert "accounting" not in r
    missing = replace(s,fields={k:v for k,v in s.fields.items() if k != "rhow"})
    r = snapshot_favre_energy_spectrum(missing,grid,policy="keep")
    assert r["status"] == "unavailable" and "rhow" in r["reason"]
    json.dumps(r,allow_nan=False)


def test_wrong_mesh_policy_and_bins_are_structural_errors():
    s,grid = fixture()
    bad = replace(s,mesh=replace(s.mesh,coordinates=s.mesh.coordinates[::-1]))
    with pytest.raises(ValueError,match="qualified periodic mesh order"):
        snapshot_favre_energy_spectrum(bad,grid,policy="keep")
    with pytest.raises(ValueError,match="endpoint policy"):
        snapshot_favre_energy_spectrum(s,grid,policy="bad")
    with pytest.raises(ValueError,match="num_k_bins"):
        snapshot_favre_energy_spectrum(s,grid,policy="keep",num_k_bins=0)


def test_no_eos_or_energy_required_and_auxiliary_velocity_ignored():
    s,grid = fixture("periodic_quotient")
    a = snapshot_favre_energy_spectrum(s,grid,policy="periodic_quotient")
    n = len(s.mesh.coordinates)
    b = replace(s,fields={**s.fields,"rhoE":Field(np.full(n,np.nan),"J/m^3","node"),
                                      "u":Field(np.zeros(n),"m/s","node")})
    assert snapshot_favre_energy_spectrum(b,grid,policy="periodic_quotient") == a
