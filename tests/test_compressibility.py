"""Manufactured velocity modes, derivative checks and Fourier support budgets."""

import json
from dataclasses import replace

import numpy as np
import pytest

from cfdbenchmark import Field
from cfdbenchmark.metrics import (
    divcurl_statistics, helmholtz_covariance, helmholtz_decomposition,
    snapshot_compressibility_statistics, velocity_energy_spectrum, velocity_wrap_statistics,
)
from cfdbenchmark.operators import periodic_divcurl
from test_multiscale import snapshot_fixture


def plane_wave(shape=(8, 8, 8), modes=(1, 0, 0), amplitude=(1., 0., 0.)):
    x = np.indices(shape) / np.asarray(shape)[:, None, None, None]
    phase = 2*np.pi*np.einsum("i,ijkl->jkl", modes, x)
    return np.sin(phase)[..., None]*np.asarray(amplitude)


def test_centered_divcurl_analytic_amplitude_and_units():
    n, h = 16, .2
    u = plane_wave((n,)*3, amplitude=(2., 3., 0.))
    d, w = periodic_divcurl(u, (h,)*3)
    k_h = np.sin(2*np.pi/n)/h
    c = np.cos(2*np.pi*np.indices((n,)*3)[0]/n)
    np.testing.assert_allclose(d, 2*k_h*c, atol=1e-14)
    np.testing.assert_allclose(w[..., 2], 3*k_h*c, atol=1e-14)
    np.testing.assert_allclose(w[..., :2], 0, atol=1e-14)
    r = divcurl_statistics(u, (h,)*3, trims=(0, 2, 4), core_trim=3)
    whole = r["trims"]["0"]
    assert whole["rms_divergence_s_minus_1"] == pytest.approx(2*k_h/np.sqrt(2))
    assert whole["rms_vorticity_s_minus_1"] == pytest.approx(3*k_h/np.sqrt(2))
    assert whole["divergence_to_vorticity_rms"] == pytest.approx(2/3)
    assert whole["enstrophy_s_minus_2"] == pytest.approx(9*k_h**2/4)
    assert whole["divergence_gradient_fraction"] == pytest.approx(4/13)
    assert r["trims"]["2"]["remaining_nodes"] == 12**3
    shells = r["boundary_depth_shells"].values()
    assert sum(s["point_count"] for s in shells) == n**3
    assert sum(s["divergence_energy_fraction"] for s in shells) == pytest.approx(1)
    assert sum(s["vorticity_energy_fraction"] for s in shells) == pytest.approx(1)
    json.dumps(r, allow_nan=False)


def test_centered_derivative_second_order_convergence():
    errors = []
    for n in (16, 32, 64):
        u = plane_wave((n,)*3)
        d, _ = periodic_divcurl(u, (1/n,)*3)
        exact = 2*np.pi*np.cos(2*np.pi*np.indices((n,)*3)[0]/n)
        errors.append(np.sqrt(np.mean((d-exact)**2)))
    assert errors[0]/errors[1] == pytest.approx(4, rel=.01)
    assert errors[1]/errors[2] == pytest.approx(4, rel=.01)


def test_rectangular_derivative_uses_physical_spacing():
    shape, h = (9, 10, 11), (.2, .4, .3)
    u = plane_wave(shape, modes=(0, 2, 0), amplitude=(0, 2, 3))
    d, w = periodic_divcurl(u, h)
    k_h = np.sin(4*np.pi/shape[1])/h[1]
    c = np.cos(4*np.pi*np.indices(shape)[1]/shape[1])
    np.testing.assert_allclose(d, 2*k_h*c, atol=1e-14)
    np.testing.assert_allclose(w[..., 0], 3*k_h*c, atol=1e-14)


def test_boundary_localization_and_wrap_are_not_endpoint_equality():
    u = np.zeros((8, 8, 8, 3))
    u[..., 0] = np.arange(8)[:, None, None]
    r = divcurl_statistics(u, (1.,)*3, trims=(0, 1, 2), core_trim=2)
    assert r["trims"]["0"]["rms_divergence_s_minus_1"] == pytest.approx(np.sqrt(3))
    assert r["trims"]["1"]["rms_divergence_s_minus_1"] == pytest.approx(1)
    assert r["trims"]["2"]["divergence_to_vorticity_rms"] is None
    assert r["boundary_depth_shells"]["0"]["divergence_enrichment_over_uniform"] > 1
    assert r["boundary_depth_shells"]["0"]["vorticity_energy_fraction"] is None
    wrap = velocity_wrap_statistics(u, (1.,)*3)
    assert wrap["x"]["wrap_over_interior"] == pytest.approx(7)
    assert wrap["x"]["normal_component"]["wrap_over_interior"] == pytest.approx(7)
    assert wrap["y"]["wrap_over_interior"] is None


@pytest.mark.parametrize("kind", ["solenoidal", "dilatational"])
def test_helmholtz_pure_waves(kind):
    amplitude = (0., 2., 0.) if kind == "solenoidal" else (2., 0., 0.)
    u = plane_wave(amplitude=amplitude)
    r = helmholtz_covariance(u, (.25,)*3, num_k_bins=8)
    for b in r["budgets"].values():
        assert b["total"] == pytest.approx(1)
        assert b[kind] == pytest.approx(1)
        assert b["dilatational_fraction"] == pytest.approx(float(kind == "dilatational"), abs=1e-14)
        assert b["energy_closure_error"] == pytest.approx(0, abs=1e-14)
    assert r["accounting"]["parseval_error"] == pytest.approx(0, abs=1e-14)
    d = helmholtz_decomposition(u+[7., 8., 9.], (.25,)*3)
    np.testing.assert_allclose(d[kind], u, atol=1e-14)
    np.testing.assert_allclose(d["retained_velocity"], u, atol=1e-14)
    np.testing.assert_allclose(d["dilatational" if kind == "solenoidal" else "solenoidal"], 0, atol=1e-14)
    json.dumps(r, allow_nan=False)


def test_same_component_spectra_opposite_transversality():
    s = plane_wave(modes=(1, 1, 0), amplitude=(1., -1., 0.))
    d = plane_wave(modes=(1, 1, 0), amplitude=(1., 1., 0.))
    a, b = [helmholtz_covariance(u, (1.,)*3, num_k_bins=8) for u in (s, d)]
    for name in ("total", "component_x", "component_y", "component_z"):
        np.testing.assert_allclose(a["curves"][name], b["curves"][name], atol=1e-15)
    assert a["budgets"]["nyquist_sphere_raw"]["dilatational_fraction"] == pytest.approx(0, abs=1e-14)
    assert b["budgets"]["nyquist_sphere_raw"]["dilatational_fraction"] == pytest.approx(1)
    assert a["cross_cancellation_integrated"] == pytest.approx(1)
    assert b["cross_cancellation_integrated"] == pytest.approx(-1)
    for r in (a, b):
        c = r["curves"]
        np.testing.assert_allclose(np.array(c["longitudinal_diagonal"])+c["longitudinal_cross"],
                                   c["longitudinal"], atol=1e-14)
        assert r["maximum_longitudinal_covariance_closure_error"] < 1e-13
        counts = sum(np.array(v["mode_count"]) for v in r["angular_sectors"].values())
        np.testing.assert_array_equal(counts, r["mode_count"])
        np.testing.assert_allclose(sum(np.array(v["total"]) for v in r["angular_sectors"].values()),
                                   c["total"], atol=1e-14)


def test_nyquist_plane_is_not_a_valid_real_inverse_projection():
    u = np.zeros((8, 8, 8, 3))
    u[..., 0] = (-1.)**np.indices((8,)*3)[0]
    d, w = periodic_divcurl(u, (1.,)*3)
    np.testing.assert_array_equal(d, 0)
    np.testing.assert_array_equal(w, 0)
    r = helmholtz_covariance(u, (1.,)*3, num_k_bins=8)
    assert r["accounting"]["excluded_nyquist"] == pytest.approx(.5)
    assert r["budgets"]["all_nonzero_raw"]["dilatational_fraction"] == pytest.approx(1)
    assert r["budgets"]["hermitian_safe_nonzero"]["total"] == pytest.approx(0, abs=1e-28)
    assert r["budgets"]["hermitian_safe_nonzero"]["dilatational_fraction"] is None
    p = helmholtz_decomposition(u, (1.,)*3)
    np.testing.assert_allclose(p["retained_velocity"], 0, atol=1e-14)


def test_odd_grid_corner_modes_not_nyquist_exclusions():
    u = plane_wave((7,)*3, modes=(3, 3, 3), amplitude=(1, 1, 1))
    r = helmholtz_covariance(u, (1.,)*3)
    a = r["accounting"]
    assert a["excluded_nyquist"] == 0
    assert a["outside_sphere"] == pytest.approx(.75)
    assert r["budgets"]["nyquist_sphere_raw"]["total"] == pytest.approx(0, abs=1e-28)
    assert r["budgets"]["hermitian_safe_nonzero"]["total"] == pytest.approx(.75)
    p = helmholtz_decomposition(u, (1.,)*3)
    np.testing.assert_allclose(p["dilatational"], u, atol=1e-13)


def test_mixed_nyquist_planes_and_random_orthogonality():
    rng = np.random.default_rng(42)
    u = rng.normal(size=(6, 7, 8, 3))
    original = u.copy()
    h = (.2, .3, .4)
    r = helmholtz_covariance(u, h, num_k_bins=16)
    p = helmholtz_decomposition(u, h)
    safe = r["budgets"]["hermitian_safe_nonzero"]
    assert p["budget"] == safe
    assert .5*np.mean(np.sum(p["solenoidal"]**2, axis=-1)) == pytest.approx(safe["solenoidal"])
    assert .5*np.mean(np.sum(p["dilatational"]**2, axis=-1)) == pytest.approx(safe["dilatational"])
    assert np.mean(np.sum(p["solenoidal"]*p["dilatational"], axis=-1)) == pytest.approx(0, abs=1e-14)
    # Compare against an independently constructed real filtered field.
    a = np.fft.fftn(u-u.mean(axis=(0, 1, 2)), axes=(0, 1, 2))
    a[3] = 0
    a[:, :, 4] = 0
    a[0, 0, 0] = 0
    expected = np.fft.ifftn(a, axes=(0, 1, 2)).real
    np.testing.assert_allclose(p["retained_velocity"], expected, atol=1e-14)
    assert safe["total"]+p["excluded_nyquist"]+p["zero_mode"] == pytest.approx(p["original_reynolds_energy"])
    np.testing.assert_array_equal(u, original)
    spectrum = velocity_energy_spectrum(u, h, num_k_bins=16)
    np.testing.assert_allclose(r["curves"]["total"], spectrum["density"], atol=1e-14)
    assert r["accounting"]["physical_reynolds_energy"] == pytest.approx(spectrum["accounting"]["physical_quadratic_mean"])


def test_constant_velocity_undefined_ratios_and_zero_budgets():
    u = np.full((5, 6, 7, 3), 7.1)
    r = helmholtz_covariance(u, (1.,)*3)
    assert r["accounting"]["physical_reynolds_energy"] == 0
    assert all(v["total"] == 0 and v["dilatational_fraction"] is None for v in r["budgets"].values())
    assert r["cross_cancellation_integrated"] is None
    whole = divcurl_statistics(u, (1.,)*3)["trims"]["0"]
    assert whole["divergence_to_vorticity_rms"] is None
    assert whole["divergence_gradient_fraction"] is None
    assert whole["enstrophy_s_minus_2"] == 0
    json.dumps(r, allow_nan=False)


@pytest.mark.parametrize("kind", ["complex", "nonfinite", "shape", "spacing"])
def test_invalid_velocity_rejected(kind):
    u, h = np.ones((4, 4, 4, 3)), (1.,)*3
    if kind == "complex":
        u = u.astype(complex)
    elif kind == "nonfinite":
        u[0, 0, 0, 0] = np.inf
    elif kind == "shape":
        u = u[..., :2]
    else:
        h = (1., 0., 1.)
    for fn in (divcurl_statistics, helmholtz_covariance, helmholtz_decomposition, velocity_wrap_statistics):
        with pytest.raises(ValueError):
            fn(u, h)


@pytest.mark.parametrize("trims,core_trim", [((0, 2), None), ((0, 0), None), ((0,), 2), ((), None)])
def test_invalid_trim_settings_rejected(trims, core_trim):
    with pytest.raises(ValueError):
        divcurl_statistics(np.ones((4, 4, 4, 3)), (1.,)*3, trims=trims, core_trim=core_trim)


@pytest.mark.parametrize("policy", ["keep", "drop_max", "periodic_quotient"])
def test_snapshot_policy_and_permuted_native_order(policy):
    a, ga = snapshot_fixture(policy)
    b, gb = snapshot_fixture(policy, seed=13)
    ra = snapshot_compressibility_statistics(a, ga, policy=policy, trims=(0, 1), core_trim=1)
    rb = snapshot_compressibility_statistics(b, gb, policy=policy, trims=(0, 1), core_trim=1)
    for key in ("divcurl", "helmholtz_covariance", "velocity_wrap"):
        assert ra[key]["status"] == "ok"
        assert ra[key] == rb[key]
    assert (ra["endpoint_audit"] is None) == (policy != "keep")
    json.dumps(ra, allow_nan=False)


def test_snapshot_endpoint_defect_and_unavailable_velocity():
    s, grid = snapshot_fixture(defect=True)
    r = snapshot_compressibility_statistics(s, grid, policy="keep")
    assert r["endpoint_audit"]["rho"]["nonfinite_pairs"] == 1
    assert r["divcurl"]["status"] == "ok" and r["helmholtz_covariance"]["status"] == "ok"
    rho = s.fields["rho"].values.copy()
    rho[grid.retained[0]] = -1
    bad = replace(s, fields={**s.fields, "rho": Field(rho, "kg/m^3", "node")})
    r = snapshot_compressibility_statistics(bad, grid, policy="keep")
    assert set(r["endpoint_audit"]) == {"rho", "rhou", "rhov", "rhow"}
    for key in ("divcurl", "helmholtz_covariance", "velocity_wrap"):
        assert r[key]["status"] == "unavailable"
    json.dumps(r, allow_nan=False)
