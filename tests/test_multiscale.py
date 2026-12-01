"""Manufactured spectral budgets and periodic spatial statistics."""

import json
from dataclasses import replace

import numpy as np
import pytest

from cfdbenchmark import CONSERVATIVE_UNITS, Case, Field, Population, Snapshot
from cfdbenchmark.metrics import (
    compare_multiscale_statistics, population_multiscale_statistics, scalar_spectrum,
    snapshot_multiscale_statistics, velocity_energy_spectrum, velocity_spatial_statistics,
)
from cfdbenchmark.operators import qualify_periodic_cartesian
from test_cartesian import fixture


def wave(shape=(8,)*3):
    return np.sin(2*np.pi*np.indices(shape)/np.asarray(shape)[:, None, None, None])


def test_scalar_spectrum_normalization_and_known_mode():
    q = 3 + 2*wave()[0]
    r = scalar_spectrum(q, (0.25,)*3, num_k_bins=8)
    a = r["accounting"]
    assert a["physical_quadratic_mean"] == pytest.approx(2)
    assert a["retained"] == pytest.approx(2)
    assert a["zero_mode"] == pytest.approx(0, abs=1e-28)
    assert a["parseval_error"] == pytest.approx(0, abs=1e-13)
    assert np.dot(r["density"], np.diff(r["k_edges_rad_m"])) == pytest.approx(2)
    i = np.argmax(r["shell_power"])
    assert r["k_edges_rad_m"][i] <= np.pi <= r["k_edges_rad_m"][i+1]
    assert r["shell_power"][i] == pytest.approx(2)
    assert r["mode_count"][i] >= 2


def test_zero_mode_and_nyquist_corner_budget():
    i, j, k = np.indices((8,)*3)
    q = 3. + 2*(-1.)**i + 4*(-1.)**(i+j+k)
    r = scalar_spectrum(q, (1.,)*3, num_k_bins=4, subtract_mean=False)
    a = r["accounting"]
    assert a["zero_mode"] == pytest.approx(9)
    assert a["retained"] == pytest.approx(4)
    assert a["outside_sphere"] == pytest.approx(16)
    assert a["nyquist_plane_union"] == pytest.approx(20)
    assert a["fourier_total"] == pytest.approx(29)
    assert a["physical_quadratic_mean"] == pytest.approx(29)
    assert a["parseval_error"] == pytest.approx(0, abs=1e-12)


def test_rectangular_odd_grid_parseval_and_empty_bins():
    rng = np.random.default_rng(42)
    q = rng.normal(size=(5, 7, 9))
    r = scalar_spectrum(q, (.2, .4, .3), num_k_bins=128)
    a = r["accounting"]
    assert a["physical_quadratic_mean"] == pytest.approx(q.var())
    assert a["fourier_total"] == pytest.approx(q.var())
    assert a["nyquist_plane_union"] == 0
    assert r["mode_count"].count(0) > 0
    assert all(v == 0 for v, n in zip(r["density"], r["mode_count"]) if n == 0)


def test_velocity_reynolds_energy_and_galilean_invariance():
    u = np.moveaxis(wave(), 0, -1) * [2., 3., 4.]
    r = velocity_energy_spectrum(u, (.5,)*3, num_k_bins=8)
    shifted = velocity_energy_spectrum(u+[10., -4., 7.], (.5,)*3, num_k_bins=8)
    assert r["accounting"]["physical_quadratic_mean"] == pytest.approx(29/4)
    assert r["accounting"]["retained"] == pytest.approx(29/4)
    np.testing.assert_allclose(r["density"], shifted["density"], atol=1e-12)


def test_sinusoidal_longitudinal_statistics():
    u = np.moveaxis(wave(), 0, -1)
    r = velocity_spatial_statistics(u, (.25,)*3, max_lag=4)
    c = r["curves"]
    lag = np.arange(5)
    cos = np.cos(2*np.pi*lag/8)
    np.testing.assert_allclose(c["longitudinal_correlation"], cos, atol=1e-14)
    np.testing.assert_allclose(c["transverse_correlation"], 1, atol=1e-14)
    np.testing.assert_allclose(c["vector_correlation"], (cos+2)/3, atol=1e-14)
    np.testing.assert_allclose(c["longitudinal_s2"], 1-cos, atol=1e-14)
    np.testing.assert_allclose(c["vector_s2"], 1-cos, atol=1e-14)
    np.testing.assert_allclose(c["longitudinal_s3"], 0, atol=1e-14)
    np.testing.assert_allclose(c["longitudinal_s4"], 1.5*(1-cos)**2, atol=1e-14)
    assert c["longitudinal_flatness"][0] is None
    np.testing.assert_allclose(c["longitudinal_flatness"][1:], 1.5)
    np.testing.assert_allclose(r["r_m"], lag*.25)
    np.testing.assert_allclose(r["r_over_box"], lag/8)
    json.dumps(r, allow_nan=False)


def test_signed_third_order_and_absolute_third_are_distinct():
    u = np.zeros((4, 4, 4, 3))
    u[..., 0] = np.array([0., 1., 3., 0.])[:, None, None]
    c = velocity_spatial_statistics(u, (1.,)*3, max_lag=1)["curves"]
    delta = np.array([1., 2., -3., 0.])
    assert c["longitudinal_s3"][1] == pytest.approx(np.mean(delta**3)/3)
    assert c["longitudinal_abs_s3"][1] == pytest.approx(np.mean(abs(delta)**3)/3)
    assert c["longitudinal_correlation"] == [None, None]
    assert c["transverse_correlation"] == [None, None]
    assert c["vector_correlation"][0] == 1
    assert c["longitudinal_s2"][1] > 0


def test_constant_velocity_retains_increment_moments():
    r = velocity_spatial_statistics(np.full((4, 4, 4, 3), 7.1), (1.,)*3)
    c = r["curves"]
    for key in ("longitudinal_correlation", "transverse_correlation", "vector_correlation",
                "longitudinal_flatness"):
        assert c[key] == [None]*3
    for key in ("longitudinal_s2", "longitudinal_s3", "longitudinal_s4", "vector_s2"):
        assert c[key] == [0]*3


@pytest.mark.parametrize("kind", ["nonfinite", "complex", "shape", "spacing", "bins"])
def test_reject_invalid_spectral_inputs(kind):
    q = np.ones((4,)*3)
    spacing = (1.,)*3
    bins = 4
    if kind == "nonfinite":
        q[0, 0, 0] = np.nan
    elif kind == "complex":
        q = q.astype(complex)
    elif kind == "shape":
        q = q[0]
    elif kind == "spacing":
        spacing = (1., -1., 1.)
    else:
        bins = 0
    with pytest.raises(ValueError):
        scalar_spectrum(q, spacing, num_k_bins=bins)


@pytest.mark.parametrize("shape,spacing,max_lag", [((4, 4, 6), (1.,)*3, 1),
    ((4,)*3, (1., 2., 1.), 1), ((4,)*3, (1.,)*3, 3)])
def test_spatial_qualification(shape, spacing, max_lag):
    with pytest.raises(ValueError):
        velocity_spatial_statistics(np.ones((*shape, 3)), spacing, max_lag=max_lag)


def snapshot_fixture(policy="keep", sid="a", defect=False, seed=42, amplitude=1.):
    mesh, ijk = fixture((5,)*3, (.2,)*3, seed=seed)
    grid = qualify_periodic_cartesian(mesh, (5,)*3)
    x = ijk % 4
    u = amplitude*np.sin(2*np.pi*x/4)
    rho = np.full(len(x), 2.)
    q = np.column_stack((rho, rho[:, None]*u, np.full(len(x), 100.)))
    if defect:
        endpoint = np.flatnonzero((ijk == 4).any(axis=1))[0]
        q[endpoint, 0] = np.nan
    if policy != "keep":
        q = grid.unique_values(q)
    fields = {name: Field(q[:, i], unit, "node")
              for i, (name, unit) in enumerate(CONSERVATIVE_UNITS.items())}
    return Snapshot(sid, grid.mesh_for(policy), Case("HIT"), fields), grid


@pytest.mark.parametrize("policy", ["keep", "drop_max", "periodic_quotient"])
def test_snapshot_policy_and_permutation_invariance(policy):
    s, grid = snapshot_fixture(policy)
    other, other_grid = snapshot_fixture(policy, seed=23)
    r = snapshot_multiscale_statistics(s, grid, policy=policy, fields=("rho", "u"),
                                       num_k_bins=8, max_lag=2)
    t = snapshot_multiscale_statistics(other, other_grid, policy=policy, fields=("rho", "u"),
                                       num_k_bins=8, max_lag=2)
    for key in r["spectra"]:
        np.testing.assert_allclose(r["spectra"][key]["density"], t["spectra"][key]["density"])
    assert r["spectra"]["velocity_energy"]["accounting"]["retained"] == pytest.approx(.75)
    assert r["spatial"]["curves"] == t["spatial"]["curves"]
    if policy == "keep":
        assert r["endpoint_audit"]["rho"]["mismatched_finite_pairs"] == 0
    else:
        assert r["endpoint_audit"] is None
    json.dumps(r, allow_nan=False)


def test_endpoint_defect_visible_without_suppressing_unique_diagnostics():
    s, grid = snapshot_fixture(defect=True)
    r = snapshot_multiscale_statistics(s, grid, policy="keep", fields=(), max_lag=1)
    assert r["endpoint_audit"]["rho"]["nonfinite_pairs"] == 1
    assert r["spectra"]["velocity_energy"]["status"] == "ok"
    assert r["spatial"]["status"] == "ok"
    assert np.isnan(s.fields["rho"].values).sum() == 1


def test_invalid_unique_density_raw_spectrum_and_audit():
    s, grid = snapshot_fixture()
    q = s.fields["rho"].values.copy()
    q[grid.retained[0]] = -1
    s = replace(s, fields={**s.fields, "rho": Field(q, "kg/m^3", "node")})
    r = snapshot_multiscale_statistics(s, grid, policy="keep", fields=("rho",), max_lag=1)
    assert r["spectra"]["rho"]["status"] == "ok"
    assert r["spectra"]["velocity_energy"]["status"] == "unavailable"
    assert r["spatial"]["status"] == "unavailable"
    assert set(r["endpoint_audit"]) == {"rho", "rhou", "rhov", "rhow"}


def test_wrong_mesh_order_rejected():
    s, grid = snapshot_fixture()
    s = replace(s, mesh=replace(s.mesh, coordinates=s.mesh.coordinates[::-1]))
    with pytest.raises(ValueError, match="qualified periodic mesh order"):
        snapshot_multiscale_statistics(s, grid, policy="keep")


def _population(rows, role):
    mapping = {s.sample_id: s for s in rows}
    return Population(role, role, "validation", tuple(mapping), mapping.__getitem__)


def test_population_curves_unpaired_distances_and_availability():
    a, grid = snapshot_fixture("periodic_quotient", sid="a")
    b, _ = snapshot_fixture("periodic_quotient", sid="b", amplitude=2)
    bad = replace(a, sample_id="bad", fields={**a.fields,
                  "rho": Field(np.zeros(len(a.mesh.coordinates)), "kg/m^3", "node")})
    args = dict(policy="periodic_quotient", fields=(), num_k_bins=32, max_lag=1)
    r = population_multiscale_statistics(_population([a, bad], "reference"), grid, **args)
    g = population_multiscale_statistics(_population([b], "generated"), grid, **args)
    c = compare_multiscale_statistics(r, g)
    key = "spectrum/velocity_energy"
    index = np.argmax(r["per_sample"][0]["spectra"]["velocity_energy"]["density"])
    point = c["curves"][key]["points"][index]
    assert point["scope"] == "available_subset" and point["reference_available"] == 1
    assert point["wasserstein_1"] == pytest.approx(point["mean_bias"])
    assert point["mean_bias"] > 0
    empty = r["spectral_mode_count"].index(0)
    assert c["curves"][key]["points"][empty]["scope"] == "unavailable"
    flatness0 = c["curves"]["spatial/longitudinal_flatness"]["points"][0]
    assert flatness0["wasserstein_1"] is None
    json.dumps(c, allow_nan=False)
    with pytest.raises(ValueError, match="physical grid"):
        compare_multiscale_statistics(r, {**g, "spacing_m": [1., 1., 1.]})
    unavailable = population_multiscale_statistics(_population([bad], "generated"), grid, **args)
    p = compare_multiscale_statistics(r, unavailable)["curves"][key]["points"][index]
    assert p["scope"] == "unavailable" and p["reference_available"] == 1
    assert p["generated_available"] == 0 and p["wasserstein_1"] is None
