"""Resolution-dependent spectral layout and invariant full energy accounting."""

import numpy as np
import pytest

from cfdbenchmark.metrics.spectral_binning import resolve_spectral_binning
from cfdbenchmark.metrics.multiscale import scalar_spectrum, velocity_energy_spectrum


@pytest.mark.parametrize("n", [4, 8, 32, 64, 128, 256, 512])
def test_automatic_even_grid_width(n):
    h = .25/n
    r = resolve_spectral_binning((n,)*3, (h,)*3)
    assert r["requested_num_k_bins"] == "auto"
    assert r["resolved_num_k_bins"] == n//2
    assert r["policy"] == "fundamental_wavenumber"
    assert r["fundamental_wavenumbers_rad_m"] == pytest.approx([2*np.pi/.25]*3)
    assert r["nominal_shell_width_rad_m"] == pytest.approx(2*np.pi/.25)
    assert not r["zero_mode_in_shells"]


@pytest.mark.parametrize("n", [3, 5, 33])
def test_automatic_odd_grid_preserves_cutoff(n):
    h = .2
    r = resolve_spectral_binning((n,)*3, (h,)*3)
    assert r["resolved_num_k_bins"] == n//2
    assert r["k_cutoff_rad_m"] == pytest.approx(np.pi/h)
    assert r["nominal_shell_width_rad_m"] == pytest.approx(n/(n-1)*2*np.pi/(n*h))


def test_explicit_count_on_rectangular_grid():
    r = resolve_spectral_binning((4, 6, 8), (.2, .4, .3), 7)
    assert r["policy"] == "fixed_count"
    assert r["requested_num_k_bins"] == r["resolved_num_k_bins"] == 7
    assert r["fundamental_wavenumbers_rad_m"] == pytest.approx(2*np.pi/np.array([.8, 2.4, 2.4]))
    assert r["nominal_shell_width_rad_m"] == pytest.approx(np.pi/.4/7)


@pytest.mark.parametrize("requested", [0, -1, True, 2., "32", "invalid", None])
def test_invalid_counts(requested):
    with pytest.raises(ValueError, match="num_k_bins"):
        resolve_spectral_binning((8,)*3, (1.,)*3, requested)


@pytest.mark.parametrize("shape,spacing", [((4, 6, 8), (1.,)*3), ((8,)*3, (1., 1., 2.))])
def test_auto_rejects_non_cubic_geometry(shape, spacing):
    with pytest.raises(ValueError, match="automatic spectral binning"):
        resolve_spectral_binning(shape, spacing)


@pytest.mark.parametrize("shape,spacing", [((1,)*3,(1.,)*3), ((4,4),(1.,)*3), ((4,)*3,(1.,0.,1.)),
                                          ((4,)*3,(1.,np.nan,1.)), ((4.,)*3,(1.,)*3)])
def test_invalid_geometry(shape, spacing):
    with pytest.raises(ValueError, match="three-dimensional uniform grid"):
        resolve_spectral_binning(shape, spacing)


@pytest.mark.parametrize("n", [5, 32])
def test_automatic_matches_explicit_and_preserves_zero_mode_and_full_budget(n):
    rng = np.random.default_rng(42)
    x = 4.+rng.normal(size=(n,)*3)
    u = rng.normal(size=(n,n,n,3))+[1.,2.,3.]
    h = (1./n,)*3
    for kernel, values in ((scalar_spectrum, x), (velocity_energy_spectrum, u)):
        auto = kernel(values, h, num_k_bins="auto", subtract_mean=False)
        fixed = kernel(values, h, num_k_bins=n//2, subtract_mean=False)
        finer = kernel(values, h, num_k_bins=n, subtract_mean=False)
        assert auto == fixed
        assert sum(auto["mode_count"]) == sum(finer["mode_count"])
        assert auto["accounting"]["zero_mode"] > 0
        for key in ("zero_mode", "retained", "outside_sphere", "fourier_total", "nyquist_plane_union"):
            assert auto["accounting"][key] == pytest.approx(finer["accounting"][key], rel=1e-13, abs=1e-14)
        assert np.dot(auto["density"], np.diff(auto["k_edges_rad_m"])) == pytest.approx(auto["accounting"]["retained"])
        assert auto["accounting"]["fourier_total"] == pytest.approx(auto["accounting"]["physical_quadratic_mean"])


def test_favre_and_fourier_covariance_use_same_automatic_layout():
    from cfdbenchmark.metrics.compressibility import helmholtz_covariance
    from cfdbenchmark.metrics.favre_spectrum import favre_energy_spectrum

    rng = np.random.default_rng(42)
    rho = np.exp(rng.normal(size=(8,)*3))
    u = rng.normal(size=(*rho.shape, 3)) + [1., 2., 3.]
    h = (.125,)*3
    reynolds = velocity_energy_spectrum(u, h, num_k_bins="auto")
    favre = favre_energy_spectrum(rho, u, h, num_k_bins="auto")
    helmholtz = helmholtz_covariance(u, h, num_k_bins="auto")
    assert favre == favre_energy_spectrum(rho, u, h, num_k_bins=4)
    assert helmholtz == helmholtz_covariance(u, h, num_k_bins=4)
    for name in ("k_edges_rad_m", "k_rad_m", "mode_count"):
        assert favre[name] == helmholtz[name] == reynolds[name]
    assert favre["accounting"]["zero_mode"] > 0
    assert favre["accounting"]["fourier_total"] == pytest.approx(favre["direct_fluctuation_energy_J_m3"])
    finer = favre_energy_spectrum(rho, u, h, num_k_bins=8)
    assert favre["accounting"]["zero_mode"] == finer["accounting"]["zero_mode"]
    assert favre["accounting"]["fourier_total"] == pytest.approx(finer["accounting"]["fourier_total"])
    assert helmholtz["budgets"] == helmholtz_covariance(u, h, num_k_bins=8)["budgets"]
