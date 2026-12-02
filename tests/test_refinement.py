"""B1.7 manufactured report-level tests; no fields or solver required."""

import copy
import json

import numpy as np
import pytest

from cfdbenchmark.metrics.nearest_reference import nearest_reference_diagnostics
from cfdbenchmark.metrics.refinement import (
    refine_report, spectral_band_observables, zero_mode_observables,
    validate_refinement_options,
)


def row(sid, *, mass=4., std=2., gradient=0., frac=.01, invalid=False):
    # Volume=2 m^3, bulk velocity=(3,0,0) m/s, K_total=25 J.
    integrals = {name: {"value": val} for name, val in (
        ("mass_kg", mass), ("Px_kg_m_s", 3*mass), ("Py_kg_m_s", 0.),
        ("Pz_kg_m_s", 0.), ("energy_J", 400.), ("kinetic_energy_J", 25.))}
    common = dict(k_edges_rad_m=[0., 1., 2., 3., 4.], k_rad_m=[.5, 1.5, 2.5, 3.5],
                  mode_count=[4, 0, 6, 8])
    power = [std**2*.25, 0., std**2*.25, std**2*.5]
    velocity = dict(status="ok", field_mean=[3., 0., 0.], field_unit="m/s",
                    shell_power=power, accounting={"physical_quadratic_mean": std**2}, **common)
    rho = dict(status="ok", field_unit="kg/m^3", shell_power=power, **common)
    longitudinal = [frac*x for x in power]
    diagonal = [.5*x for x in power]
    cross = [l-d for l, d in zip(longitudinal, diagonal, strict=True)]
    h = dict(status="ok", **common, curves=dict(total=power, longitudinal=longitudinal,
        transverse=[x-l for x, l in zip(power, longitudinal, strict=True)],
        longitudinal_diagonal=diagonal, longitudinal_cross=cross),
        budgets={"nyquist_sphere_raw": {"total": sum(power)},
                 "hermitian_safe_nonzero": {"dilatational_fraction": frac}})
    stats = dict(variables={"rho": {"moments": {"mean": mass/2, "std": std}}}, covariance=None)
    if invalid:
        velocity = {"status": "unavailable"}
        h = {"status": "unavailable"}
        integrals["kinetic_energy_J"]["value"] = None
    return dict(sample_id=sid, conservative={"unique": {"integrals_si": integrals,
                "bulk_velocity_m_per_s": {"value": [3., 0., 0.]}}},
                statistics=stats, multiscale={"spectra": {"rho": rho, "velocity_energy": velocity}},
                compressibility={"divcurl": {"trims": {} if invalid else {"0": {
                    "rms_divergence_s_minus_1": gradient, "rms_vorticity_s_minus_1": 100.}}},
                    "helmholtz_covariance": h})


def report(reference, generated, scales=None):
    return dict(protocol="integrated_periodic_hit_si_v1", case={"reference_scales":
        {"rho_ref": 2., "U_ref": 3.} if scales is None else scales}, grid={"volume_m3": 2.},
        options={"fields": ["rho"]}, reference={"per_sample": reference}, generated={"per_sample": generated},
        comparisons={"statistics": {"unchanged": True}, "nearest_reference": {"old": True}})


def test_constant_reference_explicit_scale_retained():
    r = {"a": {"q": 1.}, "b": {"q": 1.}}
    g = {"g": {"q": 1.2}}
    assert nearest_reference_diagnostics(r, g, features=["q"])["status"] == "unavailable"
    q = nearest_reference_diagnostics(r, g, features=["q"], scales={"q": 2.})
    assert q["normalization"]["q"]["std"] == 0
    assert q["normalization"]["q"]["scale"] == 2.
    assert q["summary"]["generated_to_reference"]["mean"] == pytest.approx(.1)
    assert q["summary"]["reference_leave_one_out"]["mean"] == 0
    assert q["summary"]["generated_to_reference"]["mean_over_reference_loo"] is None


@pytest.mark.parametrize("scale", [0., -1., np.nan, np.inf])
def test_reject_invalid_explicit_scale(scale):
    with pytest.raises(ValueError, match="explicit descriptor scales"):
        nearest_reference_diagnostics({"a": {"q": 1.}}, {"g": {"q": 2.}},
                                      features=["q"], scales={"q": scale})


def test_zero_mode_and_bulk_fluctuation_decomposition():
    q = zero_mode_observables(row("a"), 2.)
    assert q["rho"] == 2. and q["rhou"] == 6. and q["rhoE"] == 200.
    assert q["reynolds_mean_energy"] == 4.5
    assert q["reynolds_fluctuation_energy"] == 4.
    assert q["kinetic_bulk"] == 18. and q["kinetic_fluctuation"] == 7.
    assert zero_mode_observables(row("a", invalid=True), 2.)["kinetic_bulk"] is None


def test_band_sum_support_and_ratio_of_integrated_energies():
    r = row("a")
    h = r["compressibility"]["helmholtz_covariance"]
    h["curves"]["longitudinal"] = [.1, 0., .2, .8]
    h["curves"]["longitudinal_cross"] = [-.4, 0., -.3, -.2]
    values, meta = spectral_band_observables(r)
    assert values["spectrum/rho/band_0"] == 1.
    assert values["spectrum/rho/band_1"] is None
    assert values["spectrum/rho/band_2"] == 3.
    assert sum(v for k, v in values.items() if k.startswith("spectrum/rho/") and v is not None) == 4.
    assert values["fourier/dilatational_fraction/band_2"] == pytest.approx(1/3)
    assert values["fourier/cross_cancellation/band_2"] == pytest.approx(.5/1.5)
    assert meta["fourier/total/band_2"]["shell_indices"] == [2, 3]
    assert meta["fourier/total/band_2"]["mode_count"] == 14
    assert meta["fourier/total/band_2"]["support"] == "nyquist_sphere_raw"


def test_nonuniform_shell_widths_and_exact_band_edge_assignment():
    r = row("a")
    h = r["compressibility"]["helmholtz_covariance"]
    h.update(k_edges_rad_m=[0., 1., 2., 4., 8.], k_rad_m=[.5, 1.5, 3., 6.])
    values, meta = spectral_band_observables(r, band_edges=(0., .375, 1.))
    assert values["fourier/total/band_0"] == 1.
    assert values["fourier/total/band_1"] == 1.*2+2.*4
    assert meta["fourier/total/band_1"]["shell_indices"] == [2, 3]


def test_near_invariant_global_modes_do_not_dominate_other_groups():
    original = report([row("r1", mass=4.), row("r2", mass=4.+1e-11)],
                      [row("g1", mass=4.2, frac=.02, gradient=1.)])
    q = refine_report(original)
    groups = q["comparisons"]["nearest_reference"]["groups"]
    assert groups["conservation"]["normalization"]["rho"]["scale"] == 2.
    assert groups["conservation"]["normalization"]["rho"]["std"] < 1e-10
    assert all("rho/mean" not in g["normalization"] for g in groups.values())
    assert groups["fluctuations"]["summary"]["generated_to_reference"]["mean"] == 0.
    assert groups["compressibility"]["normalization"]["rms_divergence_s_minus_1"]["scale"] == 5.
    assert groups["compressibility"]["normalization"]["hermitian_safe_dilatational_fraction"]["scale"] == .05
    assert groups["compressibility"]["summary"]["generated_to_reference"]["mean"] > 0
    assert q["comparisons"]["zero_modes"]["observables"]["rho"]["wasserstein_over_physical_scale"] == pytest.approx(.05)
    assert q["comparisons"]["statistics"] is original["comparisons"]["statistics"]
    assert original["protocol"] == "integrated_periodic_hit_si_v1"
    assert original["comparisons"]["nearest_reference"] == {"old": True}
    json.dumps(q, allow_nan=False)


def test_reference_only_scales_and_missing_generated_descriptors():
    a = [row("r1", std=1.), row("r2", std=2.)]
    q = refine_report(report(a, [row("g1", std=100.), row("bad", invalid=True)]))
    p = refine_report(report(a, [row("g2", std=10000.)]))
    g = q["comparisons"]["nearest_reference"]["groups"]
    for name in g:
        assert g[name]["normalization"] == p["comparisons"]["nearest_reference"]["groups"][name]["normalization"]
    assert g["compressibility"]["generated_unavailable_ids"] == ["bad"]
    assert q["comparisons"]["spectral_bands"]["observables"]["fourier/total/band_0"]["scope"] == "available_subset"
    json.dumps(q, allow_nan=False)


def test_missing_scales_and_constant_fluctuations_remain_explicit():
    q = refine_report(report([row("a", std=0.), row("b", std=0.)], [row("g")], scales={}))
    groups = q["comparisons"]["nearest_reference"]["groups"]
    assert groups["conservation"]["status"] == "unavailable"
    assert groups["fluctuations"]["status"] == "unavailable"
    assert q["comparisons"]["zero_modes"]["observables"]["rho"]["physical_scale_si"] is None
    assert q["comparisons"]["spectral_bands"]["observables"]["spectrum/rho/band_0"]["wasserstein_1"] == 1.


def test_incompatible_spectral_band_metadata_rejected():
    r, g = row("r"), row("g")
    g["multiscale"]["spectra"]["rho"]["field_unit"] = "K"
    with pytest.raises(ValueError, match="incompatible spectral-band metadata"):
        refine_report(report([r, row("r2")], [g]))


@pytest.mark.parametrize("edges,floor", [((0., .5, .5, 1.), .05), ((.1, 1.), .05),
                                          ((0., 1.), 0.), ((0., np.nan, 1.), .05)])
def test_invalid_refinement_options(edges, floor):
    with pytest.raises(ValueError):
        validate_refinement_options(edges, floor)
