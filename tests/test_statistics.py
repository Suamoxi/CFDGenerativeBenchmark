"""Manufactured weighted statistics, mixtures and distribution comparisons."""

import json
from dataclasses import replace

import numpy as np
import pytest

from cfdbenchmark import Case, Field, Mesh, Population, Snapshot
from cfdbenchmark.metrics import (
    compare_global_integrals, compare_population_statistics, compare_scalar_observations,
    conservative_report, population_statistics, snapshot_statistics, wasserstein_1d,
    weighted_covariance, weighted_histogram, weighted_moments, weighted_quantiles,
)
from test_conservative import state


def sample(sid, q, weights, *, unit="Pa", case="case"):
    return Snapshot(sid, Mesh(sid, np.zeros((len(q), 3)), node_weights=weights),
                    Case(case), {"q": Field(q, unit, "node")})


def population(rows, role="reference"):
    mapping = {s.sample_id: s for s in rows}
    return Population(role, role, "validation", tuple(mapping), mapping.__getitem__)


def test_weighted_moments_quantiles_and_constant():
    r = weighted_moments([0, 4], [1, 3])
    assert r["mean"] == pytest.approx(3)
    assert r["variance"] == pytest.approx(3)
    assert r["skewness"] == pytest.approx(-2/np.sqrt(3))
    assert r["kurtosis"] == pytest.approx(7/3)
    np.testing.assert_array_equal(weighted_quantiles([4, 0], [0, .25, .26, 1], [3, 1]),
                                  [0, 0, 4, 4])
    constant = weighted_moments([1e308]*3, [1, 2, 4])
    assert constant["variance"] == 0 and constant["skewness"] is None
    assert constant["kurtosis"] is None


def test_weighted_histogram_includes_right_edge_and_tails():
    h = weighted_histogram([-2, 0, 1, 3, 5], [0, 1, 3], [1, 2, 3, 4, 5])
    np.testing.assert_allclose(h["mass"], [2/15, 7/15])
    np.testing.assert_allclose(h["density"], [2/15, 7/30])
    assert h["below"] == pytest.approx(1/15)
    assert h["above"] == pytest.approx(5/15)
    assert sum(h["mass"])+h["below"]+h["above"] == pytest.approx(1)


def test_weighted_wasserstein_unequal_and_translation():
    assert wasserstein_1d([0, 4], [2], [1, 3]) == pytest.approx(2)
    assert wasserstein_1d([0, 4], [0, 4], [1, 3], [3, 1]) == pytest.approx(2)
    assert wasserstein_1d([1, 1, 3], [1, 3], [1, 2, 3], [1, 1]) == pytest.approx(0)
    assert wasserstein_1d([0, 2, 3], [5, 7, 8]) == pytest.approx(5)
    assert wasserstein_1d([-1e308, 1e308], [-1e308, 1e308]) == 0


@pytest.mark.parametrize("values,weights", [([], None), ([1, np.nan], None),
                                            ([1, 2], [1, 0]), ([1, 2], [1]),
                                            ([1+2j], None)])
def test_reject_invalid_empirical_measures(values, weights):
    with pytest.raises(ValueError):
        weighted_moments(values, weights)
    with pytest.raises(ValueError):
        wasserstein_1d(values, [0], weights)


def test_invalid_edges_and_quantiles():
    with pytest.raises(ValueError):
        weighted_quantiles([1, 2], [1.01])
    with pytest.raises(ValueError):
        weighted_histogram([1, 2], [1, 1, 2])


def test_covariance_weighted_and_constant_component():
    c = weighted_covariance([[0, 1, 7], [4, -7, 7]], [1, 3])
    np.testing.assert_allclose(c["covariance"], [[3, -6, 0], [-6, 12, 0], [0, 0, 0]])
    np.testing.assert_allclose(np.array(c["correlation"])[:2, :2].astype(float), [[1, -1], [-1, 1]])
    assert c["correlation"][2] == [None]*3


def test_raw_and_derived_velocity_separate_availability():
    s = state([[1, 2, 4, 6, 100], [2, 8, 0, 4, 100]], [1, 3])
    r = snapshot_statistics(s, ("rho", "u", "v", "pressure"))
    assert r["variables"]["u"]["moments"]["mean"] == pytest.approx(3.5)
    assert r["variables"]["v"]["moments"]["mean"] == pytest.approx(1)
    assert r["variables"]["pressure"]["status"] == "unavailable"
    assert r["covariance"]["status"] == "unavailable"
    bad = state([[-1, 2, 0, 0, 10], [2, 1, 0, 0, 10]], [1, 3])
    r = snapshot_statistics(bad, ("rho", "rhou", "u"))
    assert r["variables"]["rho"]["moments"]["mean"] == pytest.approx(1.25)
    assert r["variables"]["u"]["status"] == "unavailable"
    assert r["variables"]["rhou"]["status"] == "ok"
    json.dumps(r, allow_nan=False)


def test_missing_quadrature_is_not_uniform_assumption():
    s = sample("a", [2, 3], None)
    r = snapshot_statistics(s, ("q",))
    assert "explicit physical quadrature" in r["variables"]["q"]["reason"]


def test_population_variance_mixture_and_covariance_unequal_nodes():
    a = sample("a", [0, 4], [1, 3])
    b = sample("b", [5]*8, [1]*8)
    rows = [replace(s, fields={**s.fields, "r": Field(2*s.fields["q"].values, "Pa", "node")})
            for s in (a, b)]
    p = population_statistics(population(rows), ("q", "r"), bins={"q": [0, 2, 4, 6]})
    m = p["variables"]["q"]["mixture"]
    assert m == pytest.approx(dict(mean=4, within_snapshot_variance=1.5,
                                   between_snapshot_variance=1, pooled_variance=2.5,
                                   pooled_std=np.sqrt(2.5)))
    np.testing.assert_allclose(p["variables"]["q"]["histogram"]["mass"], [.125, 0, .875])
    np.testing.assert_allclose(p["covariance"]["mixture"]["pooled_covariance"],
                               [[2.5, 5], [5, 10]])
    assert p["variables"]["q"]["snapshot_statistics"]["kurtosis"]["available_count"] == 1
    json.dumps(p, allow_nan=False)


def test_available_subset_and_exact_descriptor_comparisons():
    ref = population_statistics(population([sample("a", [0, 2], [1, 1]),
                                            sample("b", [np.nan, 1], [1, 1])]), ("q",),
                                bins={"q": [0, 1, 2]}, spatial_w1_points=4)
    gen = population_statistics(population([sample("g", [1, 3], [1, 1])], "generated"),
                                ("q",), bins={"q": [0, 1, 2]}, spatial_w1_points=4)
    c = compare_population_statistics(ref, gen)
    v = c["variables"]["q"]
    assert v["scope"] == "available_subset"
    assert v["spatial_wasserstein_approx"]["value"] == pytest.approx(1)
    assert v["spatial_wasserstein_approx"]["over_reference_pooled_std"] == pytest.approx(1)
    assert v["histogram_total_variation"] == pytest.approx(.5)
    assert v["snapshot_comparisons"]["mean"]["reference"]["unavailable_count"] == 1
    assert v["snapshot_comparisons"]["mean"]["wasserstein_1"] == pytest.approx(1)
    assert v["snapshot_comparisons"]["mean"]["wasserstein_over_reference_std"] is None
    assert c["covariance"]["scope"] == "available_subset"
    assert c["covariance"]["pooled_covariance_bias"] == [[0.]]
    json.dumps(c, allow_nan=False)


def test_comparison_rejects_mixed_units_cases_and_bins():
    a = population_statistics(population([sample("a", [0, 2], [1, 1])]), ("q",),
                              bins={"q": [0, 1, 2]})
    for options, match in [(dict(unit="K"), "metadata"), (dict(case="different"), "case")]:
        b = population_statistics(population([sample("b", [1, 3], [1, 1], **options)], "generated"),
                                  ("q",), bins={"q": [0, 1, 2]})
        with pytest.raises(ValueError, match=match):
            compare_population_statistics(a, b)
    b = population_statistics(population([sample("b", [1, 3], [1, 1])], "generated"),
                              ("q",), bins={"q": [0, 3]})
    with pytest.raises(ValueError, match="metadata"):
        compare_population_statistics(a, b)


def test_completely_unavailable_observable_and_global_integrals():
    c = compare_scalar_observations([None, None], [1, 2])
    assert c["scope"] == "unavailable" and c["wasserstein_1"] is None
    r = conservative_report(state([[2, 0, 0, 0, 10]], [2]))
    g = conservative_report(state([[3, 0, 0, 0, 10]], [2]))
    b = conservative_report(replace(state([[np.nan, 0, 0, 0, 10]], [2]), sample_id="other"))
    mass = compare_global_integrals([r], [g, b])["integrals_si"]["mass_kg"]
    assert mass["wasserstein_1"] == pytest.approx(2)
    assert mass["scope"] == "available_subset"
    assert mass["generated"]["unavailable_count"] == 1


def test_population_midpoint_approximation_preserves_equal_realization_weights():
    a = population_statistics(population([sample("a", [0], [1]), sample("b", [4]*9, [1]*9)]),
                              ("q",), spatial_w1_points=8)
    b = population_statistics(population([sample("g", [0], [1])], "generated"),
                              ("q",), spatial_w1_points=8)
    assert compare_population_statistics(a, b)["variables"]["q"]["spatial_wasserstein_approx"]["value"] == pytest.approx(2)
