import numpy as np
import pytest

from cfdbenchmark import Case, Field, Mesh, Population, Snapshot
from cfdbenchmark import ensemble_mean, favre_mean, integrate, spatial_mean


def mesh(weights=(1.0, 3.0)):
    return Mesh("mesh", np.array([[0, 0, 0], [1, 0, 0]]), node_weights=weights)


def test_weighted_integral_and_mean():
    q = Field(np.array([2.0, 6.0]), "Pa", "node")
    assert integrate(q, mesh()) == pytest.approx(20.0)
    assert spatial_mean(q, mesh()) == pytest.approx(5.0)
    velocity = Field(np.array([[2.0, 0, 1], [6.0, 4, 1]]), "m/s", "node")
    np.testing.assert_allclose(spatial_mean(velocity, mesh()), [5, 3, 1])


def test_favre_mean_is_not_spatial_mean():
    density = Field(np.array([1.0, 3.0]), "kg/m^3", "node")
    q = Field(np.array([2.0, 6.0]), "m/s", "node")
    assert favre_mean(q, density, mesh()) == pytest.approx(5.6)
    assert spatial_mean(q, mesh()) == pytest.approx(5.0)


def test_permutation_and_constant_preservation():
    q = Field(np.array([2.0, 6.0]), "Pa", "node")
    reversed_mesh = Mesh("permuted", mesh().coordinates[::-1], node_weights=[3, 1])
    reversed_q = Field(q.values[::-1], q.unit, q.support)
    assert integrate(reversed_q, reversed_mesh) == integrate(q, mesh())
    constant = Field(np.full(2, 7.0), "Pa", "node")
    assert spatial_mean(constant, reversed_mesh) == pytest.approx(7.0)


def test_cell_support():
    m = Mesh(
        "tet", np.eye(4, 3), cells=np.array([[0, 1, 2, 3]]),
        cell_type="tetra", cell_weights=[1/6],
    )
    q = Field(np.array([12.0]), "Pa", "cell")
    assert integrate(q, m) == pytest.approx(2.0)
    assert spatial_mean(q, m) == pytest.approx(12.0)


def test_missing_weights_not_inferred():
    m = Mesh("missing", mesh().coordinates)
    q = Field(np.ones(2), "Pa", "node")
    with pytest.raises(ValueError, match="explicit physical quadrature"):
        spatial_mean(q, m)


@pytest.mark.parametrize("weights", [[1, -1], [0, 1], [np.nan, 1], [1]])
def test_invalid_weights_rejected(weights):
    with pytest.raises(ValueError):
        mesh(weights)


def test_malformed_mesh_rejected():
    with pytest.raises(ValueError, match="finite"):
        Mesh("invalid", np.array([[0, np.nan, 0]]))
    with pytest.raises(ValueError, match="out of range"):
        Mesh("invalid", mesh().coordinates, cells=[[0, 3]], cell_type="line")
    with pytest.raises(ValueError, match="periodic lengths"):
        Mesh("invalid", mesh().coordinates, periodic_lengths=(1, 0, None))


def test_invalid_physical_values_are_preserved():
    q = Field(np.array([-1.0, np.nan]), "kg/m^3", "node")
    snap = Snapshot("invalid", mesh(), Case("case"), {"rho": q})
    assert snap.fields["rho"].values[0] == -1
    assert np.isnan(snap.fields["rho"].values[1])
    with pytest.raises(ValueError, match="finite"):
        integrate(q, mesh())


def test_snapshot_rejects_bad_support_and_units():
    with pytest.raises(ValueError, match="spatial support"):
        Snapshot("x", mesh(), Case("case"), {"rho": Field([1], "kg/m^3", "node")})
    with pytest.raises(ValueError, match="expected scalar"):
        Snapshot("x", mesh(), Case("case"), {"rho": Field([1, 1], "1", "node")})


def test_favre_rejects_nonpositive_density():
    with pytest.raises(ValueError, match="strictly positive"):
        favre_mean(Field([2, 6], "m/s", "node"), Field([1, 0], "kg/m^3", "node"), mesh())


def test_case_requires_explicit_metadata():
    assert Case("unknown").eos is None
    with pytest.raises(ValueError, match="explicit EOS"):
        Case("invalid", eos_parameters={"gamma": 1.4})
    with pytest.raises(ValueError, match="positive"):
        Case("invalid", reference_scales={"U_ref": 0})


def test_lazy_population_and_equal_realization_weighting():
    loaded = []

    def loader(sample_id):
        loaded.append(sample_id)
        n = 2 if sample_id == "a" else 8
        m = Mesh(sample_id, np.zeros((n, 3)), node_weights=np.full(n, 1/n))
        q = Field(np.full(n, 2 if sample_id == "a" else 6), "Pa", "node")
        return Snapshot(sample_id, m, Case("case"), {"p": q})

    pop = Population("reference", "reference", "validation", ("a", "b"), loader)
    assert len(pop) == 2 and loaded == []
    result = ensemble_mean(spatial_mean(s.fields["p"], s.mesh) for s in pop)
    assert result == pytest.approx(4.0)
    assert loaded == ["a", "b"]
    assert [s.sample_id for s in pop] == ["a", "b"]


def test_population_rejects_duplicate_and_mismatched_ids():
    with pytest.raises(ValueError, match="unique"):
        Population("x", "generated", "validation", ("a", "a"), lambda _: None)
    pop = Population("x", "generated", "validation", ("a",), lambda _: None)
    with pytest.raises(ValueError, match="requested snapshot"):
        next(iter(pop))


def test_ensemble_invalid_and_empty_are_not_silently_removed():
    for values in ([], [1, np.nan]):
        with pytest.raises(ValueError):
            ensemble_mean(values)
