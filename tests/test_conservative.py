"""Manufactured and legacy-reference checks for B1.2."""

import json
from dataclasses import replace

import numpy as np
import pytest

from cfdbenchmark import CONSERVATIVE_UNITS, Case, Field, Mesh, Snapshot
from cfdbenchmark.metrics import conservative_report, periodic_conservative_report
from cfdbenchmark.operators import qualify_periodic_cartesian
from test_cartesian import fixture


def state(q, weights=None, *, dimension=3, support="node", mesh=None):
    q = np.asarray(q, dtype=float)
    if mesh is None:
        mesh = Mesh("manufactured", np.zeros((len(q), dimension)), node_weights=weights)
    fields = {name: Field(q[:, i], unit, support)
              for i, (name, unit) in enumerate(CONSERVATIVE_UNITS.items())}
    return Snapshot("sample", mesh, Case("case"), fields)


def total(report, name):
    return report["integrals_si"][name]["value"]


def test_legacy_m49_constant_state_integrals_and_energy_closure():
    # Same manufactured state and scales as the upstream M49 test.
    q = np.tile([2., 3., -4., 5., 100.], (8, 1)) * [1.5, 6., 6., 6., 24.]
    r = conservative_report(state(q, np.full(8, 2/8)))
    assert r["conservative_admissible"] is True
    assert r["physical_measure"] == 2
    for name, value in zip(("mass_kg", "Px_kg_m_s", "Py_kg_m_s", "Pz_kg_m_s", "energy_J"),
                           [6, 36, -48, 60, 4800], strict=True):
        assert total(r, name) == pytest.approx(value)
    assert total(r, "kinetic_energy_J") == pytest.approx(600)
    assert total(r, "internal_energy_J") == pytest.approx(4200)
    assert total(r, "energy_J") == pytest.approx(total(r, "kinetic_energy_J") +
                                                 total(r, "internal_energy_J"))
    assert r["bulk_velocity_m_per_s"]["value"] == pytest.approx([6, -8, 10])
    json.dumps(r, allow_nan=False)


def test_weighted_invalidity_and_conditional_denominators():
    q = [[2, 2, 0, 0, 8], [-1, 0, 0, 0, 2],
         [1, 3, 0, 0, 2], [1, np.nan, 0, 0, 10]]
    r = conservative_report(state(q, [1, 2, 3, 4]))
    assert r["conservative_admissible"] is False
    f = r["fractions"]
    assert f["nonfinite_state"]["stored_fraction"] == 0.25
    assert f["nonfinite_state"]["weighted_fraction"] == 0.4
    assert f["nonpositive_density"]["weighted_fraction"] == 0.2
    assert f["conservative_state_invalid"]["stored_fraction"] == 0.75
    assert f["conservative_state_invalid"]["weighted_fraction"] == 0.9
    conditional = f["internal_energy_invalid_given_finite_state_positive_density"]
    assert conditional == {"count": 1, "denominator_count": 2, "stored_fraction": 0.5,
                           "physical_measure": 3., "denominator_measure": 4.,
                           "weighted_fraction": 0.75}
    assert r["legacy_m47_stored"] == {
        "nonfinite_state_fraction": .25,
        "nonpositive_or_nonfinite_density_fraction": .25,
        "density_or_internal_energy_invalid_fraction": .75,
        "nonpositive_internal_energy_given_finite_positive_density_fraction": .5,
    }
    assert total(r, "mass_kg") == 7
    assert total(r, "Px_kg_m_s") is None
    assert total(r, "Py_kg_m_s") == 0
    assert total(r, "energy_J") == 58
    assert total(r, "kinetic_energy_J") is None
    assert total(r, "internal_energy_J") is None
    assert r["bulk_velocity_m_per_s"]["value"] is None
    assert r["finite_minima"]["rho_e_J_m3"] == {"value": -2.5, "finite_count": 2}
    json.dumps(r, allow_nan=False)


def test_nonpositive_energy_and_exact_zero_internal_energy():
    r = conservative_report(state([[2, 2, 0, 0, 1], [1, 2, 0, 0, -1]], [1, 1]))
    assert not r["conservative_admissible"]
    assert r["fractions"]["nonpositive_total_energy_density"]["count"] == 1
    assert r["fractions"]["nonpositive_internal_energy_given_finite_state_positive_density"]["count"] == 2
    assert total(r, "internal_energy_J") == -3
    assert total(r, "kinetic_energy_J") == 3
    assert total(r, "energy_J") == 0


def test_nonfinite_density_separate_from_nonpositive_and_empty_conditional():
    r = conservative_report(state([[0, 0, 0, 0, 1], [np.inf, 0, 0, 0, 1]], [1, 3]))
    f = r["fractions"]
    assert f["nonfinite_density"]["weighted_fraction"] == .75
    assert f["nonpositive_density"]["weighted_fraction"] == .25
    assert f["density_invalid"]["weighted_fraction"] == 1
    cond = f["internal_energy_invalid_given_finite_state_positive_density"]
    assert cond["denominator_count"] == 0 and cond["denominator_measure"] == 0
    assert cond["stored_fraction"] is None and cond["weighted_fraction"] is None
    assert total(r, "mass_kg") is None and total(r, "energy_J") == 4
    json.dumps(r, allow_nan=False)


def test_missing_quadrature_does_not_remove_stored_diagnostics():
    r = conservative_report(state([[1, 0, 0, 0, 1], [-1, 0, 0, 0, 1]]))
    f = r["fractions"]["density_invalid"]
    assert f["stored_fraction"] == .5 and f["weighted_fraction"] is None
    assert r["physical_measure"] is None
    assert total(r, "mass_kg") is None
    assert r["integrals_si"]["mass_kg"]["reason"] == "physical volume weights unavailable"


def test_2d_area_not_mislabelled_as_volume():
    r = conservative_report(state([[1, 0, 0, 0, 1]], [2], dimension=2))
    assert r["measure_unit"] == "m^2"
    assert r["physical_measure"] == 2
    assert r["conservative_admissible"]
    assert all(v["value"] is None for v in r["integrals_si"].values())
    assert "three-dimensional" in r["integrals_si"]["mass_kg"]["reason"]


def test_cell_supported_state_and_missing_or_mixed_fields():
    mesh = Mesh("cells", np.eye(4, 3), cells=[[0, 1, 2, 3]], cell_type="tetra",
                cell_weights=[1/6], node_weights=np.full(4, 1/24))
    snap = state([[6, 0, 0, 0, 12]], support="cell", mesh=mesh)
    r = conservative_report(snap)
    assert r["support"] == "cell" and total(r, "mass_kg") == 1
    assert total(r, "internal_energy_J") == 2
    missing = replace(snap, fields={"rho": snap.fields["rho"]})
    assert "missing fields" in conservative_report(missing)["reason"]
    mixed = replace(snap, fields={**snap.fields, "rho": Field(np.ones(4), "kg/m^3", "node")})
    assert conservative_report(mixed)["reason"] == "mixed conservative field support"


def test_algebraic_bulk_velocity_and_invalid_density_not_clipped():
    r = conservative_report(state([[-1, 1, 0, 0, 1], [3, 3, 0, 0, 10]], [1, 1]))
    assert total(r, "mass_kg") == 2
    assert r["bulk_velocity_m_per_s"]["value"] == [2., 0., 0.]
    assert not r["conservative_admissible"] and total(r, "kinetic_energy_J") is None


def test_kinetic_diagnostic_independent_of_nonfinite_total_energy():
    r = conservative_report(state([[1, 2, 0, 0, np.nan]], [1]))
    assert total(r, "kinetic_energy_J") == 2
    assert total(r, "energy_J") is None and total(r, "internal_energy_J") is None


def test_scaled_kinetic_fallback_and_unrepresentable_derived_state():
    r = conservative_report(state([[1e308, 1e154, 0, 0, 1]], [1]))
    assert total(r, "kinetic_energy_J") == pytest.approx(.5)
    assert r["conservative_admissible"]
    bad = conservative_report(state([[1e-300, 1e300, 0, 0, 1]], [1]))
    assert not bad["conservative_admissible"]
    assert bad["fractions"]["nonfinite_internal_energy_given_finite_state_positive_density"]["count"] == 1
    assert total(bad, "kinetic_energy_J") is None
    json.dumps(bad, allow_nan=False)


def test_periodic_views_and_endpoint_defect():
    mesh, ijk = fixture()
    grid = qualify_periodic_cartesian(mesh, (5,)*3)
    q = np.tile([2., 1., 0., 0., 10.], (len(ijk), 1))
    endpoint = np.flatnonzero((ijk == 4).any(axis=1))[0]
    q[endpoint, 0] = -1
    snap = state(q, mesh=grid.native_mesh)
    r = periodic_conservative_report(snap, grid, policy="keep")
    assert r["stored"]["conservative_admissible"] is False
    assert r["unique"]["conservative_admissible"] is True
    assert r["endpoint_audit"]["rho"]["mismatched_finite_pairs"] == 1
    assert r["native_minus_unique_integrals_si"]["mass_kg"] == pytest.approx(
        -3*grid.native_mesh.node_weights[endpoint])
    assert r["native_minus_unique_integrals_si"]["kinetic_energy_J"] is None
    assert q[endpoint, 0] == -1
    q[endpoint, 0] = np.nan
    bad = periodic_conservative_report(state(q, mesh=grid.native_mesh), grid, policy="keep")
    assert bad["endpoint_audit"]["rho"]["nonfinite_pairs"] == 1
    assert bad["native_minus_unique_integrals_si"]["mass_kg"] is None
    assert total(bad["unique"], "mass_kg") == pytest.approx(2*grid.volume)
    json.dumps(bad, allow_nan=False)


@pytest.mark.parametrize("policy", ["drop_max", "periodic_quotient"])
def test_reduced_artifact_does_not_claim_observed_endpoint_agreement(policy):
    mesh, ijk = fixture()
    grid = qualify_periodic_cartesian(mesh, (5,)*3)
    q = np.tile([2., 1., 0., 0., 10.], (len(ijk), 1))
    reduced = state(grid.unique_values(q), mesh=grid.mesh_for(policy))
    r = periodic_conservative_report(reduced, grid, policy=policy)
    assert r["endpoint_audit"] is None
    assert r["native_minus_unique_integrals_si"] is None
    assert total(r["unique"], "mass_kg") == pytest.approx(2*grid.volume)


def test_wrong_periodic_mesh_order_rejected():
    mesh, ijk = fixture()
    grid = qualify_periodic_cartesian(mesh, (5,)*3)
    wrong = replace(grid.native_mesh, coordinates=grid.native_mesh.coordinates[::-1])
    snap = state(np.tile([2., 1., 0., 0., 10.], (len(ijk), 1)), mesh=wrong)
    with pytest.raises(ValueError, match="qualified mesh order"):
        periodic_conservative_report(snap, grid, policy="keep")


def test_matching_endpoints_preserve_integrals_and_weighted_invalid_fraction():
    mesh, ijk = fixture()
    grid = qualify_periodic_cartesian(mesh, (5,)*3)
    q = np.tile([2., 1., 0., 0., 10.], (len(ijk), 1))
    q[(ijk % 4 == 0).all(axis=1), 0] = -1
    r = periodic_conservative_report(state(q, mesh=grid.native_mesh), grid, policy="keep")
    for name in ("mass_kg", "Px_kg_m_s", "energy_J"):
        assert r["native_minus_unique_integrals_si"][name] == pytest.approx(0, abs=1e-14)
    a = r["stored"]["fractions"]["density_invalid"]
    b = r["unique"]["fractions"]["density_invalid"]
    assert a["weighted_fraction"] == pytest.approx(b["weighted_fraction"])
    assert a["stored_fraction"] != b["stored_fraction"]


def test_extreme_endpoint_difference_serializes_as_unavailable():
    mesh, ijk = fixture()
    grid = qualify_periodic_cartesian(mesh, (5,)*3)
    q = np.tile([2., 1., 0., 0., 10.], (len(ijk), 1))
    q[grid.retained[0], 4] = -1e308
    duplicate = np.flatnonzero((grid.full_to_unique == 0) &
                               ~np.isin(np.arange(len(ijk)), grid.retained))
    if not len(duplicate):
        duplicate = np.flatnonzero((ijk == 4).any(axis=1))[:1]
        q[grid.retained[grid.full_to_unique[duplicate[0]]], 4] = -1e308
    q[duplicate[0], 4] = 1e308
    r = periodic_conservative_report(state(q, mesh=grid.native_mesh), grid, policy="keep")
    assert r["endpoint_audit"]["rhoE"]["max_abs_finite_difference"] is None
    assert r["endpoint_audit"]["rhoE"]["max_abs_finite_difference_overflow"] is True
    json.dumps(r, allow_nan=False)
