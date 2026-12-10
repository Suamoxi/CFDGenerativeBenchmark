"""Operator-matched population reductions using physical array kernels."""

import json

import numpy as np
import pytest

from cfdbenchmark.b45 import FIELD_UNITS, FIELDS, FAMILIES, SCALAR_UNITS, _row, _finalize
from cfdbenchmark.contracts import Case, Field, Mesh, Population, Snapshot
from cfdbenchmark.metrics.euler_flux import (
    restricted_euler_flux_correction, restricted_favre_moments, flux_correction_statistics,
)
from cfdbenchmark.operators.restriction import PeriodicBlockRestriction
from test_dual_volume import operator
from test_nested_euler_flux import state, pressure


def result(q, sample_id, *, seed=42, defect=None):
    U = state(q, seed=seed)
    Uc = q(U)
    mesh = Mesh("coarse", q.coordinates(coarse=True), node_weights=np.full(np.prod(q.coarse_shape), q.coarse_cell_volume),
                periodic_lengths=q.lengths)
    coarse = Snapshot(sample_id, mesh, Case("test"), {"rho": Field(Uc[..., 0].ravel(), "kg/m^3", "node")})
    unavailable = dict(status="unavailable", reason="manufactured missing prerequisite")
    report = dict(sample_id=sample_id, case_id="test", mesh_id="fine", endpoint_audit=None,
                  **{name: unavailable.copy() for name in FAMILIES})
    if defect == "kinematics":
        return dict(report=report, fields={}, coarse_snapshot=None)
    if defect == "pressure":
        fields = restricted_favre_moments(U[..., 0], U[..., 1:4], q)
        fields.update(pressure_bar=q(pressure(U)), pressure_resolved=np.full(q.coarse_shape, np.nan))
        report["filtered_pressure"] = dict(status="ok")
        report["coarse_thermodynamics"] = dict(status="ok", thermodynamic_admissible=False,
                                               fractions={"thermodynamic_state_invalid": {"weighted_fraction": 1.}})
    else:
        fields = restricted_euler_flux_correction(U, q, pressure_fine=pressure(U), pressure_coarse=pressure(Uc))
        fields["rhoE_bar"] = Uc[..., 4]
        for name in FAMILIES:
            report[name] = dict(status="ok")
        report["coarse_thermodynamics"]["thermodynamic_admissible"] = True
        report["correction"].update(flux_correction_statistics(fields["flux_correction"], q))
    report["kinematics"] = dict(status="ok", integrated_kinetic_energy_J={
        k: float(q.volume*fields[f"kinetic_{k}"].mean()) for k in ("filtered", "resolved", "sgs")})
    return dict(report=report, fields=fields, coarse_snapshot=coarse)


def population(role, ids):
    def fail(_):
        raise AssertionError("population reduction must not reload fields")
    return Population(role, role, "validation", tuple(ids), fail)


@pytest.mark.parametrize("kind", ["nested", "direct"])
def test_component_statistics_and_identical_populations(kind):
    q = (PeriodicBlockRestriction((8, 12, 8), (.125, .25, .375), origin=(1., -2., .5), factors=(2, 3, 2))
         if kind == "nested" else operator())
    ids = (("r1", "r2"), ("g1", "g2"))
    rows = []
    for group in ids:
        current = []
        for i, sample_id in enumerate(group):
            raw = result(q, sample_id, seed=42+i)
            row = _row(raw, bins={"kinetic_sgs": [.1, .2, .4]}, spatial_w1_points=32)
            variables = row["statistics"]["variables"]
            assert set(variables) == set(FIELDS) and set(row["scalars"]) == set(SCALAR_UNITS)
            assert set(row["availability"]) == set(FAMILIES)
            assert variables["tau_xy"]["moments"]["mean"] == pytest.approx(raw["fields"]["tau"][..., 0, 1].mean(), abs=1e-14)
            for name, direction, channel in (("flux_correction_z_rhou", 2, 1), ("flux_correction_x_rhoE", 0, 4),
                                              ("flux_correction_y_rho", 1, 0)):
                assert variables[name]["unit"] == FIELD_UNITS[name]
                assert variables[name]["moments"]["mean"] == pytest.approx(
                    raw["fields"]["flux_correction"][..., direction, channel].mean(), abs=1e-10)
            current.append(row)
        rows.append(current)
    report = _finalize(population("reference", ids[0]), population("generated", ids[1]), *rows)
    for name in FIELDS:
        v = report["comparisons"]["statistics"]["variables"][name]
        assert v["scope"] == "complete" and v["spatial_wasserstein_approx"]["value"] == 0.
    v = report["comparisons"]["statistics"]["variables"]["kinetic_sgs"]
    assert v["histogram_total_variation"] == 0.
    assert report["comparisons"]["scalars"]["correction/groups/total_energy/rms"]["wasserstein_1"] == 0.
    for role in ("reference", "generated"):
        h = report[role]["statistics"]["variables"]["kinetic_sgs"]["histogram"]
        assert sum(h["mass"])+h["below"]+h["above"] == pytest.approx(1.)
        assert h["above"] > 0.
        assert "per_sample" not in report[role]["statistics"]
        assert all("histogram" not in v and "spatial_w1_representatives" not in v
                   for r in report[role]["per_sample"] for v in r["statistics"]["variables"].values())
    json.dumps(report, allow_nan=False)


def test_independent_availability_and_unequal_realization_counts():
    q = operator()
    r = [_row(result(q, "r1"), spatial_w1_points=16), _row(result(q, "r2", seed=43), spatial_w1_points=16)]
    g = [_row(result(q, "g1"), spatial_w1_points=16),
         _row(result(q, "g2", seed=43, defect="pressure"), spatial_w1_points=16),
         _row(result(q, "g3", defect="kinematics"), spatial_w1_points=16)]
    v = g[1]["statistics"]["variables"]
    assert v["kinetic_sgs"]["status"] == v["pressure_bar"]["status"] == "ok"
    assert v["pressure_resolved"]["status"] == v["flux_correction_x_rhoE"]["status"] == "unavailable"
    assert g[1]["scalars"]["coarse_thermodynamics/thermodynamic_admissible"] == 0.
    assert g[1]["scalars"]["coarse_thermodynamics/fractions/thermodynamic_state_invalid/weighted_fraction"] == 1.
    expected = np.mean([x["statistics"]["variables"]["kinetic_sgs"]["moments"]["mean"] for x in g[:2]])
    report = _finalize(population("reference", ["r1", "r2"]), population("generated", ["g1", "g2", "g3"]), r, g)
    assert report["generated"]["availability"]["kinematics"]["available_count"] == 2
    assert report["generated"]["availability"]["correction"]["available_count"] == 1
    assert report["generated"]["statistics"]["variables"]["kinetic_sgs"]["mixture"]["mean"] == pytest.approx(expected)
    v = report["comparisons"]["statistics"]["variables"]
    assert v["kinetic_sgs"]["scope"] == v["flux_correction_x_rhoE"]["scope"] == "available_subset"
    assert report["comparisons"]["scalars"]["correction/groups/total_energy/rms"]["scope"] == "available_subset"
    json.dumps(report, allow_nan=False)


def test_all_unavailable_is_not_zero():
    q = operator()
    r = [_row(result(q, "r"))]
    g = [_row(result(q, "g", defect="kinematics"))]
    report = _finalize(population("reference", ["r"]), population("generated", ["g"]), r, g)
    for entry in report["comparisons"]["statistics"]["variables"].values():
        assert entry["scope"] == "unavailable" and entry["spatial_wasserstein_approx"] is None
    assert report["generated"]["availability"]["kinematics"]["available_count"] == 0
    json.dumps(report, allow_nan=False)


def test_calibration_and_sample_identity():
    q = operator()
    raw = result(q, "a")
    stats = _row(raw, calibrating=True)
    v = stats["variables"]["kinetic_sgs"]
    assert v["quantiles"] == [] and v["histogram"] is None and len(v["spatial_w1_representatives"]) == 0
    with pytest.raises(ValueError, match="sample identity"):
        _finalize(population("reference", ["b"]), population("generated", ["a"]), [_row(raw)], [_row(raw)])
