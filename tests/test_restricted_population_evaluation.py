"""Qualified B4.5c.1 population evaluation, calibration and snapshot integration."""

import json
from dataclasses import replace

import numpy as np
import pytest

from cfdbenchmark.b45 import evaluate_restricted_population
from cfdbenchmark.contracts import Case, Field, Population
from cfdbenchmark.metrics import snapshot_projected_euler_flux, snapshot_restricted_euler_flux
from test_dual_volume_snapshot import target_for
from test_filtered_favre_snapshot import physical_snapshot


def population(role, snapshots, *, split="validation"):
    records = {s.sample_id: s for s in snapshots}
    calls = []

    def load(sample_id):
        calls.append(sample_id)
        return records[sample_id]

    return Population(role, role, split, tuple(records), load), calls


def scaled(s, factor, sample_id):
    # Scale conservative density, momentum and energy together, preserving u and T.
    return replace(s, sample_id=sample_id, fields={name: Field(f.values*factor, f.unit, f.support)
                                                  for name, f in s.fields.items()})


@pytest.mark.parametrize("model", ["calorically_perfect_gas", "tabulated_ideal_gas"])
@pytest.mark.parametrize("kind", ["nested", "direct"])
def test_operator_matched_populations_and_standalone_parity(model, kind):
    r, grid = physical_snapshot("keep", model=model)
    g, _ = physical_snapshot("periodic_quotient", model=model)
    ref, rc = population("reference", [scaled(r, 1., "r1"), scaled(r, 2., "r2")])
    gen, gc = population("generated", [scaled(g, 2., "g1"), scaled(g, 1., "g2")])
    kw = dict(factors=(2,)*3) if kind == "nested" else dict(target_grid=target_for(grid))
    q = evaluate_restricted_population(ref, gen, grid, reference_policy="keep",
        generated_policy="periodic_quotient", histogram_bins=12, spatial_w1_points=16, **kw)
    assert rc == ["r1", "r2", "r1", "r2"] and gc == ["g1", "g2"]
    assert q["protocol"] == "restricted_population_si_v1"
    assert q["restriction"]["kind"] == ("nested_dual_volume_average" if kind == "nested" else "direct_dual_volume_overlap")
    assert q["reference"]["availability"]["correction"]["available_count"] == 2
    for name in ("kinetic_sgs", "tau_xx", "pressure_commutator", "flux_correction_x_rhoE"):
        v = q["comparisons"]["statistics"]["variables"][name]
        assert v["scope"] == "complete"
        assert v["spatial_wasserstein_approx"]["value"] == 0.
        assert v["histogram_total_variation"] == 0.
    fn = snapshot_restricted_euler_flux if kind == "nested" else snapshot_projected_euler_flux
    raw = fn(r, grid, policy="keep", **kw)
    row = q["reference"]["per_sample"][0]
    assert row["statistics"]["variables"]["kinetic_sgs"]["moments"]["mean"] == pytest.approx(
        raw["fields"]["kinetic_sgs"].mean())
    assert row["scalars"]["correction/groups/total_energy/rms"] == raw["report"]["correction"]["groups"]["total_energy"]["rms"]
    assert len(row["endpoint_audit"]) == 5
    assert q["generated"]["per_sample"][0]["endpoint_audit"] is None
    json.dumps(q, allow_nan=False)


def test_reference_only_bins_and_disabled_calibration():
    s, grid = physical_snapshot()
    ref, _ = population("reference", [scaled(s, 1., "r1"), scaled(s, 2., "r2")])
    gen, _ = population("generated", [scaled(s, 100., "g1")])
    kw = dict(reference_policy="periodic_quotient", generated_policy="periodic_quotient", factors=(2,)*3)
    q = evaluate_restricted_population(ref, gen, grid, histogram_bins=10, histogram_sigma=2., spatial_w1_points=0, **kw)
    v = q["calibration"]["edges_si"]["rho_bar"]
    np.testing.assert_allclose(v, np.linspace(1., 5., 11), atol=1e-14)
    h = q["generated"]["statistics"]["variables"]["rho_bar"]["histogram"]
    assert h["above"] == pytest.approx(1.)
    assert q["comparisons"]["statistics"]["variables"]["rho_bar"]["histogram_total_variation"] == pytest.approx(1.)
    ref, rc = population("reference", [replace(s, sample_id="r")])
    gen, gc = population("generated", [replace(s, sample_id="g")])
    q = evaluate_restricted_population(ref, gen, grid, histogram_bins=0, spatial_w1_points=0, **kw)
    assert rc == ["r"] and gc == ["g"] and q["calibration"]["edges_si"] == {}
    assert q["comparisons"]["statistics"]["variables"]["rho_bar"]["spatial_wasserstein_approx"] is None
    json.dumps(q, allow_nan=False)


def test_missing_energy_and_invalid_density_remain_visible():
    s, grid = physical_snapshot()
    missing = replace(s, sample_id="g1", fields={k: v for k, v in s.fields.items() if k != "rhoE"})
    rho = s.fields["rho"].values.copy(); rho[0] = -1.
    invalid = replace(s, sample_id="g2", fields={**s.fields, "rho": Field(rho, "kg/m^3", "node")})
    ref, _ = population("reference", [s])
    gen, _ = population("generated", [missing, invalid])
    q = evaluate_restricted_population(ref, gen, grid, reference_policy="periodic_quotient",
        generated_policy="periodic_quotient", target_grid=target_for(grid), histogram_bins=8, spatial_w1_points=8)
    v = q["comparisons"]["statistics"]["variables"]
    assert v["kinetic_sgs"]["scope"] == "available_subset"
    assert v["flux_correction_x_rhoE"]["scope"] == "unavailable"
    assert q["generated"]["availability"]["kinematics"]["available_count"] == 1
    assert q["generated"]["availability"]["correction"]["available_count"] == 0
    json.dumps(q, allow_nan=False)


def test_identity_preserves_exact_zero_and_skips_constant_bins():
    s, grid = physical_snapshot()
    ref, _ = population("reference", [s]); gen, _ = population("generated", [s])
    q = evaluate_restricted_population(ref, gen, grid, reference_policy="periodic_quotient",
        generated_policy="periodic_quotient", target_grid=grid, histogram_bins=8, spatial_w1_points=8)
    assert q["restriction"]["identity"]
    assert "kinetic_sgs" in q["calibration"]["skipped"]
    v = q["comparisons"]["statistics"]["variables"]["kinetic_sgs"]
    assert v["spatial_wasserstein_approx"]["value"] == 0.
    assert v["histogram_total_variation"] is None
    assert v["spatial_wasserstein_approx"]["over_reference_pooled_std"] is None
    json.dumps(q, allow_nan=False)


@pytest.mark.parametrize("defect", ["case", "eos", "split", "mesh", "policy"])
def test_incompatible_metadata_rejected(defect):
    s, grid = physical_snapshot()
    g = s
    if defect == "case":
        g = replace(s, case=replace(s.case, case_id="other"))
    elif defect == "eos":
        g = replace(s, case=Case(s.case.case_id))
    elif defect == "mesh":
        g, _ = physical_snapshot(seed=23)
    ref, _ = population("reference", [s])
    gen, _ = population("generated", [g], split="test" if defect == "split" else "validation")
    with pytest.raises(ValueError):
        evaluate_restricted_population(ref, gen, grid, reference_policy="periodic_quotient",
            generated_policy="invalid" if defect == "policy" else "periodic_quotient", factors=(2,)*3,
            histogram_bins=0, spatial_w1_points=0)


@pytest.mark.parametrize("options", [{}, {"histogram_bins": -1}, {"spatial_w1_points": True}, {"histogram_sigma": 0.}])
def test_invalid_options_rejected(options):
    s, grid = physical_snapshot()
    ref, _ = population("reference", [s]); gen, _ = population("generated", [s])
    kw = dict(factors=(2,)*3, **options) if options else {}
    with pytest.raises(ValueError):
        evaluate_restricted_population(ref, gen, grid, reference_policy="periodic_quotient",
            generated_policy="periodic_quotient", **kw)
