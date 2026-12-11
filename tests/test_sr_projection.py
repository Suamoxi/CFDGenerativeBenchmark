"""Signed controls remain separate from the original paired physical report."""

import json
from dataclasses import replace

import numpy as np
import pytest

from cfdbenchmark.contracts import CONSERVATIVE_UNITS, Field
from cfdbenchmark.metrics.sr_projection import snapshot_sr_projection_control
from cfdbenchmark.operators.restriction import PeriodicBlockRestriction
from cfdbenchmark.operators.dual_volume import PeriodicDualVolumeRestriction
from cfdbenchmark.b45_sr import evaluate_sr_consistency
from test_sr_consistency import physical, grid_for, snap, canonical, pop


@pytest.mark.parametrize("model", ["calorically_perfect_gas", "tabulated_ideal_gas"])
@pytest.mark.parametrize("kind", ["nested", "direct"])
def test_projection_controls_snapshot(model,kind):
    g,U,case=physical(model)
    if kind=="nested":
        q=PeriodicBlockRestriction.from_grid(g,factors=(2,)*3)
        kw=dict(factors=(2,)*3)
        c=canonical(q,1.05*q(U),case)
    else:
        t=grid_for((3,2,3),tuple(np.asarray(g.native_mesh.periodic_lengths)/(3,2,3)),(1.03,-2.1,.63))
        q=PeriodicDualVolumeRestriction.from_grids(g,t)
        kw=dict(target_grid=t)
        c=snap(t,1.05*q(U),case,"keep","condition")
    cp="periodic_quotient" if kind=="nested" else "keep"
    s=snap(g,U,case,"keep","draw"); before={k:v.values.copy() for k,v in s.fields.items()}
    result=snapshot_sr_projection_control(s,c,g,policy="keep",condition_policy=cp,**kw)
    r,f=result["report"],result["fields"]
    assert r["status"]=="ok" and r["raw"]["endpoint_audit"]["fine"] is not None
    assert r["raw"]["channels"]["rho"]["mismatch"]["rms"]>0.
    assert r["raw"]["thermodynamics"]["fine"]["thermodynamic_admissible"]
    for variant in ("minimum_norm_baseline","projected"):
        v=r["variants"][variant]
        assert v["endpoint_audit"]["fine"] is None
        assert v["thermodynamics"]["fine"]["thermodynamic_admissible"]
        for name in CONSERVATIVE_UNITS:
            assert v["channels"][name]["mismatch"]["rms"]<1e-8
    np.testing.assert_allclose(f["projected"]-f["minimum_norm_baseline"],f["intrinsic_residual"],atol=2e-8)
    for name in CONSERVATIVE_UNITS:
        assert abs(r["diagnostics"][name]["normalized_orthogonality_error"])<1e-11
        np.testing.assert_array_equal(s.fields[name].values,before[name])
    json.dumps(r,allow_nan=False)


def test_signed_projection_can_fail_physics_despite_matching_condition():
    g,U,case=physical()
    t=grid_for(g.shape,g.spacing,tuple(g.native_mesh.coordinates.min(0)+[.25*g.spacing[0],0.,0.]))
    q=PeriodicDualVolumeRestriction.from_grids(g,t)
    C=np.zeros((*q.coarse_shape,5)); C[...,0]=1.; C[0,...,0]=10.; C[...,4]=105000.*C[...,0]
    s=snap(g,U,case,"periodic_quotient","draw"); c=snap(t,C,case,"periodic_quotient","condition")
    r=snapshot_sr_projection_control(s,c,g,policy="periodic_quotient",condition_policy="periodic_quotient",target_grid=t)["report"]
    assert r["raw"]["thermodynamics"]["fine"]["thermodynamic_admissible"]
    assert r["raw"]["thermodynamics"]["condition"]["thermodynamic_admissible"]
    for v in r["variants"].values():
        assert v["channels"]["rho"]["mismatch"]["rms"]<1e-12
        assert v["state_audit"]["fine"]["density_invalid_fraction"]>0.
        assert not v["thermodynamics"]["fine"]["thermodynamic_admissible"]
    json.dumps(r,allow_nan=False)


def test_missing_channel_retains_raw_report_without_partial_projection():
    g,U,case=physical(); q=PeriodicBlockRestriction.from_grid(g,factors=(2,)*3)
    s=snap(g,U,case,"periodic_quotient","draw"); c=canonical(q,q(U),case)
    s=replace(s,fields={k:v for k,v in s.fields.items() if k!="rhoE"})
    r=snapshot_sr_projection_control(s,c,g,policy="periodic_quotient",condition_policy="periodic_quotient",factors=(2,)*3)
    assert r["report"]["status"]=="unavailable" and not r["fields"]
    assert r["report"]["raw"]["channels"]["rho"]["mismatch"]["rms"]==0.
    assert r["report"]["raw"]["channels"]["rhoE"]["mismatch"]["status"]=="unavailable"
    json.dumps(r["report"],allow_nan=False)


def test_projection_population_retains_original_and_unavailable_counts():
    g,U,case=physical(); q=PeriodicBlockRestriction.from_grid(g,factors=(2,)*3)
    c=canonical(q,1.05*q(U),case,"C"); s=snap(g,U,case,"periodic_quotient","good")
    bad=replace(s,sample_id="bad",fields={k:v for k,v in s.fields.items() if k!="rhoE"})
    draws,dc=pop("generated",[s,bad]); conditions,cc=pop("reference",[c])
    kw=dict(condition_ids={"good":"C","bad":"C"},policy="periodic_quotient",condition_policy="periodic_quotient",factors=(2,)*3)
    r=evaluate_sr_consistency(draws,conditions,g,projection_controls=True,**kw)
    assert dc==["good","bad"] and cc==["C"]
    control=r["signed_projection_controls"]
    assert control["available_count"]==1 and control["unavailable_count"]==1
    assert r["draw_weighted"]["rho/mismatch/rms"]["mean"]>0.
    v=control["variants"]["projected"]
    assert v["draw_weighted"]["rho/mismatch/rms"]["available_count"]==1
    assert v["draw_weighted"]["rho/mismatch/rms"]["mean"]<1e-13
    assert v["equal_condition"]["rho/mismatch/rms"]["available_count"]==1
    assert "raw" not in control["per_draw"][0]
    baseline=evaluate_sr_consistency(draws,conditions,g,**kw)
    assert "signed_projection_controls" not in baseline
    assert r["draw_weighted"]==baseline["draw_weighted"] and r["per_draw"]==baseline["per_draw"]
    json.dumps(r,allow_nan=False)
