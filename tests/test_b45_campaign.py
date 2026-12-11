"""Explicit B4.5 campaign configuration and integration regression."""

import csv
import json

import numpy as np
import pytest

from cfdbenchmark.b45_campaign import nested_campaign_config


def test_nested_config_defaults_and_no_mutation():
    config={"restrictions":{"r2":{"factors":[2,2,2]}},"hierarchies":{"h":{"factors":[[2,1,1],[1,2,2]]}}}
    before=json.dumps(config)
    q=nested_campaign_config(config)
    assert q["histogram_bins"]==200 and q["spatial_w1_points"]==256
    assert q["restrictions"]["r2"]["factors"]==[2,2,2]
    assert json.dumps(config)==before


@pytest.mark.parametrize("config", [None,{}, {"unknown":1}, {"restrictions":[]},
    {"restrictions":{"":{"factors":[2,2,2]}}},
    {"restrictions":{"r":{"factors":[2,True,2]}}},
    {"restrictions":{"r":{"target_grid":"mesh"}}},
    {"hierarchies":{"h":{"factors":[2,2,2]}}},
    {"restrictions":{"same":{"factors":[2,2,2]}},"hierarchies":{"same":{"factors":[[2,2,2],[1,1,1]]}}},
    {"restrictions":{"r":{"factors":[2,2,2]}},"spatial_w1_points":-1},
    {"restrictions":{"r":{"factors":[2,2,2]}},"histogram_sigma":0.}])
def test_invalid_nested_campaign_config(config):
    with pytest.raises(ValueError):nested_campaign_config(config)


def test_campaign_actual_population_and_exports(tmp_path):
    from cfdbenchmark.b45_campaign import evaluate_b45_campaign
    from cfdbenchmark.reporting import _write_b45
    from test_sr_consistency import physical, grid_for, snap, pop

    g,U,case=physical()
    r=snap(g,U,case,"keep","reference"); t=snap(g,U,case,"periodic_quotient","generated")
    ref,rc=pop("reference",[r]); gen,gc=pop("generated",[t])
    middle=grid_for((3,3,3),tuple(np.asarray(g.native_mesh.periodic_lengths)/3),(1.03,-2.1,.63))
    target=grid_for((2,2,2),tuple(np.asarray(g.native_mesh.periodic_lengths)/2),(1.13,-1.9,.73))
    report=evaluate_b45_campaign(ref,gen,g,reference_policy="keep",generated_policy="periodic_quotient",
        restrictions={"nested":{"factors":(2,2,2)},"direct":{"target_grid":target}},
        hierarchies={"nested_h":{"factors":((2,1,1),(1,2,2))},"direct_h":{"middle_grid":middle,"target_grid":target}},
        histogram_bins=0,spatial_w1_points=8)
    assert rc==["reference"]*4 and gc==["generated"]*4
    assert [j["job_id"] for j in report["job_order"]]==["nested","direct","nested_h","direct_h"]
    for name,job in report["restrictions"].items():
        assert job["comparisons"]["statistics"]["variables"]["kinetic_sgs"]["spatial_wasserstein_approx"]["value"]==0.
    for name,job in report["hierarchies"].items():
        assert job["comparisons"]["statistics"]["variables"]["fine_band/kinetic_sgs"]["spatial_wasserstein_approx"]["value"]==0.
    _write_b45(report,tmp_path)
    for file in ("b45_scalar_comparisons.csv","b45_spatial_comparisons.csv"):
        with (tmp_path/file).open() as f:
            rows=list(csv.DictReader(f))
        assert {r["job_id"] for r in rows}=={"nested","direct","nested_h","direct_h"}
        assert all(r["unit"] for r in rows)
    json.dumps(report,allow_nan=False)


def test_all_geometry_prequalified_before_loading():
    from cfdbenchmark.b45_campaign import evaluate_b45_campaign
    from test_sr_consistency import physical, snap, pop
    g,U,case=physical(); s=snap(g,U,case,"periodic_quotient","sample")
    ref,rc=pop("reference",[s]); gen,gc=pop("generated",[s])
    with pytest.raises(ValueError):
        evaluate_b45_campaign(ref,gen,g,reference_policy="periodic_quotient",generated_policy="periodic_quotient",
            restrictions={"valid":{"factors":(2,2,2)},"invalid":{"factors":(3,2,2)}})
    assert not rc and not gc
