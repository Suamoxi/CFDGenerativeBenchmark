"""Manufactured joint distributions, physical measures and unpaired comparisons."""

import json
from dataclasses import replace

import numpy as np
import pytest

from cfdbenchmark.contracts import Case, Field, Mesh, Population, Snapshot
from cfdbenchmark.metrics.joint_statistics import (
    compare_joint_statistics, population_joint_statistics, reference_joint_bins,
    snapshot_joint_statistics, weighted_joint_histogram,
)
from cfdbenchmark.metrics.statistics import population_statistics, weighted_histogram


PAIRS = (("rho", "temperature_eos"),)
KEY = "rho|temperature_eos"
BINS = {"rho": [0., 2., 4.], "temperature_eos": [200., 300., 400.]}


def snapshot(sid="s", rho=(1., 3.), temperature=(250., 350.), weights=(1., 1.), *, case=None):
    rho, t = np.asarray(rho, float), np.asarray(temperature, float)
    mesh = Mesh("m", np.zeros((len(rho), 3)), node_weights=weights)
    return Snapshot(sid, mesh, case or Case("test"), {
        "rho": Field(rho, "kg/m^3", "node"),
        "temperature_eos": Field(t, "K", "node"),
        "pressure_eos": Field(200.*rho*t, "Pa", "node"),
    })


def population(rows, role="reference", split="validation", loader=None):
    mapping = {s.sample_id: s for s in rows}
    return Population(role, role, split, tuple(mapping), loader or mapping.__getitem__)


def report(rows, role="reference", **kwargs):
    return population_joint_statistics(population(rows, role), PAIRS, bins=BINS, **kwargs)


def test_tail_partition_edge_inclusion_and_nonuniform_density():
    x = [-1., 0., 1., 3., 4., 1., -1., 4., 3.]
    y = [0., 0., 2., 5., 6., -1., 6., -1., 0.]
    w = np.arange(1.,10.)
    r = weighted_joint_histogram(x,y,[0.,1.,3.],[0.,2.,5.],w)
    expected = np.zeros((4,4))
    for i,j,value in ((0,1,1),(1,1,2),(2,2,3),(2,2,4),(3,3,5),
                      (2,0,6),(0,3,7),(3,0,8),(2,1,9)):
        expected[i,j] += value/w.sum()
    np.testing.assert_allclose(r["mass_with_tails"],expected)
    np.testing.assert_allclose(r["density"],expected[1:-1,1:-1]/np.array([[2.,3.],[4.,6.]]))
    assert r["interior_probability"] == pytest.approx(18/45)
    assert r["outside_probability"] == pytest.approx(27/45)
    assert np.sum(r["mass_with_tails"]) == pytest.approx(1.)
    json.dumps(r,allow_nan=False)


def test_histogram_marginals_match_existing_weighted_histogram_and_numpy():
    rng = np.random.default_rng(42)
    x,y = rng.normal(size=(2,1000)); w = rng.lognormal(size=1000)
    xe,ye = [-1.,-.1,.5,1.3],[-.7,0.,.2,.9,1.6]
    r = weighted_joint_histogram(x,y,xe,ye,w)
    m = np.asarray(r["mass_with_tails"])
    for values,edges,axis in ((x,xe,1),(y,ye,0)):
        h = weighted_histogram(values,edges,w)
        np.testing.assert_allclose(m.sum(axis=axis),[h["below"],*h["mass"],h["above"]],atol=1e-14)
    expected = np.histogram2d(x,y,bins=(xe,ye),weights=w/w.sum())[0]
    np.testing.assert_allclose(m[1:-1,1:-1],expected,atol=1e-14)
    assert r["interior_probability"]+r["outside_probability"] == pytest.approx(1.)


@pytest.mark.parametrize("kind",["nan","infinity","complex","shape","unequal","zero_weight","negative_weight",
                                  "underflow_weight","repeated_edge","nonfinite_edge"])
def test_invalid_histogram_inputs(kind):
    x,y,w = np.array([1.,2.]),np.array([3.,4.]),np.array([1.,2.])
    xe,ye = [0.,3.],[0.,5.]
    if kind == "nan": x[0] = np.nan
    elif kind == "infinity": y[0] = np.inf
    elif kind == "complex": x = x.astype(complex)
    elif kind == "shape": x = x[:,None]
    elif kind == "unequal": y = y[:1]; w = None
    elif kind == "zero_weight": w[0] = 0.
    elif kind == "negative_weight": w[0] = -1.
    elif kind == "underflow_weight": w = [1e-300,1e300]
    elif kind == "repeated_edge": xe = [0.,0.]
    elif kind == "nonfinite_edge": ye = [0.,np.inf]
    with pytest.raises(ValueError):
        weighted_joint_histogram(x,y,xe,ye,w)


def test_analytic_volume_and_mass_moments_and_histogram():
    s = snapshot(weights=(1.,2.))
    r = snapshot_joint_statistics(s,PAIRS,bins=BINS)["pairs"][KEY]
    np.testing.assert_allclose(r["volume"]["mean"],[7/3,950/3])
    np.testing.assert_allclose(r["mass"]["mean"],[19/7,2350/7])
    np.testing.assert_allclose(r["volume"]["covariance"],(2/9)*np.array([[4.,200.],[200.,10000.]]))
    np.testing.assert_allclose(r["mass"]["covariance"],(6/49)*np.array([[4.,200.],[200.,10000.]]))
    assert r["volume"]["histogram"]["mass_with_tails"][1][1] == pytest.approx(1/3)
    assert r["mass"]["histogram"]["mass_with_tails"][1][1] == pytest.approx(1/7)
    assert r["mass"]["correlation"][0][1] == pytest.approx(1.)
    assert r["mass"]["units"] == ["kg/m^3","K"]


def test_default_thermodynamic_pairs_use_supplied_eos_fields():
    s = snapshot()
    r = snapshot_joint_statistics(s)
    assert set(r["pairs"]) == {"rho|pressure_eos",KEY,"pressure_eos|temperature_eos"}
    assert r["pairs"]["rho|pressure_eos"]["volume"]["mean"][1] == 130000.
    assert r["pairs"][KEY]["volume"]["histogram"] is None
    assert "common histogram edges unavailable" in r["pairs"][KEY]["volume"]["histogram_reason"]
    json.dumps(r,allow_nan=False)


def test_same_marginals_different_joint_distribution():
    a = report([snapshot("r")],measures=("volume",))
    b = report([snapshot("g",temperature=(350.,250.))],"generated",measures=("volume",))
    c = compare_joint_statistics(a,b)["pairs"][KEY]["volume"]
    assert c["histogram_scope"] == "complete" and c["scope"] == "complete"
    assert c["histogram_total_variation"] == pytest.approx(1.)
    assert c["marginal_total_variation"] == [0.,0.]
    assert c["pearson_correlation"]["mean_bias"] == pytest.approx(-2.)
    assert c["pooled_covariance_bias"][0][1] == pytest.approx(-100.)
    json.dumps(c,allow_nan=False)


def test_equal_realization_mixture_not_pooled_mass_or_node_counts():
    a = snapshot("a",rho=(1.,),temperature=(250.,),weights=(1.,))
    b = snapshot("b",rho=(3.,3.,3.),temperature=(350.,)*3,weights=(100.,)*3)
    seen = []
    data = {s.sample_id:s for s in (a,b)}
    def loader(sid):
        seen.append(sid)
        return data[sid]
    p = population([a,b],loader=loader)
    r = population_joint_statistics(p,PAIRS,bins=BINS)
    assert seen == ["a","b"]
    for measure in ("volume","mass"):
        e = r["pairs"][KEY][measure]
        assert e["histogram"]["mass_with_tails"][1][1] == pytest.approx(.5)
        assert e["histogram"]["mass_with_tails"][2][2] == pytest.approx(.5)
        assert e["mixture"]["mean"] == pytest.approx([2.,300.])
        np.testing.assert_allclose(e["mixture"]["within_snapshot_covariance"],0.)
        np.testing.assert_allclose(e["mixture"]["between_snapshot_covariance"],[[1.,50.],[50.,2500.]])
        assert r["per_sample"][0]["pairs"][KEY][measure]["correlation"][0][1] is None
        assert "histogram" not in r["per_sample"][0]["pairs"][KEY][measure]
    assert r["sample_count"] == 2


def test_reference_only_bin_calibration_and_constant_axis():
    a = snapshot("a",temperature=(300.,300.))
    b = snapshot("b",temperature=(300.,300.),rho=(2.,4.))
    stats = population_statistics(population([a,b]),("rho","temperature_eos"))
    bins, skipped = reference_joint_bins(stats,PAIRS,num_bins=8,sigma=2.)
    assert len(bins["rho"]) == 9
    mix = stats["variables"]["rho"]["mixture"]
    np.testing.assert_allclose(bins["rho"],mix["mean"]+mix["pooled_std"]*np.linspace(-2.,2.,9))
    assert set(skipped) == {"temperature_eos"}
    assert "constant" in skipped["temperature_eos"]
    ref = population_joint_statistics(population([a,b]),PAIRS,bins=bins)
    gen = population_joint_statistics(population([snapshot("g")],"generated"),PAIRS,bins=bins)
    c = compare_joint_statistics(ref,gen)["pairs"][KEY]["volume"]
    assert c["scope"] == "complete" and c["histogram_scope"] == "unavailable"
    assert c["histogram_total_variation"] is None
    assert c["pearson_correlation"]["reference"]["available_count"] == 0
    with pytest.raises(ValueError,match="reference population"):
        reference_joint_bins({**stats,"role":"generated"},PAIRS)


def test_out_of_range_states_retained_and_unequal_populations():
    a = report([snapshot("a")],measures=("volume",))
    b = report([snapshot("b",temperature=(100.,500.)),snapshot("c")],"generated",measures=("volume",))
    c = compare_joint_statistics(a,b)["pairs"][KEY]["volume"]
    assert c["histogram_total_variation"] == pytest.approx(.5)
    assert c["outside_probability"]["wasserstein_1"] == pytest.approx(.5)
    assert c["outside_probability"]["mean_bias"] == pytest.approx(.5)
    assert c["generated_total"] == 2 and c["scope"] == "complete"


def test_invalid_field_does_not_remove_points_or_unrelated_pair():
    bad = snapshot("bad",temperature=(250.,np.nan))
    bad = replace(bad,fields={**bad.fields,"pressure_eos":Field(np.array([1e5,1.1e5]),"Pa","node")})
    r = snapshot_joint_statistics(bad)
    assert r["pairs"][KEY]["volume"]["status"] == "unavailable"
    assert r["pairs"]["rho|pressure_eos"]["volume"]["status"] == "ok"
    a = report([snapshot("a"),bad])
    b = report([snapshot("g")],"generated")
    c = compare_joint_statistics(a,b)["pairs"][KEY]["volume"]
    assert c["scope"] == c["histogram_scope"] == "available_subset"
    assert c["reference_available"] == c["reference_histogram_available"] == 1
    assert c["histogram_total_variation"] == 0.
    assert a["per_sample"][1]["sample_id"] == "bad"
    assert a["per_sample"][1]["pairs"][KEY]["volume"]["status"] == "unavailable"


def test_nonpositive_density_volume_diagnostic_not_mass_weighting():
    s = snapshot(rho=(-1.,3.))
    r = snapshot_joint_statistics(s,PAIRS,bins=BINS)["pairs"][KEY]
    assert r["volume"]["status"] == "ok"
    assert r["volume"]["histogram"]["outside_probability"] == .5
    assert r["mass"]["status"] == "unavailable"
    assert "positive density" in r["mass"]["reason"]


def test_missing_fields_quadrature_and_mixed_support():
    s = snapshot()
    for bad in (replace(s,fields={"rho":s.fields["rho"]}),replace(s,mesh=replace(s.mesh,node_weights=None))):
        r = snapshot_joint_statistics(bad,PAIRS,bins=BINS)["pairs"][KEY]
        assert all(e["status"] == "unavailable" for e in r.values())
    mesh = replace(s.mesh,cells=[[0,1]],cell_type="edge")
    bad = replace(s,mesh=mesh,fields={**s.fields,"temperature_eos":Field(np.array([300.]),"K","cell")})
    assert snapshot_joint_statistics(bad,PAIRS)["pairs"][KEY]["volume"]["status"] == "unavailable"


def test_cell_supported_area_and_mass_weighting():
    s = snapshot()
    mesh = Mesh("m",np.array([[0.,0.],[1.,0.],[0.,1.],[1.,1.]]),cells=[[0,1,2],[1,2,3]],
                cell_type="tri",cell_weights=[.5,1.])
    s = replace(s,mesh=mesh,fields={k:Field(v.values,v.unit,"cell") for k,v in s.fields.items()})
    r = snapshot_joint_statistics(s,PAIRS,bins=BINS)["pairs"][KEY]
    assert r["volume"]["spatial_dimension"] == 2 and r["volume"]["support"] == "cell"
    assert r["mass"]["histogram"]["mass_with_tails"][1][1] == pytest.approx(1/7)


def test_comparison_rejects_mismatched_case_eos_split_settings_and_units():
    a = report([snapshot("a")])
    s = snapshot("b")
    for changed in (replace(s,case=Case("other")),replace(s,case=Case("test",eos="calorically_perfect_gas")),
                    replace(s,fields={**s.fields,"temperature_eos":Field(np.array([250.,350.]),"other","node")})):
        with pytest.raises(ValueError):
            compare_joint_statistics(a,report([changed],"generated"))
    for p in (population_joint_statistics(population([s],"generated",split="train"),PAIRS,bins=BINS),
              population_joint_statistics(population([s],"generated"),PAIRS,bins={}),
              report([s],"reference")):
        with pytest.raises(ValueError):
            compare_joint_statistics(a,p)


@pytest.mark.parametrize("kwargs",[dict(pairs=(("rho","rho"),)),dict(pairs=(KEY,)),dict(pairs=PAIRS+(("temperature_eos","rho"),)),
                                    dict(measures=("volume","volume")),dict(measures=("bad",)),dict(bins={"other":[0.,1.]}),
                                    dict(bins={"rho":[1.,1.]}),dict(pairs=())])
def test_invalid_settings_are_structural_errors(kwargs):
    with pytest.raises(ValueError):
        snapshot_joint_statistics(snapshot(),**kwargs)


def test_unavailable_populations_and_undefined_correlation_are_json_safe():
    s = snapshot("bad",temperature=(np.nan,np.nan))
    a,b = report([s]),report([s],"generated")
    r = compare_joint_statistics(a,b)["pairs"][KEY]["mass"]
    assert r["scope"] == r["histogram_scope"] == "unavailable"
    assert r["histogram_total_variation"] is None and r["pooled_covariance_bias"] is None
    assert r["pearson_correlation"]["reference"]["available_count"] == 0
    json.dumps((a,b,r),allow_nan=False)
