"""B4.5c.2b snapshot, partial availability and population regression."""

import json
from dataclasses import replace

import numpy as np
import pytest

from cfdbenchmark.contracts import Case, Field, Population, CONSERVATIVE_UNITS
from cfdbenchmark.metrics import hierarchical_euler_flux, snapshot_hierarchical_sgs
from cfdbenchmark.metrics.hierarchy_snapshot import prepare_hierarchy, _partial_partition
from cfdbenchmark.b45_hierarchy import evaluate_hierarchical_population, FIELD_UNITS, SCALAR_UNITS
from test_filtered_favre_snapshot import physical_snapshot
from test_dual_volume_snapshot import target_for, pressure


NESTED = dict(factors=((2,1,1),(1,2,2)))


def geometry(grid, kind):
    if kind == "nested":
        return NESTED
    return dict(middle_grid=target_for(grid,(3,3,3),shift=(.037,-.13,.19)),
                target_grid=target_for(grid,(2,2,2),shift=(.18,.19,-.27)))


def conservative(s, grid, policy):
    x = np.column_stack([s.fields[name].values for name in CONSERVATIVE_UNITS])
    if policy == "keep":
        x = grid.unique_values(x,require_matching_endpoints=False)
    return grid.to_grid(x,support="unique")


def population(role, snapshots, *, split="validation"):
    records = {s.sample_id:s for s in snapshots}
    calls = []
    def load(key):
        calls.append(key)
        return records[key]
    return Population(role,role,split,tuple(records),load),calls


def scaled(s, factor, sample_id):
    return replace(s,sample_id=sample_id,fields={name:Field(f.values*factor,f.unit,f.support) for name,f in s.fields.items()})


@pytest.mark.parametrize("kind",["nested","direct"])
@pytest.mark.parametrize("model",["calorically_perfect_gas","tabulated_ideal_gas"])
@pytest.mark.parametrize("policy",["keep","periodic_quotient","drop_max"])
def test_snapshot_matches_strict_array_path(kind,model,policy):
    s,g = physical_snapshot(policy,model=model)
    kw = geometry(g,kind)
    a,b,c = prepare_hierarchy(g,**kw)
    U = conservative(s,g,policy)
    expected = hierarchical_euler_flux(U,a,b,pressure=lambda x:pressure(x,model))
    actual = snapshot_hierarchical_sgs(s,g,policy=policy,**kw)
    f,r = actual["fields"],actual["report"]
    assert r["protocol"]=="hierarchy_snapshot_si_v1"
    assert r["hierarchy"]["exact_nested_identity_expected"]==(kind=="nested")
    assert all(r["thermodynamics"][k]["thermodynamic_admissible"] for k in ("fine","middle","composed","direct"))
    for name in ("tau","kinetic_sgs","pressure_commutator","flux_correction","flux_operator_defect"):
        assert set(f[name])==set(expected["fields"][name])
        for part,x in f[name].items():
            np.testing.assert_allclose(x,expected["fields"][name][part],atol=2e-8,rtol=2e-11)
    for i,name in enumerate(CONSERVATIVE_UNITS):
        np.testing.assert_allclose(f["state_defect"][name],expected["fields"]["coarse_state"]["direct_minus_composed"][...,i],atol=2e-9)
        for level in ("composed","direct"):
            coarse=actual["coarse_snapshots"][level]
            assert coarse.provenance["hierarchy_level"]==level
            np.testing.assert_allclose(coarse.fields[name].values,expected["fields"]["coarse_state"][level][...,i].ravel(),atol=2e-9)
    np.testing.assert_allclose(actual["coarse_mesh"].coordinates,c.coordinates(coarse=True))
    assert actual["coarse_mesh"].node_weights.sum()==pytest.approx(c.volume)
    assert (r["endpoint_audit"] is not None)==(policy=="keep")
    json.dumps(r,allow_nan=False)


def test_invalid_fine_pressure_does_not_remove_middle_band():
    s,g=physical_snapshot()
    e=s.fields["rhoE"].values.copy(); e[0]=0.
    s=replace(s,fields={**s.fields,"rhoE":Field(e,"J/m^3","node")})
    result=snapshot_hierarchical_sgs(s,g,policy="periodic_quotient",**NESTED)
    r,f=result["report"],result["fields"]
    assert r["availability"]["kinematics"]["status"]=="ok"
    assert not r["thermodynamics"]["fine"]["thermodynamic_admissible"]
    assert r["availability"]["pressure/fine"]["status"]=="unavailable"
    assert set(f["flux_correction"])=={"middle_band"}
    assert set(f["pressure_commutator"])=={"middle_band"}
    assert "resolved_flux" in f["flux_operator_defect"]
    json.dumps(r,allow_nan=False)


@pytest.mark.parametrize("defect",["missing_eos","missing_energy","nonfinite_energy","negative_density"])
def test_partial_availability_and_raw_audit(defect):
    s,g=physical_snapshot()
    if defect=="missing_eos": s=replace(s,case=Case(s.case.case_id))
    elif defect=="missing_energy": s=replace(s,fields={k:v for k,v in s.fields.items() if k!="rhoE"})
    elif defect=="nonfinite_energy":
        e=s.fields["rhoE"].values.copy(); e[0]=np.nan
        s=replace(s,fields={**s.fields,"rhoE":Field(e,"J/m^3","node")})
    else:
        rho=s.fields["rho"].values.copy(); rho[0]=-1.
        s=replace(s,fields={**s.fields,"rho":Field(rho,"kg/m^3","node")})
    result=snapshot_hierarchical_sgs(s,g,policy="periodic_quotient",**NESTED)
    r,f=result["report"],result["fields"]
    assert (r["availability"]["kinematics"]["status"]=="ok")== (defect!="negative_density")
    assert "direct" not in f["flux_correction"]
    if defect=="nonfinite_energy":
        assert r["availability"]["source/rhoE"]["status"]=="unavailable"
        assert not r["thermodynamics"]["fine"]["thermodynamic_admissible"]
    if defect in ("missing_energy","nonfinite_energy"):
        assert "rhoE" not in f["state_defect"]
        assert "rhoE" not in result["coarse_snapshots"]["direct"].fields
    json.dumps(r,allow_nan=False)


def test_tabulated_outside_table_preserves_linear_flux_defect():
    s,g=physical_snapshot(model="tabulated_ideal_gas",hot=True)
    result=snapshot_hierarchical_sgs(s,g,policy="periodic_quotient",**NESTED)
    r,f=result["report"],result["fields"]
    assert r["thermodynamics"]["fine"]["thermodynamic_admissible"]
    assert not r["thermodynamics"]["middle"]["thermodynamic_admissible"]
    assert r["availability"]["kinematics"]["status"]=="ok"
    assert "restricted_fine_flux" in f["flux_operator_defect"]
    assert not f["flux_correction"] and not f["pressure_commutator"]
    json.dumps(r,allow_nan=False)


def test_missing_middle_does_not_suppress_direct_or_composed():
    x=np.arange(8.).reshape(2,2,2)
    parts,availability=_partial_partition(lambda a:a,x,None,x,None,x+1.,x-2.,x-3.)
    assert set(parts)=={"composed","direct","direct_minus_composed"}
    np.testing.assert_array_equal(parts["direct_minus_composed"],2.)
    assert availability["fine_band"]["status"]=="unavailable"
    assert availability["direct"]["status"]=="ok"


def test_endpoint_audit_does_not_repair_or_drop_valid_unique_support():
    s,g=physical_snapshot("keep")
    first=snapshot_hierarchical_sgs(s,g,policy="keep",**NESTED)
    e=s.fields["rhoE"].values.copy(); e[np.setdiff1d(np.arange(len(e)),g.retained)[0]]=np.nan
    s=replace(s,fields={**s.fields,"rhoE":Field(e,"J/m^3","node")})
    second=snapshot_hierarchical_sgs(s,g,policy="keep",**NESTED)
    assert second["report"]["endpoint_audit"]["rhoE"]["nonfinite_pairs"]==1
    np.testing.assert_array_equal(first["fields"]["flux_correction"]["direct"],second["fields"]["flux_correction"]["direct"])


@pytest.mark.parametrize("kind",["nested","direct"])
def test_population_reference_calibration_and_unpaired_parity(kind):
    s,g=physical_snapshot("keep")
    t,_=physical_snapshot("periodic_quotient")
    ref,rc=population("reference",[scaled(s,1.,"r1"),scaled(s,2.,"r2")])
    gen,gc=population("generated",[scaled(t,2.,"g1"),scaled(t,1.,"g2")])
    q=evaluate_hierarchical_population(ref,gen,g,reference_policy="keep",generated_policy="periodic_quotient",
        histogram_bins=12,spatial_w1_points=16,**geometry(g,kind))
    assert rc==["r1","r2","r1","r2"] and gc==["g1","g2"]
    assert q["protocol"]=="hierarchy_population_si_v1" and len(FIELD_UNITS)==150
    assert set(q["scalar_units"])==set(SCALAR_UNITS)
    for name in ("fine_band/kinetic_sgs","direct/tau_xx","composed/flux_x_rhoE","state_defect/rho"):
        v=q["comparisons"]["statistics"]["variables"][name]
        assert v["scope"]=="complete" and v["spatial_wasserstein_approx"]["value"]==0.
        if v["histogram_total_variation"] is not None: assert v["histogram_total_variation"]==0.
    assert q["comparisons"]["scalars"]["kinetic_sgs/composed/integrated_J"]["wasserstein_1"]==0.
    assert q["generated"]["availability"]["flux_correction/direct"]["available_count"]==2
    for role in ("reference","generated"):
        assert "per_sample" not in q[role]["statistics"]
        assert all("histogram" not in v and "spatial_w1_representatives" not in v
                   for row in q[role]["per_sample"] for v in row["statistics"]["variables"].values())
    json.dumps(q,allow_nan=False)


def test_population_partial_availability_and_no_calibration():
    s,g=physical_snapshot()
    bad=replace(s,sample_id="bad",fields={k:v for k,v in s.fields.items() if k!="rhoE"})
    ref,rc=population("reference",[s]); gen,gc=population("generated",[replace(s,sample_id="valid"),bad])
    q=evaluate_hierarchical_population(ref,gen,g,reference_policy="periodic_quotient",generated_policy="periodic_quotient",
        histogram_bins=0,spatial_w1_points=0,**NESTED)
    assert rc==[s.sample_id] and gc==["valid","bad"]
    v=q["comparisons"]["statistics"]["variables"]
    assert v["fine_band/kinetic_sgs"]["scope"]=="complete"
    assert v["direct/flux_x_rhoE"]["scope"]=="available_subset"
    assert v["direct/flux_x_rhoE"]["spatial_wasserstein_approx"] is None
    assert q["calibration"]["edges_si"]=={}
    json.dumps(q,allow_nan=False)


def test_population_calibration_does_not_see_generated_outlier():
    s,g=physical_snapshot()
    ref,_=population("reference",[scaled(s,1.,"r1"),scaled(s,2.,"r2")])
    gen,_=population("generated",[scaled(s,100.,"g1")])
    q=evaluate_hierarchical_population(ref,gen,g,reference_policy="periodic_quotient",generated_policy="periodic_quotient",
        histogram_bins=10,histogram_sigma=2.,spatial_w1_points=0,**NESTED)
    edges=q["calibration"]["edges_si"]["fine_band/kinetic_sgs"]
    np.testing.assert_allclose(edges,np.linspace(.375,1.875,11),atol=1e-12)
    h=q["generated"]["statistics"]["variables"]["fine_band/kinetic_sgs"]["histogram"]
    assert h["above"]==pytest.approx(1.)
    assert q["comparisons"]["statistics"]["variables"]["fine_band/kinetic_sgs"]["histogram_total_variation"]==pytest.approx(1.)


@pytest.mark.parametrize("defect",["case","eos","split","mesh","policy","geometry"])
def test_structural_metadata_mismatch_rejected(defect):
    s,g=physical_snapshot(); t=s; kw=NESTED
    if defect=="case": t=replace(s,case=replace(s.case,case_id="other"))
    elif defect=="eos": t=replace(s,case=Case(s.case.case_id))
    elif defect=="mesh": t,_=physical_snapshot(seed=23)
    elif defect=="geometry": kw={**NESTED,"target_grid":target_for(g)}
    ref,_=population("reference",[s]); gen,_=population("generated",[t],split="test" if defect=="split" else "validation")
    with pytest.raises(ValueError):
        evaluate_hierarchical_population(ref,gen,g,reference_policy="periodic_quotient",
            generated_policy="bad" if defect=="policy" else "periodic_quotient",histogram_bins=0,spatial_w1_points=0,**kw)
