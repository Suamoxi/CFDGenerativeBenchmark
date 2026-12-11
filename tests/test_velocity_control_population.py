"""Qualified source provenance, EOS and lazy negative-control regression."""

import json
from dataclasses import replace

import numpy as np
import pytest

from cfdbenchmark.contracts import Case, Field, CONSERVATIVE_UNITS
from cfdbenchmark.controls import snapshot_velocity_control, velocity_control_population
from test_sr_consistency import physical, snap, pop
from test_velocity_controls import waves


def reference(model="calorically_perfect_gas",policy="periodic_quotient",sid="source"):
    g,U,case=physical(model)
    u=waves(g.shape)
    rho=U[...,0]
    e=125000. if model=="tabulated_ideal_gas" else 105000.
    U[...,1:4]=rho[...,None]*u
    U[...,4]=rho*(e+.5*np.sum(u*u,axis=-1))
    s=snap(g,U,case,policy,sid)
    return g,replace(s,fields={**s.fields,"native_aux":Field(np.ones(len(s.mesh.coordinates)),"1","node")})


@pytest.mark.parametrize("model",["calorically_perfect_gas","tabulated_ideal_gas"])
@pytest.mark.parametrize("policy",["keep","drop_max","periodic_quotient"])
@pytest.mark.parametrize("options",[{"kind":"shared_phase","seed":42},{"kind":"independent_phase","seed":42},
    {"kind":"helmholtz_fraction","dilatational_fraction":1/3},{"kind":"top_hat","width_m":.25}])
def test_qualified_snapshot_eos_and_order(model,policy,options):
    g,s=reference(model,policy);before={k:f.values.copy() for k,f in s.fields.items()}
    result=snapshot_velocity_control(s,g,policy=policy,**options);r=result["report"];c=result["snapshot"]
    assert r["source_sample_id"]==s.sample_id and r["output_endpoint_policy"]=="periodic_quotient"
    assert r["thermodynamics"]["source"]["thermodynamic_admissible"]
    assert r["thermodynamics"]["control"]["thermodynamic_admissible"]
    assert r["density_max_abs_change_kg_m3"]==0.
    assert r["internal_energy_density_max_abs_change_J_m3"]<1e-9
    assert r["conservative_integral_change"]["rho"]["value"]==0.
    assert set(c.fields)==set(CONSERVATIVE_UNITS)
    np.testing.assert_array_equal(c.mesh.coordinates,g.mesh_for("periodic_quotient").coordinates)
    rho=s.fields["rho"].values if policy!="keep" else g.unique_values(s.fields["rho"].values)
    np.testing.assert_array_equal(c.fields["rho"].values,rho)
    assert (r["endpoint_audit"] is not None)==(policy=="keep")
    if options["kind"]=="helmholtz_fraction":
        assert r["velocity"]["control"]["hermitian_safe_nonzero"]["dilatational_fraction"]==pytest.approx(1/3)
    for k,f in s.fields.items():np.testing.assert_array_equal(f.values,before[k])
    assert c.provenance["velocity_control"]==r
    json.dumps(r,allow_nan=False)


def test_raw_duplicate_audit_not_manufactured_on_control():
    g,s=reference(policy="keep");e=s.fields["rhoE"].values.copy()
    e[np.setdiff1d(np.arange(len(e)),g.retained)[0]]=np.nan
    s=replace(s,fields={**s.fields,"rhoE":Field(e,"J/m^3","node")})
    result=snapshot_velocity_control(s,g,policy="keep",kind="shared_phase",seed=42)
    assert result["report"]["endpoint_audit"]["rhoE"]["nonfinite_pairs"]==1
    assert result["report"]["thermodynamics"]["source"]["thermodynamic_admissible"]
    assert np.isfinite(result["snapshot"].fields["rhoE"].values).all()


@pytest.mark.parametrize("defect",["missing_eos","missing_energy","invalid_density","invalid_thermal","wrong_policy"])
def test_source_prerequisites_not_repaired(defect):
    g,s=reference();p="periodic_quotient"
    if defect=="missing_eos":s=replace(s,case=Case(s.case.case_id))
    elif defect=="missing_energy":s=replace(s,fields={k:v for k,v in s.fields.items() if k!="rhoE"})
    elif defect=="wrong_policy":p="keep"
    else:
        name="rho" if defect=="invalid_density" else "rhoE";x=s.fields[name].values.copy();x[0]=-1.
        s=replace(s,fields={**s.fields,name:Field(x,CONSERVATIVE_UNITS[name],"node")})
    with pytest.raises(ValueError):snapshot_velocity_control(s,g,policy=p,kind="shared_phase",seed=42)


def test_lazy_population_deterministic_source_mapping():
    g,s=reference(policy="keep",sid="A");b=replace(s,sample_id="B")
    ref,calls=pop("reference",[s,b]);kw=dict(population_id="independent",policy="keep",kind="independent_phase",seed=42)
    controls=velocity_control_population(ref,g,**kw)
    assert not calls and controls.role=="generated" and controls.split==ref.split
    assert controls.sample_ids==("independent:A","independent:B")
    x=list(controls);y=list(controls)
    assert calls==["A","B","A","B"]
    for i,(a,c) in enumerate(zip(x,y)):
        assert a.provenance["source_population_id"]==ref.population_id
        assert a.provenance["velocity_control"]["source_sample_id"]==("A","B")[i]
        for name in CONSERVATIVE_UNITS:np.testing.assert_array_equal(a.fields[name].values,c.fields[name].values)
    assert x[0].provenance["velocity_control"]["control"]["seed"]!=x[1].provenance["velocity_control"]["control"]["seed"]
    assert np.max(np.abs(x[0].fields["rhou"].values-x[1].fields["rhou"].values))>.1
    ref2,_=pop("reference",[b,s]);z=list(velocity_control_population(ref2,g,**kw))
    np.testing.assert_array_equal(x[0].fields["rhou"].values,z[1].fields["rhou"].values)


def test_lazy_invalid_geometry_options_rejected_before_loading():
    g,s=reference();ref,calls=pop("reference",[s])
    with pytest.raises(ValueError):velocity_control_population(ref,g,population_id="bad",policy="periodic_quotient",kind="top_hat",width_m=1e3)
    assert not calls
