"""Manufactured domain Reynolds/Favre velocity and energy tests."""

import json
from dataclasses import replace

import numpy as np
import pytest

from cfdbenchmark.contracts import CONSERVATIVE_UNITS, Case, Field, Mesh, Snapshot
from cfdbenchmark.metrics.favre import favre_velocity_report


def snapshot(rho=(1.,3.), velocity=((1.,2.,3.),(8.,-5.,3.)), weights=(1.,2.), *, dimension=3):
    rho = np.asarray(rho, dtype=float)
    velocity = np.asarray(velocity, dtype=float)
    q = np.column_stack((rho, rho[:,None]*velocity))
    mesh = Mesh("test", np.zeros((len(rho),dimension)), node_weights=weights)
    fields = {name: Field(q[:,i], CONSERVATIVE_UNITS[name], "node")
              for i,name in enumerate(("rho","rhou","rhov","rhow"))}
    return Snapshot("s", mesh, Case("test"), fields)


def test_analytic_nonuniform_measure_density_and_covariance():
    s = snapshot()
    r = favre_velocity_report(s)
    assert r["status"] == "ok"
    assert r["physical_measure"] == 3. and r["mass_measure"] == 7.
    assert r["mean_density_kg_m3"] == pytest.approx(7/3)
    np.testing.assert_allclose(r["reynolds"]["mean"], [17/3,-8/3,3.])
    np.testing.assert_allclose(r["favre"]["mean"], [7.,-4.,3.])
    pattern = np.array([[1.,-1.,0.],[-1.,1.,0.],[0.,0.,0.]])
    np.testing.assert_allclose(r["favre"]["covariance"], 6*pattern)
    np.testing.assert_allclose(r["reynolds"]["covariance"], 98/9*pattern)
    assert r["favre"]["tke_m2_s2"] == pytest.approx(6.)
    assert r["reynolds"]["tke_m2_s2"] == pytest.approx(98/9)
    assert r["favre"]["component_moments"]["u"]["variance"] == pytest.approx(6.)
    assert r["favre"]["component_moments"]["u"]["skewness"] == pytest.approx(-5/np.sqrt(6))
    assert r["favre"]["component_moments"]["u"]["kurtosis"] == pytest.approx(31/6)
    assert r["favre"]["correlation"][2][2] is None
    np.testing.assert_allclose(r["mass_weighted_fluctuation_mean_m_per_s"],0.,atol=1e-14)
    np.testing.assert_allclose(r["turbulent_mass_flux_kg_m2_s"],[28/9,-28/9,0.],atol=1e-14)
    energy = r["kinetic_energy"]
    for key,scale in (("specific_m2_s2",1.),("mean_density_J_m3",7/3),("integrated_J",7.)):
        assert energy[key]["total"] == pytest.approx(43*scale)
        assert energy[key]["bulk"] == pytest.approx(37*scale)
        assert energy[key]["fluctuation"] == pytest.approx(6*scale)
        assert energy[key]["closure_error"] == pytest.approx(0.,abs=1e-12)
    json.dumps(r,allow_nan=False)


def test_constant_density_reynolds_equals_favre():
    r = favre_velocity_report(snapshot(rho=(4.,4.)))
    np.testing.assert_allclose(r["reynolds"]["mean"], r["favre"]["mean"])
    np.testing.assert_allclose(r["reynolds"]["covariance"],r["favre"]["covariance"])
    np.testing.assert_allclose(r["turbulent_mass_flux_kg_m2_s"],0.,atol=1e-14)


def test_uniform_velocity_has_exact_zero_fluctuation():
    r = favre_velocity_report(snapshot(velocity=((7.,-8.,9.),)*2))
    assert r["favre"]["tke_m2_s2"] == 0.
    assert r["reynolds"]["tke_m2_s2"] == 0.
    assert r["kinetic_energy"]["integrated_J"]["fluctuation"] == 0.
    assert r["favre"]["correlation"] == [[None]*3]*3
    assert r["favre"]["component_moments"]["u"]["skewness"] is None


def test_galilean_invariance_and_density_scaling():
    u = np.array([[1.,2.,3.],[8.,-5.,3.]])
    shift = np.array([40.,-90.,30.])
    a = favre_velocity_report(snapshot(velocity=u))
    b = favre_velocity_report(snapshot(rho=(7.,21.),velocity=u+shift))
    np.testing.assert_allclose(np.asarray(b["favre"]["mean"])-a["favre"]["mean"],shift)
    np.testing.assert_allclose(a["favre"]["covariance"],b["favre"]["covariance"],atol=1e-12)
    assert b["favre"]["tke_m2_s2"] == pytest.approx(a["favre"]["tke_m2_s2"])
    assert b["kinetic_energy"]["integrated_J"]["fluctuation"] == pytest.approx(7*a["kinetic_energy"]["integrated_J"]["fluctuation"])


def test_strong_bulk_weak_fluctuation_not_algebraic_remainder():
    u = ((1e10-1.,0.,0.),(1e10+1.,0.,0.))
    r = favre_velocity_report(snapshot(rho=(1.,1.),velocity=u,weights=(1.,1.)))
    specific = r["kinetic_energy"]["specific_m2_s2"]
    assert specific["fluctuation"] == .5
    assert specific["total"]-specific["bulk"] != .5
    assert abs(r["kinetic_energy"]["relative_closure_error"]) < 1e-14


def test_no_energy_or_eos_required_and_stored_velocity_not_used():
    s = snapshot()
    a = favre_velocity_report(s)
    s = replace(s, fields={**s.fields,"rhoE":Field(np.full(2,np.nan),"J/m^3","node"),
                           "u":Field(np.zeros(2),"m/s","node")})
    assert favre_velocity_report(s) == a


def test_permutation_and_quadrature_rescaling():
    a = favre_velocity_report(snapshot())
    b = favre_velocity_report(snapshot(rho=(3.,1.),velocity=((8.,-5.,3.),(1.,2.,3.)),weights=(20.,10.)))
    np.testing.assert_allclose(a["favre"]["covariance"],b["favre"]["covariance"])
    assert b["mass_measure"] == 10*a["mass_measure"]
    assert b["mean_density_kg_m3"] == pytest.approx(a["mean_density_kg_m3"])
    assert b["kinetic_energy"]["integrated_J"]["total"] == pytest.approx(10*a["kinetic_energy"]["integrated_J"]["total"])


def test_cell_supported_area_not_volume():
    s = snapshot(dimension=2)
    mesh = Mesh("cells",np.array([[0.,0.],[1.,0.],[1.,1.],[0.,1.]]),cells=[[0,1,2],[0,2,3]],
                cell_type="tri",cell_weights=[.5,.5])
    s = replace(s,mesh=mesh,fields={k:Field(v.values,v.unit,"cell") for k,v in s.fields.items()})
    r = favre_velocity_report(s)
    assert r["status"] == "ok" and r["support"] == "cell"
    assert r["measure_unit"] == "m^2" and r["mass_measure_unit"] == "kg/m"
    assert r["kinetic_energy"]["integrated_J"] is None
    assert r["mean_density_kg_m3"] == 2.


@pytest.mark.parametrize("bad", [0.,-1.,np.nan,np.inf])
def test_invalid_density_unavailable_without_dropping_points(bad):
    s = snapshot()
    s = replace(s,fields={**s.fields,"rho":Field(np.array([1.,bad]),"kg/m^3","node")})
    r = favre_velocity_report(s)
    assert r["status"] == "unavailable" and "positive density" in r["reason"]
    json.dumps(r,allow_nan=False)


def test_missing_or_mixed_support():
    s = snapshot()
    for name in ("rho","rhow"):
        r = favre_velocity_report(replace(s,fields={k:v for k,v in s.fields.items() if k != name}))
        assert r["status"] == "unavailable"
    mesh = replace(s.mesh,cells=[[0,1]],cell_type="edge")
    s = replace(s,mesh=mesh,fields={**s.fields,"rhou":Field(np.array([1.]),"kg/(m^2*s)","cell")})
    assert favre_velocity_report(s)["status"] == "unavailable"


def test_missing_quadrature_is_not_uniform_assumption():
    r = favre_velocity_report(snapshot(weights=None))
    assert r["status"] == "unavailable" and "quadrature" in r["reason"]


def test_nonfinite_velocity_and_nonrepresentable_mass():
    s = snapshot()
    bad = replace(s,fields={**s.fields,"rhou":Field(np.array([1.,np.inf]),"kg/(m^2*s)","node")})
    assert favre_velocity_report(bad)["status"] == "unavailable"
    bad = snapshot(rho=(1e308,1.),velocity=((0.,0.,0.),)*2,weights=(2.,1.))
    assert favre_velocity_report(bad)["status"] == "unavailable"
    bad = snapshot(rho=(1e-300,1.),velocity=((0.,0.,0.),)*2,weights=(1e-300,1.))
    assert favre_velocity_report(bad)["status"] == "unavailable"


def test_zero_velocity_zero_energy_and_undefined_relative_closure():
    r = favre_velocity_report(snapshot(velocity=((0.,0.,0.),)*2))
    assert r["status"] == "ok"
    assert r["kinetic_energy"]["specific_m2_s2"] == dict(total=0.,bulk=0.,fluctuation=0.,closure_error=0.)
    assert r["kinetic_energy"]["relative_closure_error"] is None
