"""Independent checks of geometric SGS bands and direct/composed operator defects."""

import json

import numpy as np
import pytest

from cfdbenchmark.metrics import hierarchical_favre_moments, hierarchical_euler_flux
from cfdbenchmark.operators.restriction import PeriodicBlockRestriction
from cfdbenchmark.operators.dual_volume import PeriodicDualVolumeRestriction
from test_dual_volume import dense_project, operator
from test_nested_euler_flux import state, pressure, direct_flux


def nested(factors=(2,2,2), middle_factors=(2,2,1)):
    a=PeriodicBlockRestriction((8,12,8),(.125,.25,.375),origin=(1.,-2.,.5),factors=factors)
    b=PeriodicBlockRestriction(a.coarse_shape,a.coarse_spacing,origin=a.coarse_origin,factors=middle_factors)
    c=PeriodicBlockRestriction(a.shape,a.spacing,origin=a.origin,
        factors=tuple(i*j for i,j in zip(factors,middle_factors,strict=True)))
    return a,b,c


def nonnested():
    a=operator((9,8,7),(5,5,4),shift=(.037,-.13,.19))
    b=operator(a.coarse_shape,(3,2,3),spacing=a.coarse_spacing,origin=a.coarse_origin,shift=(.18,.19,-.27))
    c=PeriodicDualVolumeRestriction(a.shape,a.spacing,origin=a.origin,target_shape=b.coarse_shape,
                                    target_spacing=b.coarse_spacing,target_origin=b.coarse_origin)
    return a,b,c


def raw_stress(U,Q):
    rho=U[...,0]; m=U[...,1:4]; v=m/rho[...,None]
    r=Q(rho); mb=Q(m)
    return Q(m[..., :,None]*v[...,None,:])-mb[..., :,None]*mb[...,None,:]/r[...,None,None]


@pytest.mark.parametrize("family",["nested","direct"])
@pytest.mark.parametrize("nonlinear",[False,True])
def test_independent_hierarchy_partition_and_nonlinear_identity(family,nonlinear):
    a,b,c=nested() if family=="nested" else nonnested()
    U=state(a,nonlinear=nonlinear); before=U.copy(); seen=[]
    def eos(x):
        seen.append(x.copy())
        return pressure(x,nonlinear)
    r=hierarchical_euler_flux(U,a,b,pressure=eos); f=r["fields"]; q=r["report"]
    A,B,D=((lambda x:dense_project(a,x)),(lambda x:dense_project(b,x)),(lambda x:dense_project(c,x))) if family=="direct" else (a,b,c)
    S=lambda x:B(A(x))
    Um=A(U); Us=S(U); Ud=D(U)
    assert len(seen)==4
    for actual,expected in zip(seen,(U,Um,Us,Ud),strict=True):
        np.testing.assert_allclose(actual,expected,rtol=3e-14,atol=2e-10)
    assert q["hierarchy"]["exact_nested_identity_expected"]==(family=="nested")
    assert q["physical_volume_m3"]==c.volume
    expected={"fine_band":B(raw_stress(U,A)),"middle_band":raw_stress(Um,B),
              "composed":raw_stress(U,S),"direct":raw_stress(U,D)}
    for key,tau in expected.items():
        np.testing.assert_allclose(f["tau"][key],tau,atol=2e-13,rtol=1e-12)
        np.testing.assert_allclose(f["kinetic_sgs"][key],.5*np.trace(tau,axis1=-2,axis2=-1),atol=2e-13)
        assert np.linalg.eigvalsh(f["tau"][key]).min()>=-1e-13
        assert q["kinetic_sgs"][key]["integrated_J"]==pytest.approx(c.volume*f["kinetic_sgs"][key].mean())
    assert sum(q["composed_band_energy_fractions"].values())==pytest.approx(1.,abs=2e-13)
    np.testing.assert_allclose(f["tau"]["composed_closure_error"],0.,atol=2e-13)
    np.testing.assert_allclose(f["kinetic_sgs"]["composed_closure_error"],0.,atol=2e-13)
    assert "minimum_eigenvalue_Pa" not in q["stress"]["direct_minus_composed"]
    pf,pm,ps,pd=(pressure(x,nonlinear) for x in (U,Um,Us,Ud))
    Ff,Fm,Fs,Fd=(direct_flux(x,p) for x,p in zip((U,Um,Us,Ud),(pf,pm,ps,pd),strict=True))
    expected={"fine_band":B(A(Ff)-Fm),"middle_band":B(Fm)-Fs,
              "composed":S(Ff)-Fs,"direct":D(Ff)-Fd}
    for key,flux in expected.items():
        np.testing.assert_allclose(f["flux_correction"][key],flux,atol=5e-9,rtol=2e-11)
        np.testing.assert_allclose(f["flux_correction"][key][...,0],0.,atol=2e-14)
        for group,sl in (("mass",slice(0,1)),("momentum",slice(1,4)),("total_energy",slice(4,5))):
            v=q["flux_correction"][key]["groups"][group]
            assert v["rms"]==pytest.approx(np.sqrt(np.mean(f["flux_correction"][key][...,sl]**2)))
    np.testing.assert_allclose(f["flux_correction"]["composed_closure_error"],0.,atol=3e-9)
    np.testing.assert_allclose(f["pressure_commutator"]["composed_closure_error"],0.,atol=3e-10)
    np.testing.assert_allclose(f["flux_operator_defect"]["restricted_fine_flux"],D(Ff)-S(Ff),atol=5e-9,rtol=2e-11)
    np.testing.assert_allclose(f["flux_operator_defect"]["resolved_flux"],Fd-Fs,atol=5e-9,rtol=2e-11)
    np.testing.assert_allclose(f["flux_operator_defect"]["nonlinear_identity_error"],0.,atol=1e-9)
    np.testing.assert_allclose(f["coarse_state"]["direct_minus_composed"],Ud-Us,atol=3e-9,rtol=2e-11)
    if family=="nested":
        np.testing.assert_allclose(f["tau"]["direct_minus_composed"],0.,atol=2e-13)
        np.testing.assert_allclose(f["flux_correction"]["direct_minus_composed"],0.,atol=3e-9)
    else:
        assert np.max(np.abs(f["tau"]["direct_minus_composed"]))>.01
        assert np.max(np.abs(f["flux_correction"]["direct_minus_composed"][...,4]))>1.
    if not nonlinear:
        for key in ("fine_band","middle_band","composed","direct"):
            np.testing.assert_allclose(f["pressure_commutator"][key],-.4*f["kinetic_sgs"][key],atol=3e-10)
    np.testing.assert_array_equal(U,before)
    json.dumps(q,allow_nan=False)


def test_manufactured_two_band_energy_partition():
    a=PeriodicBlockRestriction((8,2,2),(1.,1.,1.),origin=(0.,)*3,factors=(2,1,1))
    b=PeriodicBlockRestriction(a.coarse_shape,a.coarse_spacing,origin=a.coarse_origin,factors=(2,1,1))
    rho=np.full(a.shape,2.); m=np.zeros((*a.shape,3))
    m[...,0]=2*np.array([3.,-1.,1.,-3.,3.,-1.,1.,-3.])[:,None,None]
    r=hierarchical_favre_moments(rho,m,a,b)
    for k,value in (("fine_band",4.),("middle_band",1.),("composed",5.),("direct",5.)):
        np.testing.assert_array_equal(r["fields"]["kinetic_sgs"][k],value)
        np.testing.assert_array_equal(r["fields"]["tau"][k][...,0,0],2*value)
    assert r["report"]["composed_band_energy_fractions"]=={"fine_band":.8,"middle_band":.2}
    assert r["report"]["kinetic_sgs"]["composed"]["integrated_J"]==160.
    assert "flux_correction" not in r["fields"]


def test_same_origin_impulse_distinguishes_direct_and_composed():
    a=operator((8,2,2),(4,2,2),shift=(0.,)*3,spacing=(1.,)*3,origin=(0.,)*3)
    b=operator((4,2,2),(2,2,2),shift=(0.,)*3,spacing=(2.,1.,1.),origin=(0.,)*3)
    rho=np.ones(a.shape); rho[1]+=1.
    m=np.zeros((*a.shape,3)); m[1,...,0]=2.
    r=hierarchical_favre_moments(rho,m,a,b)
    f=r["fields"]
    np.testing.assert_array_equal(f["rho_bar"]["direct"][:,0,0],[1.25,1.])
    np.testing.assert_array_equal(f["rho_bar"]["composed"][:,0,0],[1.1875,1.0625])
    np.testing.assert_array_equal(f["rho_bar"]["direct_minus_composed"][:,0,0],[.0625,-.0625])
    assert f["rho_bar"]["direct_minus_composed"].mean()==0.
    np.testing.assert_allclose(f["tau"]["composed_closure_error"],0.,atol=1e-14)


@pytest.mark.parametrize("family",["nested","direct"])
def test_aligned_identity_has_exact_zero_and_no_fraction(family):
    a=PeriodicBlockRestriction((4,4,4),(.125,.25,.5),origin=(0.,)*3,factors=(1,)*3)
    if family=="direct":
        a=PeriodicDualVolumeRestriction(a.shape,a.spacing,origin=a.origin,target_shape=a.shape,
                                        target_spacing=a.spacing,target_origin=a.origin)
    U=state(a); r=hierarchical_euler_flux(U,a,a,pressure=pressure)
    for name in ("tau","kinetic_sgs","flux_correction","pressure_commutator"):
        for value in r["fields"][name].values():
            np.testing.assert_array_equal(value,0.)
    assert r["report"]["composed_band_energy_fractions"]=={"fine_band":None,"middle_band":None}
    json.dumps(r["report"],allow_nan=False)


def test_whole_period_translation_is_index_aligned():
    a,b,c=nested()
    shifted=PeriodicBlockRestriction(b.shape,b.spacing,origin=np.asarray(b.origin)+a.lengths,factors=b.factors)
    U=state(a)
    r=hierarchical_favre_moments(U[...,0],U[...,1:4],a,b)
    s=hierarchical_favre_moments(U[...,0],U[...,1:4],a,shifted)
    for key in r["fields"]["tau"]:
        np.testing.assert_array_equal(r["fields"]["tau"][key],s["fields"]["tau"][key])


def test_galilean_invariance_of_all_stress_bands():
    a,b,_=nested(); rng=np.random.default_rng(42)
    rho=rng.integers(1,5,size=a.shape)*.5
    u=rng.integers(-16,17,size=(*a.shape,3))*.125
    x=hierarchical_favre_moments(rho,rho[...,None]*u,a,b)
    y=hierarchical_favre_moments(rho,rho[...,None]*(u+[2.**16,-2.**15,2.**14]),a,b)
    for key in ("fine_band","middle_band","composed","direct"):
        np.testing.assert_allclose(x["fields"]["tau"][key],y["fields"]["tau"][key],atol=2e-10)


@pytest.mark.parametrize("defect",["shape","spacing","origin","cyclic_shift","mixed","unqualified"])
def test_incompatible_hierarchy_rejected(defect):
    a,b,_=nested(); U=state(a)
    if defect=="mixed":
        b=PeriodicDualVolumeRestriction(b.shape,b.spacing,origin=b.origin,target_shape=b.coarse_shape,
                                        target_spacing=b.coarse_spacing,target_origin=b.coarse_origin)
    elif defect=="unqualified":
        b=None
    else:
        kw=dict(shape=b.shape,spacing=b.spacing,origin=b.origin,factors=b.factors)
        if defect=="shape": kw["shape"]=(6,6,4)
        elif defect=="spacing": kw["spacing"]=tuple(1.01*np.asarray(b.spacing))
        elif defect=="origin": kw["origin"]=tuple(np.asarray(b.origin)+.01)
        else: kw["origin"]=tuple(np.asarray(b.origin)+b.spacing)
        b=PeriodicBlockRestriction(**kw)
    with pytest.raises(ValueError,match="hierarchy requires|ordered intermediate"):
        hierarchical_favre_moments(U[...,0],U[...,1:4],a,b)


@pytest.mark.parametrize("defect",["density","momentum","energy","pressure","pressure_shape","missing_eos","later_pressure"])
def test_invalid_inputs_not_repaired(defect):
    a,b,_=nested(); U=state(a)
    eos=pressure
    if defect=="density": U[...,0]=-1.
    elif defect=="momentum": U[...,1]=np.nan
    elif defect=="energy": U[...,4]=np.inf
    elif defect=="pressure": eos=lambda x:np.full(x.shape[:-1],-1.)
    elif defect=="pressure_shape": eos=lambda x:np.ones((2,2))
    elif defect=="missing_eos": eos=None
    else: eos=lambda x:pressure(x) if x.shape==U.shape else np.full(x.shape[:-1],np.nan)
    with pytest.raises(ValueError):
        hierarchical_euler_flux(U,a,b,pressure=eos)


def test_direct_overlap_recovers_nested_hierarchy_when_centers_match():
    a,b,_=nested()
    def overlap(q):
        return PeriodicDualVolumeRestriction(q.shape,q.spacing,origin=q.origin,target_shape=q.coarse_shape,
                                            target_spacing=q.coarse_spacing,target_origin=q.coarse_origin)
    U=state(a,nonlinear=True)
    x=hierarchical_euler_flux(U,a,b,pressure=lambda s:pressure(s,True))
    y=hierarchical_euler_flux(U,overlap(a),overlap(b),pressure=lambda s:pressure(s,True))
    for name in x["fields"]:
        for key in x["fields"][name]:
            np.testing.assert_allclose(x["fields"][name][key],y["fields"][name][key],atol=5e-9,rtol=2e-11)
    # Direct overlap is not declared nested solely because this case matches.
    assert not y["report"]["hierarchy"]["exact_nested_identity_expected"]


def test_signed_operator_defect_conserves_each_channel_globally():
    a,b,_=nonnested(); U=state(a,nonlinear=True)
    r=hierarchical_euler_flux(U,a,b,pressure=lambda s:pressure(s,True))
    state_defect=r["fields"]["coarse_state"]["direct_minus_composed"]
    np.testing.assert_allclose(state_defect.mean((0,1,2)),0.,atol=2e-10)
    fine_flux_defect=r["fields"]["flux_operator_defect"]["restricted_fine_flux"]
    np.testing.assert_allclose(fine_flux_defect.mean((0,1,2)),0.,atol=2e-10)
    # Resolved nonlinear flux and stress differences need not conserve their means.
    assert abs(r["report"]["flux_operator_defect"]["resolved_flux"]["groups"]["total_energy"]["rms"])>1.
    assert abs(r["report"]["kinetic_sgs"]["direct_minus_composed"]["mean"])>.001


def test_direct_intermediate_index_shift_is_rejected():
    a,b,_=nonnested()
    shifted=PeriodicDualVolumeRestriction(b.shape,b.spacing,origin=np.asarray(b.origin)+b.spacing,
        target_shape=b.coarse_shape,target_spacing=b.coarse_spacing,target_origin=b.coarse_origin)
    U=state(a)
    with pytest.raises(ValueError,match="ordered intermediate"):
        hierarchical_favre_moments(U[...,0],U[...,1:4],a,shifted)
