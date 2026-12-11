"""Manufactured spectral and conservative negative-control verification."""

import numpy as np
import pytest

from cfdbenchmark.controls import velocity_control, conservative_velocity_control


AXES = (0,1,2)


def fft(u):
    return np.fft.fftn(u-u.mean(axis=AXES),axes=AXES,norm="ortho")/np.sqrt(np.prod(u.shape[:3]))


def spectrum(u,h):
    """Independent continuous-symbol safe-support energy oracle."""
    a=fft(u)
    k=np.stack(np.meshgrid(*(2*np.pi*np.fft.fftfreq(n,d=dx) for n,dx in zip(u.shape[:3],h)),indexing="ij"),axis=-1)
    k2=np.sum(k*k,axis=-1)
    safe=k2>0.
    for i,n in enumerate(u.shape[:3]):
        if n%2==0:
            index=[slice(None)]*3;index[i]=n//2;safe[tuple(index)]=False
    a_safe=a[safe]; k_safe=k[safe]
    energy=.5*np.sum(np.abs(a_safe)**2)
    long=.5*np.sum(np.abs(np.sum(a_safe*k_safe,axis=-1))**2/k2[safe])
    return a,safe,energy,long


def waves(shape=(8,8,8)):
    x,y,z=np.meshgrid(*(2*np.pi*np.arange(n)/n for n in shape),indexing="ij")
    u=np.stack((2*np.sin(x+y)+.5*np.cos(x),-2*np.sin(x+y)+.75*np.cos(y),.5*np.sin(z)),axis=-1)
    return u+np.array([3.,-4.,2.])


@pytest.mark.parametrize("shape",[(8,6,4),(7,5,9),(8,7,5)])
@pytest.mark.parametrize("kind",["shared_phase","independent_phase"])
def test_phase_preserves_every_component_power_and_mean(shape,kind):
    u=np.random.default_rng(42).normal(size=(*shape,3))+[1.,2.,-3.]
    before=u.copy();h=(.125,.25,.375)
    a=fft(u);v=velocity_control(u,h,kind=kind,seed=12);b=fft(v)
    np.testing.assert_allclose(np.abs(b)**2,np.abs(a)**2,atol=2e-15,rtol=2e-12)
    np.testing.assert_allclose(v.mean(AXES),u.mean(AXES),atol=2e-14)
    np.testing.assert_array_equal(v,velocity_control(u,h,kind=kind,seed=12))
    assert np.max(np.abs(v-velocity_control(u,h,kind=kind,seed=13)))>.1
    assert np.max(np.abs(v-u))>.1
    if kind=="shared_phase":
        np.testing.assert_allclose(b[..., :,None]*b.conj()[...,None,:],a[..., :,None]*a.conj()[...,None,:],atol=2e-15,rtol=2e-12)
        _,_,e,l=spectrum(u,h);_,_,f,m=spectrum(v,h)
        np.testing.assert_allclose([e,l],[f,m],atol=2e-14)
    else:
        assert np.max(np.abs(b[...,0]*b[...,1].conj()-a[...,0]*a[...,1].conj()))>1e-4
    np.testing.assert_array_equal(u,before)
    assert not np.shares_memory(u,v)


def test_independent_phase_breaks_solenoidal_cross_component_cancellation():
    n=9;x,y,z=np.meshgrid(*(2*np.pi*np.arange(n)/n for _ in range(3)),indexing="ij")
    w=np.sin(x+y)+.8*np.cos(2*x+2*y)+.6*np.sin(x+y+z)
    u=np.stack((w,-w,np.zeros_like(w)),axis=-1)
    h=(1.,)*3
    _,_,e,l=spectrum(u,h);assert l/e<1e-28
    s=velocity_control(u,h,kind="shared_phase",seed=42)
    d=velocity_control(u,h,kind="independent_phase",seed=42)
    _,_,es,ls=spectrum(s,h);_,_,ed,ld=spectrum(d,h)
    assert es==pytest.approx(e) and ed==pytest.approx(e)
    assert ls/es<1e-28 and ld/ed>.1


@pytest.mark.parametrize("kind",["shared_phase","independent_phase"])
def test_phase_constant_fields_preserved(kind):
    u=np.broadcast_to([.1,2.,-3.],(5,6,7,3)).copy()
    np.testing.assert_array_equal(velocity_control(u,(1.,)*3,kind=kind,seed=42),u)


@pytest.mark.parametrize("shape",[(8,8,8),(9,9,9),(8,7,6)])
@pytest.mark.parametrize("fraction",[0.,1/3,1.])
def test_target_helmholtz_fraction_keeps_safe_energy_mean_and_excluded_modes(shape,fraction):
    rng=np.random.default_rng(42);u=rng.normal(size=(*shape,3))+[3.,-4.,2.];h=(.125,.25,.375)
    a,safe,e,l=spectrum(u,h)
    v=velocity_control(u,h,kind="helmholtz_fraction",dilatational_fraction=fraction)
    b,_,f,m=spectrum(v,h)
    assert f==pytest.approx(e,rel=2e-14)
    assert m/f==pytest.approx(fraction,abs=2e-14)
    np.testing.assert_allclose(a[~safe],b[~safe],atol=2e-14)
    np.testing.assert_allclose(u.mean(AXES),v.mean(AXES),atol=2e-14)
    assert .5*np.mean(np.sum((v-v.mean(AXES))**2,axis=-1))==pytest.approx(.5*np.mean(np.sum((u-u.mean(AXES))**2,axis=-1)),rel=2e-14)


@pytest.mark.parametrize("kind",["constant","nyquist","pure_solenoidal","pure_dilatational"])
def test_no_injection_or_roundoff_amplification(kind):
    shape=(8,6,4);u=np.zeros((*shape,3));x=np.arange(shape[0])[:,None,None]
    if kind=="constant":u[...,0]=1.
    elif kind=="nyquist":u[...,0]=(-1.)**x
    elif kind=="pure_solenoidal":u[...,1]=np.sin(2*np.pi*x/shape[0])
    else:u[...,0]=np.sin(2*np.pi*x/shape[0])
    with pytest.raises(ValueError):velocity_control(u,(1.,)*3,kind="helmholtz_fraction",dilatational_fraction=1/3)
    if kind in ("pure_solenoidal","pure_dilatational"):
        v=velocity_control(u,(1.,)*3,kind="helmholtz_fraction",dilatational_fraction=float(kind=="pure_dilatational"))
        np.testing.assert_allclose(v,u,atol=2e-15)


def test_top_hat_known_transfer_multiplier():
    n=8;x=np.arange(n)[:,None,None];u=np.zeros((n,n,n,3))
    u[...,0]=3+np.cos(2*np.pi*x/n);u[...,1]=(-1.)**x
    v=velocity_control(u,(1.,)*3,kind="top_hat",width_m=2.)
    np.testing.assert_allclose(v[...,0],np.broadcast_to(3+(.5+.5*np.cos(2*np.pi/n))*np.cos(2*np.pi*x/n),(n,)*3),atol=2e-15)
    np.testing.assert_array_equal(v[...,1],0.)
    np.testing.assert_allclose(v.mean(AXES),u.mean(AXES),atol=2e-15)
    np.testing.assert_array_equal(velocity_control(u,(1.,)*3,kind="top_hat",width_m=1.),u)


@pytest.mark.parametrize("options",[{"kind":"shared_phase","seed":42},{"kind":"independent_phase","seed":42},
    {"kind":"helmholtz_fraction","dilatational_fraction":1/3},{"kind":"top_hat","width_m":2.}])
@pytest.mark.parametrize("variable_density",[True,False])
def test_conservative_rebuild_preserves_internal_energy_not_assumed_favre_energy(options,variable_density):
    u=waves();rho=1.+.2*np.sin(u[...,0]) if variable_density else np.ones(u.shape[:3])
    e=1e5+100.*np.cos(u[...,1]);k=.5*rho*np.sum(u*u,axis=-1)
    U=np.concatenate((rho[...,None],rho[...,None]*u,(rho*e+k)[...,None]),axis=-1);before=U.copy()
    v=conservative_velocity_control(U,(1.,)*3,**options)
    np.testing.assert_array_equal(v[...,0],rho)
    np.testing.assert_allclose(v[...,4]-.5*np.sum(v[...,1:4]**2,axis=-1)/rho,rho*e,atol=5e-11,rtol=0.)
    np.testing.assert_array_equal(U,before)
    if not variable_density:
        np.testing.assert_allclose(v[...,1:4].mean(AXES),U[...,1:4].mean(AXES),atol=2e-14)
        if options["kind"]!="top_hat":assert v[...,4].mean()==pytest.approx(U[...,4].mean(),abs=5e-11,rel=0.)
        else:assert v[...,4].mean()<U[...,4].mean()


@pytest.mark.parametrize("options",[{"kind":"unknown"},{"kind":"shared_phase"},{"kind":"independent_phase","seed":True},
    {"kind":"shared_phase","seed":-1},{"kind":"shared_phase","seed":0,"width_m":1.},
    {"kind":"helmholtz_fraction","dilatational_fraction":True},{"kind":"helmholtz_fraction","dilatational_fraction":1.1},
    {"kind":"helmholtz_fraction","dilatational_fraction":np.nan},{"kind":"top_hat","width_m":0.},
    {"kind":"top_hat","width_m":9.},{"kind":"top_hat","width_m":1.,"seed":0}])
def test_reject_ambiguous_or_invalid_control_options(options):
    with pytest.raises(ValueError):velocity_control(waves(),(1.,)*3,**options)


@pytest.mark.parametrize("defect",["density","nonfinite","complex","shape","spacing"])
def test_invalid_state_not_repaired(defect):
    U=np.ones((4,4,4,5));h=(1.,)*3
    if defect=="density":U[0,0,0,0]=-1.
    elif defect=="nonfinite":U[0,0,0,4]=np.nan
    elif defect=="complex":U=U.astype(complex)
    elif defect=="shape":U=U[...,:4]
    else:h=(1.,0.,1.)
    with pytest.raises(ValueError):conservative_velocity_control(U,h,kind="shared_phase",seed=42)
