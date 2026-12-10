"""Three-level SGS partitions for nested and explicitly composed positive restrictions."""

import numpy as np

from ..contracts import CONSERVATIVE_UNITS
from ..operators.dual_volume import PeriodicDualVolumeRestriction
from ..operators.restriction import PeriodicBlockRestriction
from .euler_flux import (
    _restricted_flux, euler_flux, flux_correction_statistics, restricted_favre_moments,
)
from .filtered_favre import _array, _positive_favre_moments


_PARTS = ("fine_band", "middle_band", "composed", "direct")
_ALIGNMENT_TOL = 1e-8  # in intermediate lattice spacings


def _direct_operator(fm, mc):
    """Qualify the same ordered intermediate lattice and derive the direct Q."""
    nested = isinstance(fm, PeriodicBlockRestriction) and isinstance(mc, PeriodicBlockRestriction)
    overlap = isinstance(fm, PeriodicDualVolumeRestriction) and isinstance(mc, PeriodicDualVolumeRestriction)
    if not (nested or overlap):
        raise ValueError("hierarchy requires two qualified restrictions of the same family")
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        shift = (np.asarray(mc.origin)-fm.coarse_origin)/fm.lengths
        offset = np.abs(shift-np.rint(shift))*fm.coarse_shape
        spacing = np.abs(np.asarray(mc.spacing)/fm.coarse_spacing-1.)*fm.coarse_shape
    if (fm.coarse_shape != mc.shape or not np.isfinite((*offset, *spacing)).all()
            or np.any(offset > _ALIGNMENT_TOL) or np.any(spacing > _ALIGNMENT_TOL)
            or not np.allclose(fm.lengths, mc.lengths, rtol=1e-12, atol=0.)):
        raise ValueError("ordered intermediate lattice must match, modulo whole-box translations")
    if nested:
        return PeriodicBlockRestriction(fm.shape, fm.spacing, origin=fm.origin,
            factors=tuple(a*b for a,b in zip(fm.factors,mc.factors,strict=True)))
    return PeriodicDualVolumeRestriction(fm.shape, fm.spacing, origin=fm.origin,
        target_shape=mc.coarse_shape, target_spacing=mc.coarse_spacing, target_origin=mc.coarse_origin)


def _identity(q):
    return q.factors == (1,1,1) if isinstance(q, PeriodicBlockRestriction) else q.is_identity


def _partition(fine, middle, composed, direct):
    # The composed closure is an algebraic check for both operator families.
    # Direct minus composed is a distinct, generally nonzero operator defect.
    with np.errstate(over="ignore", invalid="ignore"):
        closure = (composed-fine)-middle
        defect = direct-composed
    return dict(fine_band=fine, middle_band=middle, composed=composed, direct=direct,
                composed_closure_error=_array(closure, composed.shape, "band closure"),
                direct_minus_composed=_array(defect, composed.shape, "direct-composed defect"))


def _stats(x, unit):
    """Uniform qualified coarse-volume means and RMS, one physical unit only."""
    scale = float(np.max(np.abs(x)))
    a = x/scale if scale else x
    mean = float(scale*np.mean(a))
    rms = float(scale*np.sqrt(np.mean(a*a)))
    if not np.isfinite([mean,rms,scale]).all():
        raise ValueError("nonrepresentable hierarchical statistics")
    return dict(unit=unit, mean=mean, rms=rms, max_abs=scale)


def _stress_stats(x, *, positive_covariance):
    result = _stats(x,"Pa")
    result["components"] = {a+b:_stats(x[...,i,j],"Pa") for i,a in enumerate("xyz")
                            for j,b in enumerate("xyz") if i<=j}
    # Do not interpret a signed difference or numerical closure as a covariance.
    if positive_covariance:
        flat = x.reshape(-1,3,3)
        minimum, negative = np.inf, 0
        for start in range(0,len(flat),65536):
            try:
                eig = np.linalg.eigvalsh(flat[start:start+65536])[...,0]
            except np.linalg.LinAlgError as exc:
                raise ValueError("nonrepresentable hierarchical stress eigenvalues") from exc
            if not np.isfinite(eig).all():
                raise ValueError("nonrepresentable hierarchical stress eigenvalues")
            minimum = min(minimum,float(eig.min()))
            negative += int(np.count_nonzero(eig<0.))
        result.update(minimum_eigenvalue_Pa=minimum, raw_negative_eigenvalue_fraction=negative/len(flat))
    return result


def _kinematics(density, momentum, fm, mc, fc):
    a = restricted_favre_moments(density,momentum,fm)
    b = restricted_favre_moments(a["rho_bar"],a["momentum_bar"],mc)
    d = restricted_favre_moments(density,momentum,fc)
    # Independent covariance of the composed positive map, not the band sum.
    s = _positive_favre_moments(density,momentum,lambda x:mc(fm(x)),fm.shape,mc.coarse_shape,
                                identity=_identity(fm) and _identity(mc))
    fields = {name:_partition(mc(a[name]),b[name],s[name],d[name]) for name in ("tau","kinetic_sgs")}
    fields["rho_bar"] = {"composed":s["rho_bar"],"direct":d["rho_bar"]}
    fields["momentum_bar"] = {"composed":s["momentum_bar"],"direct":d["momentum_bar"]}
    for name in ("rho_bar","momentum_bar"):
        p = fields[name]
        with np.errstate(over="ignore",invalid="ignore"):
            p["direct_minus_composed"] = _array(p["direct"]-p["composed"],p["direct"].shape,name+" defect")
    energy = {k:_stats(x,"J/m^3") for k,x in fields["kinetic_sgs"].items()}
    for k,item in energy.items():
        integrated = item["mean"]*fc.volume
        if not np.isfinite(integrated):
            raise ValueError("nonrepresentable integrated SGS energy")
        item["integrated_J"] = integrated
        if k in _PARTS:
            item["raw_negative_fraction"] = float(np.mean(fields["kinetic_sgs"][k]<0.))
    total = energy["composed"]["integrated_J"]
    fractions = {k:energy[k]["integrated_J"]/total if total>0. else None for k in _PARTS[:2]}
    if any(v is not None and not np.isfinite(v) for v in fractions.values()):
        raise ValueError("nonrepresentable SGS energy fraction")
    report = dict(protocol="hierarchical_sgs_si_v1", output_order="Cartesian_C", physical_volume_m3=fc.volume,
                  hierarchy=dict(fine_to_middle=fm.metadata(),middle_to_coarse=mc.metadata(),
                                 fine_to_coarse_direct=fc.metadata(),alignment_tolerance_cells=_ALIGNMENT_TOL,
                                 exact_nested_identity_expected=isinstance(fc,PeriodicBlockRestriction)),
                  stress={k:_stress_stats(x,positive_covariance=k in _PARTS) for k,x in fields["tau"].items()},
                  kinetic_sgs=energy, composed_band_energy_fractions=fractions,
                  density_direct_minus_composed=_stats(fields["rho_bar"]["direct_minus_composed"],"kg/m^3"),
                  momentum_direct_minus_composed={a:_stats(fields["momentum_bar"]["direct_minus_composed"][...,i],"kg/(m^2*s)")
                                                  for i,a in enumerate("xyz")},
                  interpretation="geometric resolution bands, not Fourier bands or energy transfer rates")
    return dict(report=report,fields=fields)


def hierarchical_favre_moments(density, momentum, fine_to_middle, middle_to_coarse):
    """Three-level Favre stress/SGS energy partition, independent of energy and EOS.

    Return local Cartesian arrays and a compact report. Both bands live on the
    final coarse lattice. A direct restriction is constructed independently;
    it equals the composed map only for truly nested geometry (to roundoff).
    """
    fm, mc = fine_to_middle, middle_to_coarse
    fc = _direct_operator(fm,mc)
    return _kinematics(density,momentum,fm,mc,fc)


def hierarchical_euler_flux(state, fine_to_middle, middle_to_coarse, *, pressure):
    """Extend the hierarchy to the full physical Euler flux using an explicit EOS.

    pressure is a caller-supplied state-to-pressure function, called independently
    on fine, middle, composed coarse and direct coarse conservative states. It
    must not mutate inputs. All four pressures must be finite and positive;
    otherwise use hierarchical_favre_moments for EOS-independent kinematics.
    No default caloric law, native numerical flux or derivative is inferred.
    """
    fm, mc = fine_to_middle, middle_to_coarse
    fc = _direct_operator(fm,mc)
    if not callable(pressure):
        raise ValueError("explicit state-to-pressure callable required")
    u = _array(state,(*fm.shape,5),"conservative state")
    result = _kinematics(u[...,0],u[...,1:4],fm,mc,fc)
    fields, report = result["fields"],result["report"]
    um = fm(u); us = mc(um); ud = fc(u)
    def p(x):
        value = _array(pressure(x),x.shape[:-1],"EOS pressure")
        if np.any(value<=0.):
            raise ValueError("hierarchical Euler flux requires positive EOS pressure")
        return value
    pf,pm,ps,pd = (p(x) for x in (u,um,us,ud))
    fm_flux = _restricted_flux(u,pf,fm)
    direct_fine_flux = _restricted_flux(u,pf,fc)
    middle_flux = euler_flux(um,pm)
    composed_fine_flux = mc(fm_flux)
    restricted_middle_flux = mc(middle_flux)
    fs,fd = euler_flux(us,ps),euler_flux(ud,pd)
    pfm = fm(pf); pfs = mc(pfm); pfd = fc(pf)
    with np.errstate(over="ignore",invalid="ignore"):
        flux = _partition(mc(fm_flux-middle_flux),restricted_middle_flux-fs,
                          composed_fine_flux-fs,direct_fine_flux-fd)
        dp = _partition(mc(pfm-pm),mc(pm)-ps,pfs-ps,pfd-pd)
        fine_defect = direct_fine_flux-composed_fine_flux
        resolved_defect = fd-fs
        nonlinear_error = flux["direct_minus_composed"]-(fine_defect-resolved_defect)
        state_defect = ud-us
    fields.update(flux_correction=flux,pressure_commutator=dp,
                  coarse_state=dict(composed=us,direct=ud,direct_minus_composed=_array(state_defect,us.shape,"state defect")),
                  flux_operator_defect=dict(restricted_fine_flux=_array(fine_defect,fs.shape,"restricted fine flux defect"),
                     resolved_flux=_array(resolved_defect,fs.shape,"resolved flux defect"),
                     nonlinear_identity_error=_array(nonlinear_error,fs.shape,"nonlinear flux defect closure")))
    report.update(flux_correction={k:flux_correction_statistics(x,fc) for k,x in flux.items()},
                  pressure_commutator={k:_stats(x,"Pa") for k,x in dp.items()},
                  conservative_state_direct_minus_composed={name:_stats(state_defect[...,i],unit)
                      for i,(name,unit) in enumerate(CONSERVATIVE_UNITS.items())},
                  flux_operator_defect={k:flux_correction_statistics(x,fc) for k,x in fields["flux_operator_defect"].items()})
    return result
