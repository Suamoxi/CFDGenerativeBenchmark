"""B5.1: controlled velocity defects on periodic conservative CFD fields."""

import hashlib
import json
from numbers import Real

import numpy as np

from .operators.differential import _velocity_grid
from .operators.filtering import PeriodicSpatialFilter
from .metrics.compressibility import _fourier_velocity, _project, _budget, helmholtz_decomposition
from .metrics.conservative import _kinetic_density


_AXES = (0, 1, 2)
_PHASE_KINDS = ("shared_phase", "independent_phase")
_COMPONENT_FLOOR = 1e-14


def _options(kind, *, seed=None, dilatational_fraction=None, width_m=None):
    """Explicit, mutually exclusive parameters; no fitted target or seed."""
    if kind in _PHASE_KINDS:
        if type(seed) is not int or seed < 0 or dilatational_fraction is not None or width_m is not None:
            raise ValueError("phase controls require only a nonnegative integer seed")
        return dict(kind=kind, seed=seed)
    if kind == "helmholtz_fraction":
        f = dilatational_fraction
        if (seed is not None or width_m is not None or isinstance(f, (bool, np.bool_))
                or not isinstance(f, Real) or not np.isfinite(f) or not 0. <= f <= 1.):
            raise ValueError("Helmholtz control requires only a dilatational_fraction in [0,1]")
        return dict(kind=kind, dilatational_fraction=float(f))
    if kind == "top_hat":
        if seed is not None or dilatational_fraction is not None or isinstance(width_m, (bool, np.bool_)) or not isinstance(width_m, Real) or not np.isfinite(width_m) or width_m <= 0.:
            raise ValueError("top-hat control requires only a positive finite width_m")
        return dict(kind=kind, width_m=float(width_m))
    raise ValueError("unknown velocity control")


def _finite(x, name):
    if not np.isfinite(x).all():
        raise ValueError(f"nonrepresentable {name}")
    return x


def _energy(u):
    with np.errstate(over="ignore", invalid="ignore", under="ignore"):
        return float(_finite(.5*np.mean(np.sum(u*u, axis=-1)), "velocity energy"))


def _phase_control(u, *, seed, independent):
    rng = np.random.default_rng(seed)
    # FFT of real noise provides Hermitian-compatible phases, including
    # real signs at self-conjugate modes. A common phase preserves the full
    # modal spectral tensor; independent phases preserve only its diagonal.
    mean = u.mean(axis=_AXES, keepdims=True)
    constant = np.all(u == u[0, 0, 0], axis=_AXES)
    mean[..., constant] = u[0, 0, 0, constant]
    centered = _finite(u-mean, "centered velocity")
    a = _finite(np.fft.fftn(centered, axes=_AXES, norm="ortho"), "velocity FFT")
    def phase():
        z = np.fft.fftn(rng.standard_normal(u.shape[:3]), norm="ortho")
        mag = np.abs(z)
        p = np.divide(z, mag, out=np.ones_like(z), where=mag>0.)
        p[0, 0, 0] = 1.
        return p
    if independent:
        for i in range(3):
            a[..., i] *= phase()
    else:
        a *= phase()[..., None]
    x = _finite(np.fft.ifftn(a, axes=_AXES, norm="ortho"), "inverse velocity FFT")
    if np.max(np.abs(x.imag)) > 1e-10*max(1., float(np.max(np.abs(x.real)))):
        raise ValueError("non-real phase-randomized velocity")
    return _finite(x.real+mean, "phase-randomized velocity")


def _helmholtz_control(u, h, fraction):
    # Reuse the B1.5 real-inverse convention. Preserve the mean and excluded
    # Nyquist-plane content, rather than silently deleting it from the state.
    parts = helmholtz_decomposition(u, h)
    s, d = parts["solenoidal"], parts["dilatational"]
    es, ed = _energy(s), _energy(d)
    total = es+ed
    if total <= _COMPONENT_FLOOR*parts["original_reynolds_energy"] or total <= 0.:
        raise ValueError("no resolved Hermitian-safe velocity fluctuation energy")
    weights = []
    for share, energy in ((1.-fraction, es), (fraction, ed)):
        if share == 0.:
            weights.append(0.)
        elif energy <= _COMPONENT_FLOOR*total:
            raise ValueError("requested Helmholtz component is absent or at the roundoff floor")
        else:
            weights.append(np.sqrt(share)*np.sqrt(total/energy))
    return _finite((u-parts["retained_velocity"])+weights[0]*s+weights[1]*d,
                   "repartitioned velocity")


def velocity_control(velocity, spacing, *, kind, seed=None, dilatational_fraction=None, width_m=None):
    """Synthetic velocity with an explicitly chosen defect; array order is Cartesian.

    Shared phase preserves every modal velocity cross-product; independent
    phases preserve each component's modal power but not its cross-products.
    Helmholtz reweighting preserves safe-support total Reynolds energy and
    targets its dilatational fraction, without amplifying an absent component.
    Top-hat smoothing uses the qualified existing positive filter. These are
    kinematic controls, not Favre-energy constraints or dynamical solutions.
    """
    options = _options(kind, seed=seed, dilatational_fraction=dilatational_fraction, width_m=width_m)
    u,h = _velocity_grid(velocity, spacing)
    if kind in _PHASE_KINDS:
        return _phase_control(u, seed=options["seed"], independent=kind=="independent_phase")
    if kind == "helmholtz_fraction":
        return _helmholtz_control(u,h,options["dilatational_fraction"])
    return PeriodicSpatialFilter(u.shape[:3], h, width_m=options["width_m"])(u)


def _state(state):
    raw = np.asarray(state)
    if raw.dtype.kind not in "fiu" or raw.ndim != 4 or raw.shape[-1] != 5 or min(raw.shape[:3]) < 2:
        raise ValueError("expected real conservative state [Nx,Ny,Nz,5]")
    x = np.asarray(raw, dtype=np.float64)
    if not np.isfinite(x).all() or np.any(x[...,0] <= 0.):
        raise ValueError("control requires a complete finite state with positive density")
    return x


def _internal(x):
    rho = x[...,0]
    k = _kinetic_density(rho, tuple(x[...,i] for i in (1,2,3)), np.ones(rho.shape,dtype=bool))
    return _finite(x[...,4]-k, "internal energy density")


def conservative_velocity_control(state, spacing, **options):
    """Hold pointwise rho and internal-energy density fixed, rebuild rhoE.

    No EOS, clipping, integral momentum matching or Favre rescaling is
    inferred by this array kernel. Audit actual thermodynamics separately.
    """
    x = _state(state)
    internal = _internal(x)
    rho = x[...,0]
    with np.errstate(over="ignore", invalid="ignore", divide="ignore", under="ignore"):
        v = velocity_control(x[...,1:4]/rho[...,None],spacing,**options)
        out = x.copy()
        out[...,1:4] = v*rho[...,None]
        k = _kinetic_density(rho,tuple(out[...,i] for i in (1,2,3)),np.ones(rho.shape,dtype=bool))
        out[...,4] = internal+k
    return _finite(out,"controlled conservative state")


def _velocity_audit(u,h):
    a,directions,nonzero,nyquist,physical = _fourier_velocity(u,h)
    _,total,longitudinal,transverse = _project(a,directions)
    return dict(reynolds_energy_m2_s2=physical, mean_velocity_m_s=_finite(u.mean(axis=_AXES),"mean velocity").tolist(),
                hermitian_safe_nonzero=_budget(total,longitudinal,transverse,nonzero & ~nyquist),
                excluded_nyquist_energy_m2_s2=float(_finite(total[nyquist].sum(),"Nyquist energy")))


def snapshot_velocity_control(snapshot,grid,*,policy,kind,seed=None,dilatational_fraction=None,width_m=None):
    """Create a distinct unique-support synthetic snapshot and audit its invariants.

    Require a complete, EOS-admissible reference on the retained support. The
    synthetic result is independently audited, never repaired. Original keep
    endpoint defects are recorded; no synthetic duplicate observations or
    stale auxiliary source fields are copied.
    """
    from .contracts import CONSERVATIVE_UNITS, Field, Snapshot
    from .metrics.multiscale import _scalar_grid, _validate_mesh
    from .metrics.thermodynamics import thermodynamic_report
    from .operators.cartesian import PeriodicCartesianGrid

    options = _options(kind,seed=seed,dilatational_fraction=dilatational_fraction,width_m=width_m)
    if not isinstance(grid,PeriodicCartesianGrid):
        raise ValueError("qualified PeriodicCartesianGrid required")
    _validate_mesh(snapshot,grid,policy)
    endpoint = {} if policy=="keep" else None
    x = _state(np.stack([_scalar_grid(snapshot,grid,policy,name,endpoint)[0] for name in CONSERVATIVE_UNITS],axis=-1))
    mesh = grid.mesh_for("periodic_quotient")
    def view(values, provenance):
        stored = values.reshape(-1,5)[grid.unique_linear]
        return Snapshot(snapshot.sample_id,mesh,snapshot.case,
                        {name:Field(stored[:,i],unit,"node") for i,(name,unit) in enumerate(CONSERVATIVE_UNITS.items())},provenance)
    raw = view(x,{})
    before = thermodynamic_report(raw)
    if not before.get("thermodynamic_admissible",False):
        raise ValueError("velocity control requires a thermodynamically admissible reference with explicit EOS")
    y = conservative_velocity_control(x,grid.spacing,**options)
    control = view(y,{})
    after = thermodynamic_report(control)
    with np.errstate(over="ignore", invalid="ignore", divide="ignore", under="ignore"):
        u,v = (z[...,1:4]/z[...,0,None] for z in (x,y))
        integral_delta = _finite((y-x).mean(axis=_AXES)*grid.volume,"conservative integral change")
        internal_delta = float(_finite(np.max(np.abs(_internal(y)-_internal(x))),"internal-energy change"))
    report = dict(protocol="velocity_defect_control_si_v1",source_sample_id=snapshot.sample_id,
                  control=options,source_endpoint_policy=policy,output_endpoint_policy="periodic_quotient",
                  endpoint_audit=endpoint,thermodynamics=dict(source=before,control=after),
                  velocity=dict(source=_velocity_audit(u,grid.spacing),control=_velocity_audit(v,grid.spacing)),
                  density_max_abs_change_kg_m3=float(np.max(np.abs(y[...,0]-x[...,0]))),
                  internal_energy_density_max_abs_change_J_m3=internal_delta,
                  conservative_integral_change={name:dict(value=float(value),unit=unit) for name,value,unit in
                      zip(CONSERVATIVE_UNITS,integral_delta,("kg","kg*m/s","kg*m/s","kg*m/s","J"),strict=True)},
                  interpretation="source-derived negative control; not an independent reference, Navier-Stokes solution or Favre-energy match")
    return dict(snapshot=view(y,{**snapshot.provenance,"velocity_control":report}),report=report)


def velocity_control_population(reference,grid,*,population_id,policy,kind,seed=None,dilatational_fraction=None,width_m=None):
    """Lazy, repeatable source-derived controls for the existing benchmark API.

    Seeded controls derive a stable per-source seed from the base seed, source
    population and source ID. This is independent of loader traversal order.
    Synthetic IDs and provenance keep the relationship explicit; do not use
    this population as an independent reference-uncertainty sample.
    """
    from dataclasses import replace
    from .contracts import Population, Snapshot
    from .operators.cartesian import PeriodicCartesianGrid

    options = _options(kind,seed=seed,dilatational_fraction=dilatational_fraction,width_m=width_m)
    if not isinstance(reference,Population) or reference.role!="reference":
        raise ValueError("control source must be a reference Population")
    if not isinstance(grid,PeriodicCartesianGrid) or policy not in ("keep","drop_max","periodic_quotient"):
        raise ValueError("qualified grid and explicit endpoint policy required")
    if not isinstance(population_id,str) or not population_id.strip():
        raise ValueError("explicit control population ID required")
    if kind=="top_hat":
        PeriodicSpatialFilter(grid.shape,grid.spacing,width_m=options["width_m"])
    mapping = {f"{population_id}:{sid}":sid for sid in reference.sample_ids}
    def load(sid):
        source_id = mapping[sid]
        source = reference.loader(source_id)
        if not isinstance(source,Snapshot) or source.sample_id!=source_id:
            raise ValueError("reference loader sample identity mismatch")
        kw = options.copy()
        if kind in _PHASE_KINDS:
            key = json.dumps([seed,reference.population_id,source_id],ensure_ascii=True,separators=(",",":")).encode()
            kw["seed"] = int.from_bytes(hashlib.sha256(key).digest()[:16],"big")
        result = snapshot_velocity_control(source,grid,policy=policy,**kw)
        provenance = {**result["snapshot"].provenance,"source_population_id":reference.population_id,
                      "control_base_seed":seed,"control_population_id":population_id}
        return replace(result["snapshot"],sample_id=sid,provenance=provenance)
    return Population(population_id,"generated",reference.split,tuple(mapping),load)
