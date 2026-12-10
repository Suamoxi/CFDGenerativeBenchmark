"""Qualified B2 EOS and independent availability for three-level SGS diagnostics."""

import numpy as np

from ..contracts import CONSERVATIVE_UNITS, Field, Mesh, Snapshot
from ..operators.cartesian import PeriodicCartesianGrid
from ..operators.restriction import PeriodicBlockRestriction
from ..operators.dual_volume import PeriodicDualVolumeRestriction
from .euler_flux import _restricted_flux, euler_flux, flux_correction_statistics
from .filtered_favre import _array
from .hierarchical_sgs import _direct_operator, _kinematics, _stats
from .multiscale import _audit_endpoint, _validate_mesh
from .thermodynamics import reconstruct_thermodynamics, _thermodynamic_report


PARTS = ("fine_band", "middle_band", "composed", "direct", "composed_closure_error", "direct_minus_composed")
LEVELS = ("fine", "middle", "composed", "direct")


def prepare_hierarchy(grid, *, factors=None, middle_grid=None, target_grid=None):
    """Exactly one geometry family; validate before any population loading."""
    if not isinstance(grid, PeriodicCartesianGrid):
        raise ValueError("qualified source PeriodicCartesianGrid required")
    if factors is not None:
        if middle_grid is not None or target_grid is not None or not isinstance(factors, (list, tuple)) or len(factors) != 2:
            raise ValueError("nested hierarchy requires exactly two factor triplets and no target grids")
        fm = PeriodicBlockRestriction.from_grid(grid, factors=factors[0])
        mc = PeriodicBlockRestriction(fm.coarse_shape, fm.coarse_spacing, origin=fm.coarse_origin, factors=factors[1])
    else:
        if not isinstance(middle_grid, PeriodicCartesianGrid) or not isinstance(target_grid, PeriodicCartesianGrid):
            raise ValueError("direct hierarchy requires qualified middle and target grids")
        fm = PeriodicDualVolumeRestriction.from_grids(grid, middle_grid)
        mc = PeriodicDualVolumeRestriction(fm.coarse_shape, fm.coarse_spacing, origin=fm.coarse_origin,
            target_shape=target_grid.shape, target_spacing=target_grid.spacing,
            target_origin=target_grid.native_mesh.coordinates.min(axis=0))
    return fm, mc, _direct_operator(fm, mc)


def _attempt(status, key, fn, *args):
    if any(a is None for a in args):
        status[key] = dict(status="unavailable", reason="missing or invalid prerequisite")
        return None
    try:
        out = fn(*args)
    except ValueError as exc:
        status[key] = dict(status="unavailable", reason=str(exc))
        return None
    status[key] = dict(status="ok")
    return out


def _difference(a, b):
    with np.errstate(over="ignore", invalid="ignore"):
        return _array(a-b, a.shape, "hierarchical difference")


def _partial_partition(mc, fine, middle, composed_fine, restricted_middle, direct_fine, composed, direct):
    """Each algebraic term has only its actual dependencies, not all four EOS states."""
    status = {}
    def sub(key, a, b):
        return _attempt(status, key, _difference, a, b)
    inner = sub("intermediate_correction", fine, middle)
    f = _attempt(status, "fine_band", mc, inner)
    m = sub("middle_band", restricted_middle, composed)
    s = sub("composed", composed_fine, composed)
    d = sub("direct", direct_fine, direct)
    closure = sub("composed_closure_error", sub("closure_partial", s, f), m)
    defect = sub("direct_minus_composed", d, s)
    return {k:x for k,x in zip(PARTS,(f,m,s,d,closure,defect),strict=True) if x is not None}, {k:status[k] for k in PARTS}


def _mesh(snapshot, q, *, coarse, label):
    coords = q.coordinates(coarse=coarse)
    dv = q.coarse_cell_volume if coarse else q.fine_cell_volume
    return Mesh(f"{snapshot.mesh.mesh_id}:hierarchy_{label}", coords,
                node_weights=np.full(len(coords), dv), periodic_lengths=q.lengths)


def _positive_pressure(derived, shape):
    p = _array(derived["pressure_eos"].values.reshape(shape), shape, "EOS pressure")
    if np.any(p <= 0.):
        raise ValueError("positive finite EOS pressure required")
    return p


def _snapshot_hierarchy(snapshot, grid, *, policy, fm, mc, fc):
    _validate_mesh(snapshot, grid, policy)
    audit = {} if policy == "keep" else None
    status, fields = {}, {}
    report = dict(protocol="hierarchy_snapshot_si_v1", sample_id=snapshot.sample_id,
                  case_id=snapshot.case.case_id, mesh_id=snapshot.mesh.mesh_id,
                  endpoint_policy=policy, endpoint_audit=audit, output_order="Cartesian_C",
                  hierarchy=dict(fine_to_middle=fm.metadata(), middle_to_coarse=mc.metadata(),
                                 fine_to_coarse_direct=fc.metadata(),
                                 exact_nested_identity_expected=isinstance(fc, PeriodicBlockRestriction)),
                  physical_volume_m3=fc.volume, availability=status, thermodynamics={})
    fine = {}
    for name in CONSERVATIVE_UNITS:
        f = snapshot.fields.get(name)
        if f is None or f.support != "node":
            status[f"source/{name}"] = dict(status="unavailable", reason="missing scalar node field")
            continue
        if audit is not None:
            audit[name] = _audit_endpoint(grid, f.values)
        v = grid.unique_values(f.values, require_matching_endpoints=False) if policy == "keep" else f.values
        fine[name] = grid.to_grid(v, support="unique")
        status[f"source/{name}"] = (dict(status="ok") if np.isfinite(fine[name]).all()
                                   else dict(status="unavailable", reason="nonfinite source field"))

    def restrict(values, op, label):
        out = {}
        for name in CONSERVATIVE_UNITS:
            v = _attempt(status, f"state/{label}/{name}", op, values.get(name))
            if v is not None:
                out[name] = v
        return out

    middle = restrict(fine, fm, "middle")
    composed = restrict(middle, mc, "composed")
    direct = restrict(fine, fc, "direct")
    states = dict(fine=fine, middle=middle, composed=composed, direct=direct)
    meshes = dict(fine=_mesh(snapshot,fm,coarse=False,label="fine"),
                  middle=_mesh(snapshot,fm,coarse=True,label="middle"),
                  composed=_mesh(snapshot,fc,coarse=True,label="coarse"))
    meshes["direct"] = meshes["composed"]  # common final support
    shapes = dict(fine=fm.shape,middle=fm.coarse_shape,composed=fc.coarse_shape,direct=fc.coarse_shape)
    snaps = {k: Snapshot(snapshot.sample_id,meshes[k],snapshot.case,
             {name:Field(v.reshape(-1),CONSERVATIVE_UNITS[name],"node") for name,v in vals.items()},
             {**snapshot.provenance, "hierarchy_level":k, "hierarchy":report["hierarchy"]}) if vals else None for k,vals in states.items()}

    def kinematics(rho, mx, my, mz):
        return _kinematics(rho,np.stack((mx,my,mz),axis=-1),fm,mc,fc)
    kin = _attempt(status,"kinematics",kinematics,*(fine.get(name) for name in ("rho","rhou","rhov","rhow")))
    if kin is not None:
        fields.update(kin["fields"])
        for key in ("stress","kinetic_sgs","composed_band_energy_fractions","density_direct_minus_composed","momentum_direct_minus_composed"):
            report[key] = kin["report"][key]
    for family in ("tau","kinetic_sgs"):
        for part in PARTS:
            status[f"{family}/{part}"] = status["kinematics"].copy()

    pressures, arrays = {}, {}
    for k in LEVELS:
        s = snaps[k]
        derived = _attempt(status,f"eos/{k}",reconstruct_thermodynamics,s)
        report["thermodynamics"][k] = (_thermodynamic_report(s,fields=derived) if derived is not None
                                        else status[f"eos/{k}"].copy())
        if derived is not None:
            status[f"eos/{k}"] = {name:v for name,v in report["thermodynamics"][k].items() if name in ("status","reason")}
        pressures[k] = _attempt(status,f"pressure/{k}",_positive_pressure,derived,shapes[k])
        arrays[k] = (np.stack([states[k][name] for name in CONSERVATIVE_UNITS],axis=-1)
                     if set(CONSERVATIVE_UNITS) <= states[k].keys() else None)
    fields["pressure_eos"] = {k:p for k,p in pressures.items() if p is not None}
    defects = {}
    for name,unit in CONSERVATIVE_UNITS.items():
        d = _attempt(status,f"state_defect/{name}",_difference,direct.get(name),composed.get(name))
        if d is not None:
            defects[name] = d
    fields["state_defect"] = defects
    report["conservative_state_direct_minus_composed"] = {k:_stats(v,CONSERVATIVE_UNITS[k]) for k,v in defects.items()}

    # Filter pressure and physical flux separately. A failed middle pressure
    # cannot suppress a valid direct correction or the restricted fine flux.
    pf,pm,ps,pd = (pressures[k] for k in LEVELS)
    uf,um,us,ud = (arrays[k] for k in LEVELS)
    for family, first, direct_fine, mid, cs, cd in (
        ("pressure_commutator", _attempt(status,"restricted_pressure/fm",fm,pf),
         _attempt(status,"restricted_pressure/fc",fc,pf), pm, ps, pd),
        ("flux_correction", _attempt(status,"restricted_flux/fm",_restricted_flux,uf,pf,fm),
         _attempt(status,"restricted_flux/fc",_restricted_flux,uf,pf,fc),
         _attempt(status,"physical_flux/middle",euler_flux,um,pm),
         _attempt(status,"physical_flux/composed",euler_flux,us,ps),
         _attempt(status,"physical_flux/direct",euler_flux,ud,pd)),
    ):
        composed_fine = _attempt(status,f"{family}/restricted_fine_composed",mc,first)
        restricted_middle = _attempt(status,f"{family}/restricted_middle",mc,mid)
        parts, availability = _partial_partition(mc,first,mid,composed_fine,restricted_middle,direct_fine,cs,cd)
        fields[family] = parts
        status.update({f"{family}/{k}":v for k,v in availability.items()})
        reducer = (lambda x:_stats(x,"Pa")) if family == "pressure_commutator" else (lambda x:flux_correction_statistics(x,fc))
        report[family] = {k:reducer(v) for k,v in parts.items()}
        if family == "flux_correction":
            linear = _attempt(status,"flux_operator_defect/restricted_fine_flux",_difference,direct_fine,composed_fine)
            resolved = _attempt(status,"flux_operator_defect/resolved_flux",_difference,cd,cs)
            expected = _attempt(status,"flux_operator_defect/expected",_difference,linear,resolved)
            closure = _attempt(status,"flux_operator_defect/nonlinear_identity_error",_difference,parts.get("direct_minus_composed"),expected)
            fields["flux_operator_defect"] = {k:v for k,v in (("restricted_fine_flux",linear),("resolved_flux",resolved),("nonlinear_identity_error",closure)) if v is not None}
            report["flux_operator_defect"] = {k:flux_correction_statistics(v,fc) for k,v in fields["flux_operator_defect"].items()}
    return dict(report=report,fields=fields,coarse_mesh=meshes["direct"],
                coarse_snapshots={k:snaps[k] for k in ("composed","direct")})


def snapshot_hierarchical_sgs(snapshot, grid, *, policy, factors=None, middle_grid=None, target_grid=None):
    """Qualified snapshot hierarchy with independent EOS/partition availability."""
    fm,mc,fc = prepare_hierarchy(grid,factors=factors,middle_grid=middle_grid,target_grid=target_grid)
    return _snapshot_hierarchy(snapshot,grid,policy=policy,fm=fm,mc=mc,fc=fc)
