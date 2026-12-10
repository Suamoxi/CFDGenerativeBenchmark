"""Explicit coarse-conditioned conservative SR diagnostics on qualified periodic volumes."""

import numpy as np

from ..contracts import CONSERVATIVE_UNITS, Field, Mesh, Snapshot
from ..operators.cartesian import PeriodicCartesianGrid
from ..operators.dual_volume import PeriodicDualVolumeRestriction
from ..operators.restriction import PeriodicBlockRestriction
from .filtered_favre import _array
from .hierarchical_sgs import _stats
from .multiscale import _audit_endpoint, _validate_mesh
from .thermodynamics import reconstruct_thermodynamics, _thermodynamic_report


def _difference(a, b):
    with np.errstate(over="ignore", invalid="ignore"):
        return _array(a-b, a.shape, "conservative difference")


def _ratio(a, b):
    if b <= 0.:
        return None
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        x = float(np.divide(a,b))
    return x if np.isfinite(x) else None


def _channel(fine, condition, q, unit, integral_unit):
    """Independent per-channel restriction, mismatch and nested leakage audit."""
    fields, report = {}, {}
    def evaluate(key, fn, *args):
        if any(a is None for a in args):
            report[key] = dict(status="unavailable", reason="missing or invalid prerequisite")
            return None
        try:
            x = fn(*args)
            summary = _stats(x,unit)
        except ValueError as exc:
            report[key] = dict(status="unavailable", reason=str(exc))
            return None
        fields[key] = x
        report[key] = dict(status="ok", **summary)
        return x

    restricted = evaluate("restricted",q,fine)
    observed = evaluate("condition",lambda x:_array(x,q.coarse_shape,"condition"),condition)
    mismatch = evaluate("mismatch",_difference,restricted,observed)
    if mismatch is not None:
        error = report["mismatch"]
        with np.errstate(over="ignore",invalid="ignore"):
            integral = error["mean"]*q.volume
        error.update(integrated_error=float(integral) if np.isfinite(integral) else None,
                     integral_unit=integral_unit,
                     rms_over_condition_rms=_ratio(error["rms"],report["condition"]["rms"]))
    if isinstance(q,PeriodicBlockRestriction):
        def residual(a,b):
            return _difference(_array(a,q.shape,"fine field"),q.prolong(b))
        intrinsic = evaluate("intrinsic_residual",residual,fine,restricted)
        evaluate("intrinsic_restricted",q,intrinsic)
        conditioned = evaluate("conditioned_residual",residual,fine,observed)
        leakage = evaluate("coarse_leakage",q.prolong,mismatch)
        restricted_residual = evaluate("conditioned_restricted",q,conditioned)
        evaluate("restriction_closure_error",_difference,restricted_residual,mismatch)
        def split(a,b,c):
            return _difference(_difference(a,b),c)
        evaluate("residual_split_error",split,conditioned,intrinsic,leakage)
        if all(x is not None for x in (conditioned,intrinsic,leakage)):
            total,self_rms,leak_rms = (report[k]["rms"] for k in ("conditioned_residual","intrinsic_residual","coarse_leakage"))
            scale = max(total,self_rms,leak_rms)
            # Uniform nested volume L2 orthogonality; normalize before squaring.
            closure = (total/scale)**2-(self_rms/scale)**2-(leak_rms/scale)**2 if scale else 0.
            ratio = _ratio(leak_rms,total)
            report["residual_partition"] = dict(status="ok",normalized_mean_square_closure_error=closure,
                coarse_leakage_mean_square_fraction=ratio**2 if ratio is not None and ratio<=np.sqrt(np.finfo(float).max) else None)
        else:
            report["residual_partition"] = dict(status="unavailable",reason="missing or invalid prerequisite")
    return fields,report


def _compare_channels(fine,condition,q,*,retain_fields=True):
    fields,channels = {},{}
    for name,unit,integral_unit in zip(CONSERVATIVE_UNITS,CONSERVATIVE_UNITS.values(),("kg","kg*m/s","kg*m/s","kg*m/s","J"),strict=True):
        local,channels[name] = _channel(fine.get(name),condition.get(name),q,unit,integral_unit)
        fields[name] = local if retain_fields else {k:v for k,v in local.items() if k=="restricted"}
        del local
    return dict(fields=fields,report=dict(protocol="conditional_sr_consistency_si_v1",restriction=q.metadata(),
        output_order="Cartesian_C",nested_residual_supported=isinstance(q,PeriodicBlockRestriction),channels=channels,
        interpretation="coarse-conditioned conservative consistency; not physical admissibility or fine-field distribution fidelity"))


def conditional_sr_consistency(fine_state,condition_state,restriction):
    """Compare explicitly matched SI conservative arrays; no implicit pairing or repair.

    Arrays have five conservative channels in canonical Cartesian order. Missing
    finite values make their dependent channel diagnostics unavailable. Only nested
    restriction defines the parent-constant residual partition; no signed inverse
    is assumed for direct overlap. Report is JSON-safe; fields are separate.
    """
    q = restriction
    if not isinstance(q,(PeriodicBlockRestriction,PeriodicDualVolumeRestriction)):
        raise ValueError("qualified positive periodic restriction required")
    states = []
    for raw,shape in ((fine_state,q.shape),(condition_state,q.coarse_shape)):
        x = np.asarray(raw)
        if x.dtype.kind not in "fiu" or x.shape != (*shape,5):
            raise ValueError("expected real conservative state with declared Cartesian shape and five channels")
        states.append({name:x[...,i] for i,name in enumerate(CONSERVATIVE_UNITS)})
    return _compare_channels(*states,q)


def prepare_sr_restriction(grid, *, factors=None,target_grid=None):
    if not isinstance(grid,PeriodicCartesianGrid):
        raise ValueError("qualified fine PeriodicCartesianGrid required")
    if target_grid is not None and not isinstance(target_grid,PeriodicCartesianGrid):
        raise ValueError("qualified target PeriodicCartesianGrid required")
    if factors is None:
        return PeriodicDualVolumeRestriction.from_grids(grid,target_grid)
    q = PeriodicBlockRestriction.from_grid(grid,factors=factors)
    if target_grid is not None:
        q.require_target(target_grid.shape,target_grid.spacing,target_grid.native_mesh.coordinates.min(axis=0))
    return q


def _extract(snapshot,grid,policy,q,*,coarse):
    """Read native/reduced ordered values or an explicitly derived nested C-order view."""
    shape = q.coarse_shape if coarse else q.shape
    if grid is None:
        # Only the nested derived coarse support can omit a native grid.
        if (not coarse or policy != "periodic_quotient" or not np.array_equal(snapshot.mesh.coordinates,q.coordinates(coarse=True))
                or snapshot.mesh.periodic_lengths != q.lengths or snapshot.mesh.node_weights is None
                or not np.allclose(snapshot.mesh.node_weights,q.coarse_cell_volume,rtol=1e-12,atol=0.)):
            raise ValueError("condition must use the exact derived canonical coarse lattice and weights")
    else:
        _validate_mesh(snapshot,grid,policy)
    audit = {} if policy == "keep" else None
    out = {}
    for name in CONSERVATIVE_UNITS:
        f = snapshot.fields.get(name)
        if f is None or f.support != "node":
            continue
        values = f.values
        if audit is not None:
            audit[name] = _audit_endpoint(grid,values)
            values = grid.unique_values(values,require_matching_endpoints=False)
        out[name] = values.reshape(shape) if grid is None else grid.to_grid(values,support="unique")
    return out,audit


def _case(snapshot):
    from ..evaluation import _case_signature
    from ..b2 import case_eos_metadata
    signature = _case_signature(snapshot)
    signature.update(case_eos_metadata(snapshot.case))
    return signature


def _audit_state(snapshot,arrays,q,*,coarse,label):
    if not arrays:
        return dict(status="unavailable",reason="missing conservative fields")
    coords = q.coordinates(coarse=coarse)
    dv = q.coarse_cell_volume if coarse else q.fine_cell_volume
    mesh = Mesh(f"{snapshot.mesh.mesh_id}:sr_{label}",coords,node_weights=np.full(len(coords),dv),periodic_lengths=q.lengths)
    canonical = Snapshot(snapshot.sample_id,mesh,snapshot.case,{name:Field(x.ravel(),CONSERVATIVE_UNITS[name],"node") for name,x in arrays.items()})
    try:
        derived = reconstruct_thermodynamics(canonical)
        return _thermodynamic_report(canonical,fields=derived)
    except ValueError as exc:
        return dict(status="unavailable",reason=str(exc))


def _snapshot_sr(snapshot,condition,grid,*,policy,condition_policy,target_grid,q,retain_fields=True):
    if _case(snapshot) != _case(condition):
        raise ValueError("incompatible fine and condition case physical metadata")
    fine,fa = _extract(snapshot,grid,policy,q,coarse=False)
    coarse,ca = _extract(condition,target_grid,condition_policy,q,coarse=True)
    result = _compare_channels(fine,coarse,q,retain_fields=retain_fields)
    restricted = {name:parts["restricted"] for name,parts in result["fields"].items() if "restricted" in parts}
    def raw_audit(arrays):
        rho = arrays.get("rho")
        return dict(nonfinite_fraction={name:float(np.mean(~np.isfinite(arrays[name]))) if name in arrays else None
                                       for name in CONSERVATIVE_UNITS},
                    density_invalid_fraction=float(np.mean(~np.isfinite(rho)|(rho<=0.))) if rho is not None else None)
    result["report"].update(state_audit={"fine":raw_audit(fine),"restricted":raw_audit(restricted),"condition":raw_audit(coarse)},protocol="conditional_sr_snapshot_si_v1",sample_id=snapshot.sample_id,
        condition_id=condition.sample_id,case_id=snapshot.case.case_id,source_mesh_id=snapshot.mesh.mesh_id,
        condition_mesh_id=condition.mesh.mesh_id,endpoint_policies=dict(fine=policy,condition=condition_policy),
        endpoint_audit=dict(fine=fa,condition=ca),
        thermodynamics={label:_audit_state(s,a,q,coarse=is_coarse,label=label) for label,s,a,is_coarse in (
            ("fine",snapshot,fine,False),("restricted",snapshot,restricted,True),("condition",condition,coarse,True))})
    return result


def snapshot_sr_consistency(snapshot,condition,grid,*,policy,condition_policy,factors=None,target_grid=None):
    """Compare one explicitly supplied fine/condition snapshot pair in SI.

    With factors and no target_grid, condition must be the exact derived nested
    canonical coarse Snapshot. Otherwise both native lattices are qualified.
    IDs are recorded, not inferred; this pair must be established by the caller.
    """
    q = prepare_sr_restriction(grid,factors=factors,target_grid=target_grid)
    return _snapshot_sr(snapshot,condition,grid,policy=policy,condition_policy=condition_policy,target_grid=target_grid,q=q)
