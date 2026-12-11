"""Explicit signed coarse-consistency controls; never repair the original draw."""

import numpy as np

from ..contracts import CONSERVATIVE_UNITS, Field, Snapshot
from ..operators.constraint_projection import PeriodicConstraintProjector
from .hierarchical_sgs import _stats
from .sr_consistency import _extract, _snapshot_sr, prepare_sr_restriction


_VARIANTS = ("minimum_norm_baseline", "projected")


def _controls(fine, coarse, projector):
    """Independent affine and nullspace evaluations, on canonical arrays."""
    q = projector.restriction
    baseline = projector.right_inverse(coarse)
    projected = projector.project(fine, coarse)
    intrinsic = projector.nullspace(fine)
    diagnostics = {}
    for i,(name,unit) in enumerate(CONSERVATIVE_UNITS.items()):
        adjustment = projected[...,i]-fine[...,i]
        residual = intrinsic[...,i]
        closure = (projected[...,i]-baseline[...,i])-residual
        restricted_residual = q(residual)
        stats = {"adjustment":_stats(adjustment,unit), "intrinsic":_stats(residual,unit),
                 "nullspace_closure":_stats(restricted_residual,unit), "split_closure":_stats(closure,unit)}
        scale = max(stats["adjustment"]["max_abs"],stats["intrinsic"]["max_abs"])
        stats["normalized_orthogonality_error"] = float(np.mean((adjustment/scale)*(residual/scale))) if scale else 0.
        diagnostics[name] = stats
    return {"minimum_norm_baseline":baseline,"projected":projected,"intrinsic_residual":intrinsic},diagnostics


def _snapshot_projection_control(snapshot,condition,grid,*,policy,condition_policy,target_grid,projector,retain_fields=True):
    q = projector.restriction
    raw = _snapshot_sr(snapshot,condition,grid,policy=policy,condition_policy=condition_policy,
                       target_grid=target_grid,q=q,retain_fields=False)["report"]
    report = dict(protocol="signed_sr_projection_control_si_v1",sample_id=snapshot.sample_id,
                  condition_id=condition.sample_id,projector=projector.metadata(),raw=raw,
                  variants={},diagnostics={},interpretation="separate signed controls; not physical repair or a positive covariance operator")
    fine,_ = _extract(snapshot,grid,policy,q,coarse=False)
    coarse,_ = _extract(condition,target_grid,condition_policy,q,coarse=True)
    for name in CONSERVATIVE_UNITS:
        if name not in fine or name not in coarse or not np.isfinite(fine[name]).all() or not np.isfinite(coarse[name]).all():
            report.update(status="unavailable",reason=f"complete finite conservative states required for projection: {name}")
            return dict(report=report,fields={})
    # No partial five-channel control state is passed to the EOS.
    u = np.stack([fine[name] for name in CONSERVATIVE_UNITS],axis=-1)
    c = np.stack([coarse[name] for name in CONSERVATIVE_UNITS],axis=-1)
    try:
        fields,diagnostics = _controls(u,c,projector)
    except ValueError as exc:
        report.update(status="unavailable",reason=str(exc))
        return dict(report=report,fields={})
    # Synthetic controls exist on the unique fine support only. In particular,
    # do not manufacture duplicate endpoint observations or modify the source.
    mesh = grid.mesh_for("periodic_quotient")
    for label in _VARIANTS:
        x = fields[label].reshape(-1,5)[grid.unique_linear]
        control = Snapshot(snapshot.sample_id,mesh,snapshot.case,
            {name:Field(x[:,i],unit,"node") for i,(name,unit) in enumerate(CONSERVATIVE_UNITS.items())},
            {**snapshot.provenance,"signed_control":label,"source_sample_id":snapshot.sample_id})
        report["variants"][label] = _snapshot_sr(control,condition,grid,policy="periodic_quotient",
            condition_policy=condition_policy,target_grid=target_grid,q=q,retain_fields=False)["report"]
    report.update(status="ok",diagnostics=diagnostics)
    return dict(report=report,fields=fields if retain_fields else {})


def snapshot_sr_projection_control(snapshot,condition,grid,*,policy,condition_policy,factors=None,target_grid=None,max_condition=1e5):
    """Audit the original draw, minimum-norm baseline and affine-projected draw.

    Complete finite conservative states are required for the synthetic controls;
    their independent B2 admissibility is measured, not enforced. The original
    report is preserved even when projection data are unavailable. A singular
    or ill-conditioned geometry is rejected at projector construction.
    """
    q = prepare_sr_restriction(grid,factors=factors,target_grid=target_grid)
    projector = PeriodicConstraintProjector(q,max_condition=max_condition)
    return _snapshot_projection_control(snapshot,condition,grid,policy=policy,condition_policy=condition_policy,
                                         target_grid=target_grid,projector=projector)
