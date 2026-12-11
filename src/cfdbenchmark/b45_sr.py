"""Paired conditional SR consistency, with explicit condition identities and weighting."""

from collections.abc import Mapping

import numpy as np

from .contracts import CONSERVATIVE_UNITS, Population, Snapshot
from .b45 import _get
from .metrics.hierarchical_sgs import _stats
from .metrics.sr_consistency import _case, _snapshot_sr, prepare_sr_restriction


_DESCRIPTORS = ("mismatch/mean","mismatch/rms","mismatch/max_abs","mismatch/rms_over_condition_rms","mismatch/integrated_error",
                "intrinsic_residual/rms","intrinsic_restricted/max_abs","conditioned_residual/rms",
                "coarse_leakage/rms","restriction_closure_error/max_abs","residual_split_error/max_abs",
                "residual_partition/normalized_mean_square_closure_error","residual_partition/coarse_leakage_mean_square_fraction")


def _summary(values,unit):
    available = [float(v) for v in values if v is not None]
    result = dict(total_count=len(values),available_count=len(available),unavailable_count=len(values)-len(available),unit=unit,mean=None,max=None)
    if available:
        result.update(mean=_stats(np.asarray(available),unit)["mean"],max=max(available))
    return result


def _units():
    integrals = dict(zip(CONSERVATIVE_UNITS,("kg","kg*m/s","kg*m/s","kg*m/s","J"),strict=True))
    units = {f"{name}/{descriptor}":(integrals[name] if descriptor.endswith("integrated_error") else
             "1" if descriptor.endswith("rms_over_condition_rms") or descriptor.startswith("residual_partition/") else unit)
             for name,unit in CONSERVATIVE_UNITS.items() for descriptor in _DESCRIPTORS}
    for level in ("fine","restricted","condition"):
        units[f"state_audit/{level}/density_invalid_fraction"] = "1"
        for key in ("thermodynamic_admissible","fractions/thermodynamic_state_invalid/weighted_fraction",
                    "fractions/outside_table_energy_range/weighted_fraction"):
            units[f"thermodynamics/{level}/{key}"] = "1"
    return units


def evaluate_sr_consistency(draws: Population,conditions: Population,grid,*,condition_ids: Mapping,
        policy,condition_policy,factors=None,target_grid=None,projection_controls=False):
    """Evaluate explicitly matched conditions, not arbitrary fine/reference pairs.

    Every draw ID maps to an existing condition ID. Each used condition is loaded
    once; each draw is loaded once. Only reports are retained. Both draw-weighted
    and equal-used-condition means of descriptors are explicit; no population
    score, inferred pairings, conditional fidelity or pass threshold is implied.
    """
    if type(projection_controls) is not bool:
        raise ValueError("projection_controls must be boolean")
    if draws.split != conditions.split:
        raise ValueError("draws and conditions require a common split")
    known_conditions = set(conditions.sample_ids)
    if (not isinstance(condition_ids,Mapping) or set(condition_ids)!=set(draws.sample_ids)
            or any(not isinstance(v,str) or v not in known_conditions for v in condition_ids.values())):
        raise ValueError("explicit condition mapping must cover every draw and refer to known conditions")
    if policy not in ("keep","drop_max","periodic_quotient") or condition_policy not in ("keep","drop_max","periodic_quotient"):
        raise ValueError("unknown endpoint policy")
    q = prepare_sr_restriction(grid,factors=factors,target_grid=target_grid)
    if target_grid is None and condition_policy!="periodic_quotient":
        raise ValueError("derived condition requires periodic_quotient policy")
    projector = None
    if projection_controls:
        from .operators.constraint_projection import PeriodicConstraintProjector
        from .metrics.sr_projection import _snapshot_projection_control
        projector = PeriodicConstraintProjector(q)
    control_rows = {}
    groups = {key:[] for key in conditions.sample_ids}
    for sid in draws.sample_ids:
        groups[condition_ids[sid]].append(sid)
    rows,per_condition,case = {},{},None
    units = _units()
    def load(pop,sid):
        s = pop.loader(sid)
        if not isinstance(s,Snapshot) or s.sample_id!=sid:
            raise ValueError("population loader sample identity mismatch")
        return s
    def value(report,key):
        if report is None:
            return None
        return _get(report,key) if key.startswith(("state_audit/","thermodynamics/")) else _get(report["channels"],key)
    for cid,sids in groups.items():
        if not sids:
            continue
        condition = load(conditions,cid)
        signature = _case(condition)
        if case is None:
            case = signature
        elif signature != case:
            raise ValueError("incompatible condition case physical metadata")
        for sid in sids:
            fine = load(draws,sid)
            if projector is not None:
                control = _snapshot_projection_control(fine,condition,grid,policy=policy,condition_policy=condition_policy,
                    target_grid=target_grid,projector=projector,retain_fields=False)["report"]
                rows[sid] = control.pop("raw")
                control_rows[sid] = control
            else:
                rows[sid] = _snapshot_sr(fine,condition,grid,policy=policy,condition_policy=condition_policy,
                    target_grid=target_grid,q=q,retain_fields=False)["report"]
            del fine
        per_condition[cid] = dict(draw_count=len(sids),draw_ids=sids,descriptors={key:_summary([value(rows[sid],key) for sid in sids],unit) for key,unit in units.items()})
        del condition
    # Equal-condition averages use available per-condition means, not a pooled
    # draw count; availability counts are kept at both levels.
    result = dict(protocol="conditional_sr_population_si_v1",case=case,restriction=q.metadata(),
        draw_population_id=draws.population_id,draw_role=draws.role,condition_population_id=conditions.population_id,
        condition_role=conditions.role,split=draws.split,condition_ids=dict(condition_ids),
        unused_condition_ids=[k for k,v in groups.items() if not v],
        per_draw=[rows[sid] for sid in draws.sample_ids],per_condition=per_condition,
        draw_weighted={key:_summary([value(rows[sid],key) for sid in draws.sample_ids],unit) for key,unit in units.items()},
        equal_condition={key:_summary([row["descriptors"][key]["mean"] for row in per_condition.values()],unit) for key,unit in units.items()},
        interpretation="means of per-draw descriptors; equal-condition means weight each available used condition once; not conditional distribution fidelity")
    if projector is not None:
        variants = {}
        for label in ("minimum_norm_baseline","projected"):
            reports = {sid:row["variants"].get(label) for sid,row in control_rows.items()}
            condition_stats = {cid:dict(draw_count=len(sids),draw_ids=sids,
                descriptors={key:_summary([value(reports[sid],key) for sid in sids],unit)
                             for key,unit in units.items()}) for cid,sids in groups.items() if sids}
            variants[label] = dict(per_condition=condition_stats,
                draw_weighted={key:_summary([value(reports[sid],key) for sid in draws.sample_ids],unit)
                               for key,unit in units.items()},
                equal_condition={key:_summary([row["descriptors"][key]["mean"] for row in condition_stats.values()],unit)
                                 for key,unit in units.items()})
        count = sum(row["status"]=="ok" for row in control_rows.values())
        result["signed_projection_controls"] = dict(projector=projector.metadata(),total_count=len(rows),
            available_count=count,unavailable_count=len(rows)-count,
            per_draw=[control_rows[sid] for sid in draws.sample_ids],variants=variants,
            interpretation="synthetic controls only; original draw reports and summaries are unchanged")
    return result
