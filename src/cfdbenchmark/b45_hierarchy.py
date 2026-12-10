"""Operator-matched hierarchy population statistics, independent of the HIT runner."""

from numbers import Real

import numpy as np

from .contracts import CONSERVATIVE_UNITS, Field, Population, Snapshot
from .b45 import _get
from .metrics.euler_flux import FLUX_CHANNELS, FLUX_UNITS
from .metrics.hierarchy_snapshot import LEVELS, PARTS, prepare_hierarchy, _snapshot_hierarchy
from .metrics.statistics import snapshot_statistics, _summarize_statistics, compare_population_statistics, compare_scalar_observations


# Numerical closure is an audit, not a physical distribution target.
PHYSICAL_PARTS = tuple(k for k in PARTS if k != "composed_closure_error")
COMPONENTS = {}
for part in PHYSICAL_PARTS:
    COMPONENTS[f"{part}/kinetic_sgs"] = ("kinetic_sgs",part,(),"J/m^3")
    COMPONENTS[f"{part}/pressure_commutator"] = ("pressure_commutator",part,(),"Pa")
    for i,a in enumerate("xyz"):
        for j,b in enumerate("xyz"):
            if i<=j:
                COMPONENTS[f"{part}/tau_{a}{b}"] = ("tau",part,(i,j),"Pa")
        for j,name in enumerate(FLUX_CHANNELS):
            COMPONENTS[f"{part}/flux_{a}_{name}"] = ("flux_correction",part,(i,j),FLUX_UNITS[j])
for name,unit in CONSERVATIVE_UNITS.items():
    COMPONENTS[f"state_defect/{name}"] = ("state_defect",name,(),unit)
for part in ("restricted_fine_flux","resolved_flux"):
    for i,a in enumerate("xyz"):
        for j,name in enumerate(FLUX_CHANNELS):
            COMPONENTS[f"flux_operator_defect/{part}/{a}_{name}"] = ("flux_operator_defect",part,(i,j),FLUX_UNITS[j])
FIELD_UNITS = {name:spec[-1] for name,spec in COMPONENTS.items()}
FIELDS = tuple(FIELD_UNITS)
SCALAR_UNITS = {
    **{f"kinetic_sgs/{part}/integrated_J":"J" for part in PARTS},
    **{f"composed_band_energy_fractions/{part}":"1" for part in PARTS[:2]},
    **{f"stress/{part}/{name}":unit for part in PARTS[:4] for name,unit in (
        ("minimum_eigenvalue_Pa","Pa"),("raw_negative_eigenvalue_fraction","1"))},
    **{f"{quantity}/composed_closure_error/max_abs":unit for quantity,unit in (
        ("stress","Pa"),("kinetic_sgs","J/m^3"),("pressure_commutator","Pa"))},
    **{f"thermodynamics/{level}/{key}":"1" for level in LEVELS for key in (
        "thermodynamic_admissible","fractions/thermodynamic_state_invalid/weighted_fraction",
        "fractions/outside_table_energy_range/weighted_fraction")},
    **{f"{quantity}/{part}/groups/{group}/{key}":unit
       for quantity,parts in (("flux_correction",PARTS),("flux_operator_defect",("restricted_fine_flux","resolved_flux","nonlinear_identity_error")))
       for part in parts for group,unit in (("mass",FLUX_UNITS[0]),("momentum",FLUX_UNITS[1]),("total_energy",FLUX_UNITS[4]))
       for key in ("rms","max_abs")},
}


def _row(snapshot, result, *, bins=None, spatial_w1_points=0, calibrating=False):
    report, fields = result["report"],result["fields"]
    derived = {}
    for name,(family,part,indices,unit) in COMPONENTS.items():
        x = fields.get(family,{}).get(part)
        if x is not None:
            derived[name] = Field(x[(...,*indices)].reshape(-1),unit,"node")
    if derived:
        s = Snapshot(snapshot.sample_id,result["coarse_mesh"],snapshot.case,derived)
        stats = snapshot_statistics(s,FIELDS,bins=bins,quantile_probabilities=() if calibrating else (.05,.5,.95),
                                    spatial_w1_points=spatial_w1_points,covariance=False)
        for entry in stats["variables"].values():
            if entry["status"] == "ok":
                entry["spatial_w1_representatives"] = np.asarray(entry["spatial_w1_representatives"],dtype=np.float64)
    else:
        stats = dict(sample_id=snapshot.sample_id,case_id=snapshot.case.case_id,mesh_id=result["coarse_mesh"].mesh_id,
                     covariance=None,variables={k:dict(status="unavailable",reason="no available hierarchical field") for k in FIELDS})
    if calibrating:
        return stats
    scalars = {k:_get(report,k) for k in SCALAR_UNITS}
    return dict(sample_id=snapshot.sample_id,statistics=stats,availability=report["availability"],
                endpoint_audit=report["endpoint_audit"],scalars={k:float(v) if v is not None else None for k,v in scalars.items()})


def _summarize(population,rows):
    if tuple(r["sample_id"] for r in rows) != population.sample_ids:
        raise ValueError("hierarchy population sample identity mismatch")
    stats = _summarize_statistics(population,FIELDS,[r["statistics"] for r in rows],covariance=False)
    keys = sorted(set().union(*(r["availability"] for r in rows)))
    availability = {}
    for name in keys:
        count = sum(r["availability"].get(name,{}).get("status")=="ok" for r in rows)
        availability[name] = dict(total_count=len(rows),available_count=count,unavailable_count=len(rows)-count)
    return dict(population_id=population.population_id,count=len(rows),availability=availability,statistics=stats,per_sample=rows)


def _finalize(reference,generated,ref_rows,gen_rows):
    ref,gen = _summarize(reference,ref_rows),_summarize(generated,gen_rows)
    comparisons = dict(statistics=compare_population_statistics(ref["statistics"],gen["statistics"]),
                       scalars={name:dict(unit=unit,**compare_scalar_observations(
                           [r["scalars"][name] for r in ref_rows],[r["scalars"][name] for r in gen_rows])) for name,unit in SCALAR_UNITS.items()})
    for pop in (ref,gen):
        pop["statistics"].pop("per_sample")
        for row in pop["per_sample"]:
            for entry in row["statistics"]["variables"].values():
                entry.pop("spatial_w1_representatives",None)
                entry.pop("histogram",None)
    return dict(reference=ref,generated=gen,comparisons=comparisons)


def evaluate_hierarchical_population(reference: Population, generated: Population, grid, *,
        reference_policy, generated_policy, factors=None, middle_grid=None, target_grid=None,
        histogram_bins=200, histogram_sigma=10., spatial_w1_points=256):
    """One common hierarchy, reference-only calibration, unpaired comparisons."""
    from .evaluation import _case_signature, _calibrated_bins
    from .b2 import case_eos_metadata

    if reference.role != "reference" or generated.role != "generated" or reference.split != generated.split:
        raise ValueError("expected independent reference/generated populations on a common split")
    if any(p not in ("keep","drop_max","periodic_quotient") for p in (reference_policy,generated_policy)):
        raise ValueError("unknown endpoint policy")
    if any(type(n) is not int or n<0 for n in (histogram_bins,spatial_w1_points)):
        raise ValueError("histogram_bins and spatial_w1_points must be nonnegative integers")
    if (isinstance(histogram_sigma,(bool,np.bool_)) or not isinstance(histogram_sigma,Real)
            or not np.isfinite(histogram_sigma) or histogram_sigma<=0.):
        raise ValueError("histogram_sigma must be positive and finite")
    fm,mc,fc = prepare_hierarchy(grid,factors=factors,middle_grid=middle_grid,target_grid=target_grid)
    case = None

    def collect(pop,policy,*,bins=None,calibrating=False):
        nonlocal case
        rows = []
        for s in pop:
            signature = _case_signature(s)
            signature.update(case_eos_metadata(s.case))
            if case is None:
                case = signature
            elif signature != case:
                raise ValueError("incompatible case physical metadata")
            result = _snapshot_hierarchy(s,grid,policy=policy,fm=fm,mc=mc,fc=fc)
            rows.append(_row(s,result,bins=bins,spatial_w1_points=0 if calibrating else spatial_w1_points,calibrating=calibrating))
            del result
        return rows

    baseline = None
    if histogram_bins:
        baseline = _summarize_statistics(reference,FIELDS,collect(reference,reference_policy,calibrating=True),covariance=False)
    bins,skipped = _calibrated_bins(baseline,FIELDS,histogram_bins,histogram_sigma)
    del baseline
    rr = collect(reference,reference_policy,bins=bins)
    gg = collect(generated,generated_policy,bins=bins)
    return dict(protocol="hierarchy_population_si_v1",case=case,source_mesh_id=grid.native_mesh.mesh_id,
                middle_mesh_id=middle_grid.native_mesh.mesh_id if middle_grid is not None else None,
                target_mesh_id=target_grid.native_mesh.mesh_id if target_grid is not None else None,
                hierarchy=dict(fine_to_middle=fm.metadata(),middle_to_coarse=mc.metadata(),fine_to_coarse_direct=fc.metadata()),
                endpoint_policies=dict(reference=reference_policy,generated=generated_policy),
                field_units=FIELD_UNITS,scalar_units=SCALAR_UNITS,output_order="Cartesian_C",
                calibration=dict(edges_si=bins,skipped=skipped,histogram_bins=histogram_bins,
                                 histogram_sigma=float(histogram_sigma),spatial_w1_points=spatial_w1_points),
                interpretation="operator-matched geometric resolution bands; signed operator defects are not PSD covariances or paired SR errors",
                **_finalize(reference,generated,rr,gg))
