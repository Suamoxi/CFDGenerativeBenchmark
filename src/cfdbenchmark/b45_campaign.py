"""Explicit unpaired restriction/hierarchy campaigns, separate from paired SR."""

from collections.abc import Mapping
from numbers import Real

import numpy as np


def _jobs(restrictions, hierarchies, *, nested_only=False):
    groups = {"restrictions": restrictions, "hierarchies": hierarchies}
    result = {}
    ids = set()
    for family, jobs in groups.items():
        if jobs is None:
            jobs = {}
        if not isinstance(jobs, Mapping):
            raise ValueError(f"{family} must map explicit job IDs to geometry specifications")
        result[family] = {}
        allowed = {"factors"} if nested_only else {"factors", "target_grid"} if family=="restrictions" else {"factors", "middle_grid", "target_grid"}
        for name,spec in jobs.items():
            if not isinstance(name,str) or not name.strip() or name in ids:
                raise ValueError("campaign job IDs must be nonempty and globally unique")
            if not isinstance(spec,Mapping) or not set(spec) or not set(spec)<=allowed:
                raise ValueError(f"invalid geometry specification for {name}")
            direct = {"target_grid"} if family=="restrictions" else {"middle_grid", "target_grid"}
            if set(spec)!={"factors"} and set(spec)!=direct:
                raise ValueError(f"specify nested factors or the complete direct target geometry for {name}")
            if any(v is None for v in spec.values()):
                raise ValueError(f"missing geometry value for {name}")
            if "factors" in spec:
                factors = spec["factors"]
                levels = (factors,) if family=="restrictions" else factors
                if (not isinstance(levels,(tuple,list)) or len(levels)!=(1 if family=="restrictions" else 2)
                        or any(not isinstance(r,(tuple,list)) or len(r)!=3 or any(type(v) is not int or v<=0 for v in r) for r in levels)):
                    raise ValueError(f"invalid integer factor triplets for {name}")
            result[family][name] = dict(spec)
            ids.add(name)
    if not ids:
        raise ValueError("campaign requires at least one explicit job")
    return result


def _options(histogram_bins, histogram_sigma, spatial_w1_points):
    if any(type(n) is not int or n<0 for n in (histogram_bins,spatial_w1_points)):
        raise ValueError("histogram_bins and spatial_w1_points must be nonnegative integers")
    if (isinstance(histogram_sigma,(bool,np.bool_)) or not isinstance(histogram_sigma,Real)
            or not np.isfinite(histogram_sigma) or histogram_sigma<=0.):
        raise ValueError("histogram_sigma must be positive and finite")
    return dict(histogram_bins=histogram_bins,histogram_sigma=float(histogram_sigma),spatial_w1_points=spatial_w1_points)


def nested_campaign_config(config):
    """Validate the nested-only JSON extension of the existing HIT CLI."""
    if not isinstance(config,dict) or set(config)-{"restrictions","hierarchies","histogram_bins","histogram_sigma","spatial_w1_points"}:
        raise ValueError("invalid b45_campaign configuration keys")
    jobs = _jobs(config.get("restrictions"),config.get("hierarchies"),nested_only=True)
    return {**jobs,**_options(config.get("histogram_bins",200),config.get("histogram_sigma",10.),config.get("spatial_w1_points",256))}


def evaluate_b45_campaign(reference,generated,grid,*,reference_policy,generated_policy,
        restrictions=None,hierarchies=None,histogram_bins=200,histogram_sigma=10.,spatial_w1_points=256):
    """Evaluate named common-operator jobs; no inferred coarse-condition pairing.

    Python callers may supply independently qualified target grids. Each job is
    an independent population evaluation with its own reference calibration and
    loading passes. Local fields are never retained across jobs.
    """
    from .b45 import evaluate_restricted_population
    from .b45_hierarchy import evaluate_hierarchical_population
    from .metrics.sr_consistency import prepare_sr_restriction
    from .metrics.hierarchy_snapshot import prepare_hierarchy

    jobs = _jobs(restrictions,hierarchies)
    options = _options(histogram_bins,histogram_sigma,spatial_w1_points)
    if reference.role!="reference" or generated.role!="generated" or reference.split!=generated.split:
        raise ValueError("expected independent reference/generated populations on a common split")
    if any(p not in ("keep","drop_max","periodic_quotient") for p in (reference_policy,generated_policy)):
        raise ValueError("unknown endpoint policy")
    # Qualify all requested geometries before loading a single realization.
    for spec in jobs["restrictions"].values():
        prepare_sr_restriction(grid,**spec)
    for spec in jobs["hierarchies"].values():
        prepare_hierarchy(grid,**spec)
    kw = dict(reference_policy=reference_policy,generated_policy=generated_policy,**options)
    return dict(protocol="b45_unpaired_campaign_si_v1",options=options,
                source_mesh_id=grid.native_mesh.mesh_id,
                reference_population_id=reference.population_id,generated_population_id=generated.population_id,
                split=reference.split,endpoint_policies=dict(reference=reference_policy,generated=generated_policy),
                job_order=[dict(family=family,job_id=name) for family,entries in jobs.items() for name in entries],
                restrictions={name:evaluate_restricted_population(reference,generated,grid,**kw,**spec)
                              for name,spec in jobs["restrictions"].items()},
                hierarchies={name:evaluate_hierarchical_population(reference,generated,grid,**kw,**spec)
                             for name,spec in jobs["hierarchies"].items()},
                interpretation="independent operator-matched jobs; paired conditional SR requires explicit conditions and mapping")
