"""Isolated scale descriptor and population reductions using physical array kernels."""

import json
from types import SimpleNamespace

import numpy as np
import pytest

from cfdbenchmark.b4 import (
    FAMILY_NAMES, FIELDS, SCALAR_UNITS, _compact, _statistics, finalize_b4,
    filter_metadata, prepare_filters, validate_filters, validate_source_fields,
)
from cfdbenchmark.contracts import Case, Field, Mesh, Population, Snapshot
from cfdbenchmark.metrics.filtered_favre import FIELD_UNITS, filtered_favre_moments
from cfdbenchmark.metrics.sgs_transfer import _snapshot_transfer_report


def fixture():
    shape, spacing = (5,6,7), (.2,.25,.3)
    coords = np.moveaxis(np.indices(shape),0,-1).reshape(-1,3)*spacing
    rng = np.random.default_rng(42)
    order = rng.permutation(len(coords))
    grid = SimpleNamespace(shape=shape, spacing=spacing, unique_linear=order, cell_volume=np.prod(spacing))
    mesh = Mesh("unique",coords[order],node_weights=np.full(len(coords),grid.cell_volume),
                periodic_lengths=tuple(n*h for n,h in zip(shape,spacing)))
    rho = rng.uniform(.5,2.,size=shape)
    u = rng.normal(size=(*shape,3))
    p = 1e5+200*rng.normal(size=shape)
    return grid,mesh,rho,u,p


def row(sample_id, grid, mesh, rho, u, p, g, *, pressure=True, scale_factor=1.):
    s = Snapshot(sample_id,mesh,Case("test"),{"rho":Field(rho.ravel()[grid.unique_linear],"kg/m^3","node")})
    fields = filtered_favre_moments(rho,rho[...,None]*u*scale_factor,g)
    if pressure:
        fields.update(pressure_fine=p,pressure_bar=g(p),pressure_resolved=np.full(g.shape,-1.))
    unavailable = dict(status="unavailable",reason="manufactured missing prerequisite")
    # This fixture supplies explicit array-level moments, not a reconstructed EOS.
    base_report = dict(field_units=FIELD_UNITS,kinematics=dict(status="ok"),filtered_energy=unavailable,
        fine_thermodynamics=unavailable,filtered_thermodynamics=unavailable,
        filtered_pressure=dict(status="ok") if pressure else unavailable,pressure_commutator=unavailable)
    result = _snapshot_transfer_report(dict(fields=fields,report=base_report),g,u*scale_factor,
                                       np.full(grid.shape,grid.cell_volume))
    availability, scalars = _compact(result["report"])
    stats = _statistics(s,grid,result["fields"],bins={"kinetic_sgs":[0.,.01,.5,1.],"pi":[-1.,0.,1.]},
                        spatial_w1_points=32,calibrating=False)
    assert set(stats["variables"]) == set(FIELDS)
    assert set(scalars) == set(SCALAR_UNITS)
    assert set(availability) == set(FAMILY_NAMES)
    assert stats["variables"]["pressure_resolved"]["status"] == "unavailable"
    assert stats["variables"]["tau_xy"]["moments"]["mean"] == pytest.approx(fields["tau"][...,0,1].mean(),abs=1e-14)
    assert stats["variables"]["b_z"]["moments"]["mean"] == pytest.approx(fields["density_velocity_covariance"][...,2].mean(),abs=1e-14)
    return dict(sample_id=sample_id,availability=availability,scalars=scalars,statistics=stats)


def population(role,ids):
    def fail(_):
        raise AssertionError("population reduction must not reload fields")
    return Population(role,role,"validation",tuple(ids),fail)


@pytest.mark.parametrize("kind",["top_hat","gaussian"])
def test_compact_population_with_independent_availability(kind):
    grid,mesh,rho,u,p = fixture()
    filters = prepare_filters(grid,((kind,.4),(kind,.8)))
    ref,gen = {},{}
    for key,g in filters.items():
        ref[key] = [row("a",grid,mesh,rho,u,p,g),row("b",grid,mesh,rho,u,p,g,scale_factor=2.)]
        gen[key] = [row("g1",grid,mesh,rho,u,p,g),row("g2",grid,mesh,rho,u,p,g,pressure=False,scale_factor=2.)]
    calibration = {key:dict(edges_si={"kinetic_sgs":[0.,.01,.5,1.],"pi":[-1.,0.,1.]},skipped={}) for key in filters}
    q = finalize_b4(population("reference",["a","b"]),population("generated",["g1","g2"]),
                    ref,gen,{"case_id":"test"},filters,calibration)
    assert q["protocol"] == "integrated_b4_si_v1"
    for key,scale in q["scales"].items():
        assert scale["filter"] == filter_metadata(filters[key])
        assert scale["generated"]["availability"]["total_transfer"]["available_count"] == 1
        v = scale["comparisons"]["statistics"]["variables"]
        assert v["kinetic_sgs"]["scope"] == "complete"
        assert v["kinetic_sgs"]["spatial_wasserstein_approx"]["value"] == 0.
        assert v["kinetic_sgs"]["histogram_total_variation"] == 0.
        assert v["lambda"]["scope"] == "available_subset"
        assert v["pressure_resolved"]["scope"] == "unavailable"
        assert scale["comparisons"]["scalars"]["pi_plus_lambda/mean_rate_W_m3/net"]["scope"] == "available_subset"
        for role in ("reference","generated"):
            h = scale[role]["statistics"]["variables"]["kinetic_sgs"]["histogram"]
            assert sum(h["mass"])+h["below"]+h["above"] == pytest.approx(1.)
            assert "per_sample" not in scale[role]["statistics"]
            assert all("histogram" not in x and "spatial_w1_representatives" not in x
                       for r in scale[role]["per_sample"] for x in r["statistics"]["variables"].values())
    json.dumps(q,allow_nan=False)


def test_reject_out_of_order_rows_and_reserved_names():
    grid,mesh,rho,u,p = fixture()
    filters = prepare_filters(grid,(("top_hat",.4),))
    g = filters["scale_000"]
    ref = {"scale_000":[row("b",grid,mesh,rho,u,p,g)]}
    with pytest.raises(ValueError,match="sample identity"):
        finalize_b4(population("reference",["a"]),population("generated",["g"]),ref,ref,{},filters,{})
    s = Snapshot("a",mesh,Case("test"),{"tau_xy":Field(np.zeros(len(mesh.coordinates)),"Pa","node")})
    with pytest.raises(ValueError,match="reserves derived"):
        validate_source_fields(s)


def test_explicit_scale_metadata_and_structural_geometry():
    grid,*_ = fixture()
    assert validate_filters([["gaussian",.4],["top_hat",.4]]) == (("gaussian",.4),("top_hat",.4))
    filters = prepare_filters(grid,(("top_hat",.4),("gaussian",.4)))
    assert list(filters) == ["scale_000","scale_001"]
    assert filter_metadata(filters["scale_000"])["width_over_spacing"] == pytest.approx([2.,1.6,4/3])
    with pytest.raises(ValueError,match="filter width"):
        prepare_filters(grid,(("top_hat",4.),))
    grid.shape = (2,6,7)
    with pytest.raises(ValueError,match="three unique"):
        prepare_filters(grid,(("top_hat",.4),))
