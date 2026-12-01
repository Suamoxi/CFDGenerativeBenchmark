"""Analytical qualification of the B1.1 periodic Cartesian backend."""

from dataclasses import replace
from itertools import product
from math import prod

import numpy as np
import pytest

from cfdbenchmark import Field, Mesh, integrate, spatial_mean
from cfdbenchmark.operators import qualify_periodic_cartesian


def fixture(shape=(5, 5, 5), spacing=(0.2, 0.2, 0.2), seed=42):
    ijk = np.array(list(product(*(range(n) for n in shape))))
    cells = np.array([
        np.ravel_multi_index((np.array(anchor) + offsets).T, shape)
        for anchor in product(*(range(n-1) for n in shape))
        for offsets in [np.array(list(product((0, 1), repeat=3)))]
    ])
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(ijk))
    lengths = tuple((n-1)*h for n, h in zip(shape, spacing, strict=True))
    x = ijk[perm]*spacing + np.array([-0.7, 0.4, 1.1])
    mesh = Mesh("native", x, cells=np.argsort(perm)[cells], cell_type="hex",
                periodic_lengths=lengths)
    return mesh, ijk[perm]


@pytest.mark.parametrize("shape,spacing", [((5, 5, 5), (0.2,)*3),
                                           ((4, 5, 6), (0.1, 0.2, 0.3))])
def test_mapping_and_native_order(shape, spacing):
    mesh, ijk = fixture(shape, spacing)
    grid = qualify_periodic_cartesian(mesh, shape)
    core = np.all(ijk < np.array(shape)-1, axis=1)
    np.testing.assert_array_equal(grid.retained, np.flatnonzero(core))
    q = (ijk % (np.array(shape)-1)) @ np.array([1., 7., 19.])
    unique = grid.unique_values(q)
    np.testing.assert_array_equal(grid.lift(unique), q)
    np.testing.assert_array_equal(grid.to_grid(q, support="native"),
                                  (np.indices(shape).transpose(1, 2, 3, 0) % (np.array(shape)-1))
                                  @ [1., 7., 19.])
    expected = np.indices(grid.shape).transpose(1, 2, 3, 0) @ [1., 7., 19.]
    np.testing.assert_array_equal(grid.to_grid(unique, support="unique"), expected)
    assert grid.mesh_for("keep").count("node") == prod(shape)
    open_mesh = grid.mesh_for("drop_max")
    quotient = grid.mesh_for("periodic_quotient")
    assert open_mesh.count("node") == quotient.count("node") == prod(grid.shape)
    assert len(open_mesh.cells) == prod(n-2 for n in shape)
    assert open_mesh.cell_weights is None
    assert len(quotient.cells) == prod(grid.shape)
    np.testing.assert_array_equal(quotient.cells, grid.full_to_unique[mesh.cells])
    np.testing.assert_array_equal(open_mesh.coordinates, mesh.coordinates[core])
    assert np.all(np.diff(np.sort(quotient.cells, axis=1), axis=1) > 0)


def test_physical_quadrature_and_pushforward():
    shape = (5, 6, 7)
    mesh, ijk = fixture(shape, (0.2, 0.1, 0.3))
    grid = qualify_periodic_cartesian(mesh, shape)
    native = grid.native_mesh
    quotient = grid.mesh_for("periodic_quotient")
    dv = grid.cell_volume
    expected = np.bincount(mesh.cells.ravel(), minlength=len(ijk))*dv/8
    np.testing.assert_allclose(native.node_weights, expected, rtol=1e-14)
    for weights in (native.node_weights, native.cell_weights,
                    quotient.node_weights, quotient.cell_weights):
        assert weights.sum() == pytest.approx(grid.volume)
    q = (ijk % np.array(grid.shape)) @ [1., 7., 19.]
    assert integrate(Field(q, "Pa", "node"), native) == pytest.approx(
        integrate(Field(grid.unique_values(q), "Pa", "node"), quotient))
    q = 2 + mesh.coordinates @ [3., 1., -2.]
    assert spatial_mean(Field(q, "Pa", "node"), native) == pytest.approx(
        2 + (mesh.coordinates.min(0)+mesh.coordinates.max(0))/2 @ [3., 1., -2.])
    assert integrate(Field(np.ones(len(quotient.cells)), "1", "cell"), quotient) == pytest.approx(
        grid.volume)
    with pytest.raises(ValueError, match="explicit physical quadrature"):
        open_mesh = grid.mesh_for("drop_max")
        integrate(Field(np.ones(len(open_mesh.cells)), "1", "cell"), open_mesh)


def test_endpoint_defect_is_not_repaired():
    mesh, ijk = fixture()
    grid = qualify_periodic_cartesian(mesh, (5,)*3)
    q = np.ones(len(ijk))
    endpoint = np.flatnonzero((ijk == 4).any(axis=1))[0]
    q[endpoint] = 9
    audit = grid.endpoint_audit(q)
    assert audit == {"duplicate_nodes": 61, "nonfinite_pairs": 0,
                     "mismatched_finite_pairs": 1, "max_abs_finite_difference": 8.}
    with pytest.raises(ValueError, match="periodic endpoints"):
        grid.unique_values(q)
    unique = grid.unique_values(q, require_matching_endpoints=False)
    assert q[endpoint] == 9 and grid.lift(unique)[endpoint] == 1
    assert integrate(Field(q, "1", "node"), grid.native_mesh) > grid.volume
    q[endpoint] = np.nan
    assert grid.endpoint_audit(q)["nonfinite_pairs"] == 1
    with pytest.raises(ValueError, match="nonfinite"):
        grid.unique_values(q)


def test_invalid_interior_is_preserved_and_vector_roundtrip():
    mesh, ijk = fixture()
    grid = qualify_periodic_cartesian(mesh, (5,)*3)
    q = np.column_stack((ijk % 4, np.ones(len(ijk)))).astype(float)
    core = np.flatnonzero(((ijk > 0) & (ijk < 4)).all(axis=1))[0]
    q[core, 0] = np.nan
    unique = grid.unique_values(q)
    assert np.isnan(unique).sum() == 1
    np.testing.assert_array_equal(grid.lift(unique), q)
    assert grid.to_grid(unique, support="unique").shape == (4, 4, 4, 4)


@pytest.mark.parametrize("defect,match", [
    ("missing_lengths", "explicit periodic lengths"),
    ("wrong_lengths", "uniform Cartesian"),
    ("off_grid", "uniform Cartesian"),
    ("duplicate_node", "nonbijective"),
    ("duplicate_cell", "duplicate Cartesian cell"),
    ("bad_cell", "elementary Cartesian"),
    ("bad_weights", "supplied weights"),
    ("missing_cell", "every elementary"),
])
def test_reject_unqualified_mesh(defect, match):
    mesh, ijk = fixture()
    if defect == "missing_lengths":
        mesh = replace(mesh, periodic_lengths=None)
    elif defect == "wrong_lengths":
        mesh = replace(mesh, periodic_lengths=(0.81, 0.8, 0.8))
    elif defect in ("off_grid", "duplicate_node"):
        x = mesh.coordinates.copy()
        if defect == "off_grid":
            x[0, 0] += 0.03
        else:
            x[0] = x[1]
        mesh = replace(mesh, coordinates=x)
    elif defect in ("duplicate_cell", "bad_cell", "missing_cell"):
        cells = mesh.cells.copy()
        if defect == "duplicate_cell":
            cells[-1] = cells[-2]
        elif defect == "bad_cell":
            cells[0, 0] = cells[0, 1]
        else:
            cells = cells[:-1]
        mesh = replace(mesh, cells=cells)
    else:
        mesh = replace(mesh, node_weights=np.ones(len(ijk)))
    with pytest.raises(ValueError, match=match):
        qualify_periodic_cartesian(mesh, (5,)*3)


def test_mesh_permutation_invariance():
    a, ia = fixture(seed=0)
    b, ib = fixture(seed=1)
    g1 = qualify_periodic_cartesian(a, (5,)*3)
    g2 = qualify_periodic_cartesian(b, (5,)*3)
    for grid, ijk in ((g1, ia), (g2, ib)):
        q = (ijk % 4) @ [1., 7., 19.]
        np.testing.assert_array_equal(grid.to_grid(grid.unique_values(q), support="unique"),
                                      np.indices((4,)*3).transpose(1, 2, 3, 0) @ [1., 7., 19.])


@pytest.mark.parametrize("policy", ["drop_max", "periodic_quotient"])
def test_reduced_reference_qualification_cli(tmp_path, policy):
    import json
    import os
    import subprocess
    import sys
    from pathlib import Path

    from test_io import CHANNELS, NAMES, SCALES, record

    h5py = pytest.importorskip("h5py")
    torch = pytest.importorskip("torch")
    yaml = pytest.importorskip("yaml")
    mesh, ijk = fixture()
    grid = qualify_periodic_cartesian(mesh, (5,)*3)
    q = np.column_stack((1+ijk[:, 0]%4, ijk%4, 20+ijk[:, 1]%4)) * SCALES
    mesh_path = tmp_path / "mesh.h5"
    with h5py.File(mesh_path, "w") as f:
        for i, name in enumerate("xyz"):
            f[f"Coordinates/{name}"] = mesh.coordinates[:, i]
        f["Connectivity/hex->node"] = mesh.cells+1
    snapshot_path = tmp_path / "snapshot.h5"
    with h5py.File(snapshot_path, "w") as f:
        for j, name in enumerate(NAMES):
            f[f"GaseousPhase/{name}"] = q[:, j]
    case_path = tmp_path / "case.yaml"
    case_path.write_text(yaml.safe_dump({
        "case_id": "periodic", "reference_scheme": "fixture_convective",
        "references": {"rho_ref": record(2.0, "kg/m^3"), "U_ref": record(3.0, "m/s")},
    }))
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(json.dumps({"train_ids": ["train"], "validation_ids": ["a"]}))
    packed = torch.tensor(grid.unique_values(q)/SCALES, dtype=torch.float32)
    artifact_path = tmp_path / "generated_validation.pt"
    torch.save({"reference_ids": ("a",), "generated_ids": ("g0",),
                "node_counts": (len(packed),), "channel_names": CHANNELS,
                "reference_population": "validation", "generated_reference_pairing": False,
                "target_nondimensional": packed, "generated_nondimensional": packed}, artifact_path)
    root = Path(__file__).resolve().parents[1]
    result = subprocess.run([
        sys.executable, str(root / "examples/verify_adapters.py"),
        "--artifact", str(artifact_path), "--manifest", str(manifest_path),
        "--case-file", str(case_path), "--mesh-file", str(mesh_path),
        "--reference-file", str(snapshot_path), "--reference-id", "a", "--split", "validation",
        "--mesh-order-provenance", "manufactured fixture", "--endpoint-policy", policy,
        "--source-shape", "5", "5", "5", "--periodic-lengths", "0.8", "0.8", "0.8",
    ], env={**os.environ, "PYTHONPATH": str(root / "src")},
        capture_output=True, text=True, check=True)
    report = json.loads(result.stdout)
    assert report["pass"] is True
    assert report["mesh_nodes"] == 64 and report["native_mesh_nodes"] == 125
    assert report["cartesian_volume_m3"] == pytest.approx(0.8**3)
    assert report["endpoint_policy"] == policy
