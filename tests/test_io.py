"""Synthetic on-disk fixtures in the audited GraphAttention and AVBP layouts."""

import json

import numpy as np
import pytest

from cfdbenchmark import Case
from cfdbenchmark.io import (
    avbp_population, graphattention_populations, load_graphattention_case,
    read_avbp_mesh, read_avbp_snapshot,
)

NAMES = ("rho", "rhou", "rhov", "rhow", "rhoE")
CHANNELS = ("rho.value", "rhou.x", "rhov.y", "rhow.z", "rhoE.value")
SCALES = np.array([2.0, 6.0, 6.0, 6.0, 18.0])


def record(value, unit):
    return dict(value=value, units=unit, definition="manufactured reference",
                provenance="analytical fixture", inference_available=True)


@pytest.fixture
def inputs(tmp_path):
    h5py = pytest.importorskip("h5py")
    torch = pytest.importorskip("torch")
    yaml = pytest.importorskip("yaml")
    x = np.indices((2, 2, 2)).reshape(3, -1).T.astype(float) * 0.1
    order = np.array([3, 5, 0, 1, 7, 4, 2, 6])
    x = x[order]
    q = np.column_stack((1+x[:, 0], x, 20+x[:, 1])) * SCALES
    mesh_path = tmp_path / "mesh.h5"
    with h5py.File(mesh_path, "w") as f:
        for i, name in enumerate("xyz"):
            f[f"Coordinates/{name}"] = x[:, i, None]
        f["Connectivity/hex->node"] = (np.argsort(order)+1)[:, None]
    case_path = tmp_path / "case.yaml"
    case_path.write_text(yaml.safe_dump({
        "case_id": "manufactured", "reference_scheme": "fixture_convective",
        "references": {"rho_ref": record(2.0, "kg/m^3"), "U_ref": record(3.0, "m/s"),
                       "L_ref": record(0.1, "m"), "T_ref": record(300, "K")},
    }))
    case = load_graphattention_case(case_path)
    mesh = read_avbp_mesh(mesh_path, mesh_id="native", node_weights=np.full(8, 0.001/8))
    manifest_path = tmp_path / "dataset_split_manifest.json"
    manifest_path.write_text(json.dumps({"train_ids": ["train"],
                                        "validation_ids": ["a", "b"], "test_ids": ["test"]}))
    snapshot_paths = {}
    for i, sid in enumerate(("a", "b")):
        path = tmp_path / f"{sid}.h5"
        with h5py.File(path, "w") as f:
            for j, name in enumerate(NAMES):
                f[f"GaseousPhase/{name}"] = (q[:, j]+i*SCALES[j])[:, None]
            f["Additionals/pressure"] = np.full(8, 101325.0)
        snapshot_paths[sid] = path
    # Noncanonical column order must be mapped by exact semantic labels.
    columns = [4, 1, 3, 0, 2]
    ref = np.concatenate([q/SCALES, q/SCALES+1])[:, columns]
    gen = ref.copy()
    gen[0, columns.index(0)] = -1
    gen[1, columns.index(4)] = np.nan
    artifact = {"reference_ids": ("a", "b"), "generated_ids": ("g0", "g1"),
                "node_counts": (8, 8), "channel_names": tuple(CHANNELS[i] for i in columns),
                "reference_population": "validation", "generated_reference_pairing": False,
                "target_nondimensional": torch.tensor(ref, dtype=torch.float32),
                "generated_nondimensional": torch.tensor(gen, dtype=torch.float32),
                "generated_standardized": torch.zeros((16, 5)), "sampling_steps": 50}
    artifact_path = tmp_path / "generated_validation.pt"
    torch.save(artifact, artifact_path)
    return dict(mesh=mesh, case=case, case_path=case_path, manifest=manifest_path,
                artifact=artifact, artifact_path=artifact_path, paths=snapshot_paths,
                mesh_path=mesh_path, coords=x, q=q)


def populations(inputs, **overrides):
    kwargs = dict(mesh=inputs["mesh"], case=inputs["case"], manifest_path=inputs["manifest"],
                  population_id="fixture", split="validation", mesh_order_provenance="fixture order")
    kwargs.update(overrides)
    return graphattention_populations(inputs["artifact_path"], **kwargs)


def test_adapters_same_dimensional_state(inputs):
    reference, generated = populations(inputs)
    native = avbp_population(inputs["paths"], mesh=inputs["mesh"], case=inputs["case"],
                             population_id="native", split="validation",
                             mesh_order_provenance="fixture order", auxiliary_fields=("pressure",))
    assert reference.sample_ids == native.sample_ids == ("a", "b")
    assert generated.sample_ids == ("g0", "g1")
    for a, b in zip(reference, native, strict=True):
        for name in NAMES:
            np.testing.assert_allclose(a.fields[name].values, b.fields[name].values, rtol=2e-7)
            assert a.fields[name].unit == b.fields[name].unit
        assert a.mesh is b.mesh
        assert a.provenance["generated_reference_pairing"] is False
        assert a.provenance["source_representation"] == "convective_nondimensional"
        assert len(a.provenance["manifest_sha256"]) == 64
        assert b.fields["pressure"].values[0] == 101325
    g = next(iter(generated))
    assert g.fields["rho"].values[0] == -2
    assert np.isnan(g.fields["rhoE"].values[1])
    assert g.provenance["tensor_key"] == "generated_nondimensional"


def test_native_mesh_order_and_one_based_connectivity(inputs):
    np.testing.assert_array_equal(inputs["mesh"].coordinates, inputs["coords"])
    assert inputs["mesh"].cells.shape == (1, 8)
    np.testing.assert_array_equal(np.sort(inputs["mesh"].cells[0]), np.arange(8))
    assert inputs["case"].eos is None
    assert inputs["case"].reference_scales["U_ref"] == 3
    assert len(inputs["case"].metadata["case_yaml_sha256"]) == 64


def test_avbp_lazy_population_and_nonfinite_fields(inputs):
    h5py = pytest.importorskip("h5py")
    population = avbp_population({"a": inputs["paths"]["a"], "missing": "missing.h5"},
                                 mesh=inputs["mesh"], case=inputs["case"], population_id="native",
                                 split="validation", mesh_order_provenance="fixture order")
    with h5py.File(inputs["paths"]["a"], "r+") as f:
        f["GaseousPhase/rho"][0, 0] = np.nan
    iterator = iter(population)
    assert np.isnan(next(iterator).fields["rho"].values[0])
    with pytest.raises(FileNotFoundError):
        next(iterator)


def test_ambiguous_connectivity_indexing(tmp_path):
    h5py = pytest.importorskip("h5py")
    path = tmp_path / "ambiguous.h5"
    with h5py.File(path, "w") as f:
        for name in "xyz":
            f[f"Coordinates/{name}"] = np.arange(10, dtype=float)
        f["Connectivity/hex->node"] = np.arange(1, 9)
    with pytest.raises(ValueError, match="ambiguous connectivity"):
        read_avbp_mesh(path, mesh_id="ambiguous")
    mesh = read_avbp_mesh(path, mesh_id="specified", connectivity_indexing="one")
    np.testing.assert_array_equal(mesh.cells, np.arange(8)[None])
    assert mesh.node_weights is None


@pytest.mark.parametrize("field,value,match", [
    ("generated_reference_pairing", True, "unpaired"),
    ("reference_population", "test", "reference split"),
    ("reference_ids", ("b", "a"), "frozen split"),
    ("generated_ids", ("g0", "g0"), "unique"),
    ("node_counts", (7, 9), "fixed mesh"),
    ("channel_names", ("rho.value", "rhou.y", "rhov.y", "rhow.z", "rhoE.value"), "channel labels"),
    ("generated_nondimensional", None, "packed nondimensional tensor"),
])
def test_artifact_schema_failures(inputs, field, value, match):
    torch = pytest.importorskip("torch")
    inputs["artifact"][field] = value
    torch.save(inputs["artifact"], inputs["artifact_path"])
    with pytest.raises(ValueError, match=match):
        populations(inputs)


def test_manifest_overlap_rejected(inputs):
    manifest = json.loads(inputs["manifest"].read_text())
    manifest["train_ids"].append("a")
    inputs["manifest"].write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="overlaps"):
        populations(inputs)


def test_no_inferred_scales_or_mesh_provenance(inputs):
    with pytest.raises(ValueError, match="rho_ref and U_ref"):
        populations(inputs, case=Case("missing"))
    with pytest.raises(ValueError, match="mesh/order provenance"):
        populations(inputs, mesh_order_provenance="")


def test_case_yaml_rejects_bad_reference_units_and_availability(inputs):
    yaml = pytest.importorskip("yaml")
    raw = yaml.safe_load(inputs["case_path"].read_text())
    raw["references"]["U_ref"]["units"] = "km/s"
    inputs["case_path"].write_text(yaml.safe_dump(raw))
    with pytest.raises(ValueError, match="requires units"):
        load_graphattention_case(inputs["case_path"])
    raw["references"]["U_ref"]["units"] = "m/s"
    raw["references"]["U_ref"]["inference_available"] = False
    inputs["case_path"].write_text(yaml.safe_dump(raw))
    with pytest.raises(ValueError, match="inference-available"):
        load_graphattention_case(inputs["case_path"])


def test_avbp_missing_or_wrong_size_fields(inputs):
    h5py = pytest.importorskip("h5py")
    kwargs = dict(sample_id="a", mesh=inputs["mesh"], case=inputs["case"],
                  mesh_order_provenance="fixture order")
    with pytest.raises(KeyError):
        read_avbp_snapshot(inputs["paths"]["a"], auxiliary_fields=("temperature",), **kwargs)
    with h5py.File(inputs["paths"]["a"], "r+") as f:
        del f["GaseousPhase/rho"]
        f["GaseousPhase/rho"] = np.ones(7)
    with pytest.raises(ValueError, match="spatial support"):
        read_avbp_snapshot(inputs["paths"]["a"], **kwargs)


def test_native_reference_qualification_example(inputs):
    import os
    import subprocess
    import sys
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    result = subprocess.run([
        sys.executable, str(root / "examples/verify_adapters.py"),
        "--artifact", str(inputs["artifact_path"]), "--manifest", str(inputs["manifest"]),
        "--case-file", str(inputs["case_path"]), "--mesh-file", str(inputs["mesh_path"]),
        "--reference-file", str(inputs["paths"]["a"]), "--reference-id", "a",
        "--split", "validation", "--mesh-order-provenance", "manufactured fixture",
    ], env={**os.environ, "PYTHONPATH": str(root / "src")},
        capture_output=True, text=True, check=True)
    report = json.loads(result.stdout)
    assert report["pass"] is True
    assert all(v["pass"] for v in report["channels"].values())
