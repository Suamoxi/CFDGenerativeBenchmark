"""Current GraphAttention packed, unpaired, nondimensional generation format."""

import hashlib
import json
from collections.abc import Mapping
from math import isfinite
from pathlib import Path

import numpy as np

from ..contracts import CONSERVATIVE_UNITS, Case, Field, Mesh, Population, Snapshot

_CHANNELS = dict(zip(("rho.value", "rhou.x", "rhov.y", "rhow.z", "rhoE.value"),
                     CONSERVATIVE_UNITS, strict=True))
_REF_UNITS = {"rho_ref": "kg/m^3", "U_ref": "m/s", "L_ref": "m", "T_ref": "K",
              "a_ref": "m/s", "mu_ref": "kg/(m*s)", "nu_ref": "m^2/s"}


def _number(record: Mapping, name: str) -> float:
    value = record.get("value")
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not isfinite(value):
        raise ValueError(f"{name} requires an explicit finite numeric value")
    for key in ("definition", "provenance"):
        if not isinstance(record.get(key), str) or not record[key].strip():
            raise ValueError(f"{name} requires explicit {key}")
    if record.get("scope", "case") not in ("case", "operating_condition"):
        raise ValueError(f"{name} requires a case/operating-condition scope")
    if not isinstance(record.get("inference_available"), bool):
        raise ValueError(f"{name} requires explicit inference availability")
    return float(value)


def load_graphattention_case(path: str | Path) -> Case:
    """Read M3.3 case YAML without inferring an EOS or any missing reference value."""
    import yaml

    path = Path(path).expanduser().resolve()
    data = path.read_bytes()
    raw = yaml.safe_load(data)
    if not isinstance(raw, dict) or not isinstance(raw.get("references"), dict):
        raise ValueError("expected a GraphAttention case YAML with references")
    scheme = raw.get("reference_scheme")
    if not isinstance(scheme, str) or not scheme.strip():
        raise ValueError("explicit reference scheme required")
    refs = raw["references"]
    scales = {}
    for name, unit in _REF_UNITS.items():
        if name not in refs:
            continue
        record = refs[name]
        if not isinstance(record, dict) or record.get("units") != unit:
            raise ValueError(f"{name} requires units {unit}")
        scales[name] = _number(record, name)
    for name in ("rho_ref", "U_ref"):
        if name not in scales or refs[name]["inference_available"] is not True:
            raise ValueError(f"missing inference-available {name}")
    regime = raw.get("regime", {})
    if not isinstance(regime, dict) or any(not isinstance(v, dict) for v in regime.values()):
        raise ValueError("regime must be a mapping of explicit parameter records")
    return Case(raw.get("case_id"), reference_scales=scales,
                regime_parameters={k: _number(v, k) for k, v in regime.items()}, metadata={
                    "reference_scheme": scheme, "case_yaml_path": str(path),
                    "case_yaml_sha256": hashlib.sha256(data).hexdigest(),
                    "source_reference_records": refs, "source_regime_records": regime,
                    "unmapped_reference_names": sorted(set(refs) - set(scales)),
                })


def _ids(values, name: str, *, allow_empty: bool = False) -> tuple[str, ...]:
    if not isinstance(values, (tuple, list)):
        raise ValueError(f"{name} must be a sequence of IDs")
    if ((not values and not allow_empty) or
            any(not isinstance(v, str) or not v.strip() for v in values) or
            len(set(values)) != len(values)):
        raise ValueError(f"{name} must contain unique nonempty strings")
    return tuple(values)


def _scales(case: Case) -> dict[str, float]:
    try:
        rho = float(case.reference_scales["rho_ref"])
        u = float(case.reference_scales["U_ref"])
    except KeyError as exc:
        raise ValueError("M3.3 dimensionalization requires rho_ref and U_ref") from exc
    result = {"rho": rho, "rhou": rho*u, "rhov": rho*u, "rhow": rho*u, "rhoE": rho*u*u}
    if any(not isfinite(v) or v <= 0 for v in result.values()):
        raise ValueError("invalid derived dimensional scales")
    return result


def graphattention_populations(
    artifact_path: str | Path, *, mesh: Mesh, case: Case, manifest_path: str | Path,
    population_id: str, split: str, mesh_order_provenance: str,
) -> tuple[Population, Population]:
    """Return (reference, generated), lazily dimensionalizing one snapshot at a time.

    The supplied mesh must match the artifact's native stored order and endpoint
    policy. A node count cannot establish this; the caller records the evidence.
    Only the current fixed-mesh, unpaired five-channel format is accepted.
    """
    import torch

    if not isinstance(mesh_order_provenance, str) or not mesh_order_provenance.strip():
        raise ValueError("explicit mesh/order provenance is required")
    if split not in ("validation", "test"):
        raise ValueError("split must be validation or test")
    scales = _scales(case)
    artifact_path = Path(artifact_path).expanduser().resolve()
    manifest_path = Path(manifest_path).expanduser().resolve()
    manifest_bytes = manifest_path.read_bytes()
    manifest = json.loads(manifest_bytes)
    if not isinstance(manifest, dict):
        raise ValueError("split manifest must be a mapping")
    expected = _ids(manifest.get(f"{split}_ids"), f"{split}_ids")
    train = _ids(manifest.get("train_ids"), "train_ids")
    other = "test" if split == "validation" else "validation"
    other_ids = _ids(manifest.get(f"{other}_ids", []), f"{other}_ids", allow_empty=True)
    if set(expected) & (set(train) | set(other_ids)):
        raise ValueError("held-out split overlaps another population")

    # torch.save produces a ZIP archive. mmap avoids materializing all tensors;
    # weights_only never falls back to general pickle execution.
    artifact = torch.load(artifact_path, map_location="cpu", weights_only=True, mmap=True)
    if not isinstance(artifact, dict):
        raise ValueError("expected a GraphAttention artifact mapping")
    if artifact.get("reference_population") != split:
        raise ValueError("artifact reference split disagrees with requested split")
    if artifact.get("generated_reference_pairing") is not False:
        raise ValueError("only explicitly unpaired generation artifacts are supported")
    ref_ids = _ids(artifact.get("reference_ids"), "reference_ids")
    gen_ids = _ids(artifact.get("generated_ids"), "generated_ids")
    if ref_ids != expected:
        raise ValueError("reference IDs/order disagree with frozen split manifest")
    counts = artifact.get("node_counts")
    n = mesh.count("node")
    if (not isinstance(counts, (tuple, list)) or len(counts) != len(ref_ids) or
            len(gen_ids) != len(ref_ids) or any(type(c) is not int or c != n for c in counts)):
        raise ValueError("node_counts/IDs do not match the supplied fixed mesh")
    channels = _ids(artifact.get("channel_names"), "channel_names")
    if set(channels) != set(_CHANNELS):
        raise ValueError("expected the five explicit conservative channel labels")
    stats = artifact_path.stat()
    common = {"format": "graphattention_m3_3_packed", "artifact_path": str(artifact_path),
              "artifact_size_bytes": stats.st_size, "artifact_mtime_ns": stats.st_mtime_ns,
              "manifest_path": str(manifest_path),
              "manifest_sha256": hashlib.sha256(manifest_bytes).hexdigest(),
              "mesh_order_provenance": mesh_order_provenance, "split": split,
              "source_representation": "convective_nondimensional",
              "dimensional_scales": scales, "source_channel_names": channels,
              "generated_reference_pairing": False}
    for key in ("sampling_method", "sampling_solver", "sampling_steps", "sampling_seed"):
        if key in artifact:
            common[key] = artifact[key]

    def population(role, ids, key):
        tensor = artifact.get(key)
        if (not isinstance(tensor, torch.Tensor) or tensor.layout != torch.strided or
                not tensor.is_floating_point() or tensor.shape != (len(ids)*n, len(channels))):
            raise ValueError(f"invalid packed nondimensional tensor: {key}")
        positions = {sid: i for i, sid in enumerate(ids)}

        def load(sid):
            i = positions[sid]
            values = tensor[i*n:(i+1)*n].to(dtype=torch.float64).numpy()
            fields = {}
            for j, channel in enumerate(channels):
                name = _CHANNELS[channel]
                with np.errstate(over="raise", invalid="ignore"):
                    dimensional = values[:, j] * scales[name]
                fields[name] = Field(dimensional, CONSERVATIVE_UNITS[name], "node")
            return Snapshot(sid, mesh, case, fields, provenance={
                **common, "tensor_key": key, "packed_sample_index": i, "role": role,
            })

        return Population(f"{population_id}/{role}", role, split, ids, load)

    return (population("reference", ref_ids, "target_nondimensional"),
            population("generated", gen_ids, "generated_nondimensional"))
