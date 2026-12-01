"""Native SI AVBP node fields and homogeneous hex meshes (B0.5)."""

from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np

from ..contracts import CONSERVATIVE_UNITS, Case, Field, Mesh, Population, Snapshot

_COORDS = ("Coordinates/x", "Coordinates/y", "Coordinates/z")
_HEX = "Connectivity/hex->node"
_AUXILIARY = {"pressure": ("Additionals/pressure", "Pa"),
              "temperature": ("Additionals/temperature", "K")}


def _dataset(handle, path: str) -> np.ndarray:
    import h5py

    data = handle[path]
    if not isinstance(data, h5py.Dataset):
        raise ValueError(f"{path} is not an HDF5 dataset")
    return np.asarray(data)


def _scalar(handle, path: str) -> np.ndarray:
    values = _dataset(handle, path)
    if values.ndim == 2 and values.shape[1] == 1:
        values = values[:, 0]
    if values.ndim != 1 or values.dtype.kind != "f":
        raise ValueError(f"{path} must be a floating scalar field [N] or [N,1]")
    return values


def _hex_connectivity(raw: np.ndarray, n: int, indexing: str) -> np.ndarray:
    if indexing not in ("auto", "zero", "one"):
        raise ValueError("connectivity indexing must be auto, zero or one")
    if raw.dtype.kind not in "iu" or not raw.size:
        raise ValueError("hex connectivity must be nonempty and integer")
    if raw.ndim == 1 and raw.size % 8 == 0:
        cells = raw.reshape(-1, 8)
    elif raw.ndim == 2 and raw.shape[1] == 8:
        cells = raw  # Same row-first convention as the audited AVBP reader.
    elif raw.ndim == 2 and raw.shape[0] == 8:
        cells = raw.T
    else:
        raise ValueError("expected flattened, [C,8] or [8,C] hex connectivity")
    lo, hi = int(cells.min()), int(cells.max())
    zero = 0 <= lo and hi < n
    one = 1 <= lo and hi <= n
    if indexing == "auto":
        if zero and one:
            raise ValueError("ambiguous connectivity indexing; specify zero or one")
        indexing = "zero" if zero else "one"
    if not (zero if indexing == "zero" else one):
        raise ValueError("connectivity indices out of range")
    return cells.astype(np.int64, copy=False) - (indexing == "one")


def read_avbp_mesh(
    path: str | Path, *, mesh_id: str,
    coord_paths: Sequence[str] = _COORDS, connectivity_path: str = _HEX,
    connectivity_indexing: str = "auto", periodic_lengths=None,
    node_weights=None, cell_weights=None,
) -> Mesh:
    """Read metres and native node ordering; never infer weights or periodicity."""
    import h5py

    if len(coord_paths) != 3:
        raise ValueError("the B0.5 AVBP hex reader requires three coordinates")
    with h5py.File(path, "r") as handle:
        coordinates = np.stack([_scalar(handle, p) for p in coord_paths], axis=1)
        cells = _hex_connectivity(
            _dataset(handle, connectivity_path), len(coordinates), connectivity_indexing,
        )
    return Mesh(mesh_id, coordinates, cells=cells, cell_type="hex",
                node_weights=node_weights, cell_weights=cell_weights,
                periodic_lengths=periodic_lengths)


def read_avbp_snapshot(
    path: str | Path, *, sample_id: str, mesh: Mesh, case: Case,
    mesh_order_provenance: str, auxiliary_fields: Sequence[str] = (),
) -> Snapshot:
    """Read native dimensional fields without clipping or changing node order."""
    import h5py

    if not isinstance(mesh_order_provenance, str) or not mesh_order_provenance.strip():
        raise ValueError("explicit mesh/order provenance is required")
    specs = {name: (f"GaseousPhase/{name}", unit)
             for name, unit in CONSERVATIVE_UNITS.items()}
    for name in auxiliary_fields:
        if name not in _AUXILIARY:
            raise ValueError(f"unsupported AVBP auxiliary field: {name}")
        specs[name] = _AUXILIARY[name]
    path = Path(path).expanduser().resolve()
    with h5py.File(path, "r") as handle:
        fields = {name: Field(_scalar(handle, key), unit, "node")
                  for name, (key, unit) in specs.items()}
    return Snapshot(sample_id, mesh, case, fields, provenance={
        "format": "avbp_hdf5_native_si", "snapshot_path": str(path),
        "mesh_order_provenance": mesh_order_provenance,
        "field_paths": {name: key for name, (key, _) in specs.items()},
    })


def avbp_population(
    snapshot_files: Mapping[str, str | Path], *, mesh: Mesh, case: Case,
    population_id: str, split: str, mesh_order_provenance: str,
    auxiliary_fields: Sequence[str] = (),
) -> Population:
    """Explicit ID-to-file mapping; open only the requested snapshot during iteration."""
    files = {sid: Path(path).expanduser().resolve() for sid, path in snapshot_files.items()}
    aux = tuple(auxiliary_fields)

    def load(sid: str) -> Snapshot:
        return read_avbp_snapshot(files[sid], sample_id=sid, mesh=mesh, case=case,
                                  mesh_order_provenance=mesh_order_provenance,
                                  auxiliary_fields=aux)

    return Population(population_id, "reference", split, tuple(files), load)
