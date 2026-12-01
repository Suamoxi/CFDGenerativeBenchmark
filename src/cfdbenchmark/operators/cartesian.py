"""Uniform endpoint-inclusive periodic Cartesian hex meshes in physical units."""

from dataclasses import dataclass, replace
from math import prod
from typing import Literal

import numpy as np

from ..contracts import Mesh

Policy = Literal["keep", "drop_max", "periodic_quotient"]


@dataclass(frozen=True)
class PeriodicCartesianGrid:
    """Native and unique node maps; unique storage retains native exporter order."""

    native_mesh: Mesh
    source_shape: tuple[int, int, int]
    spacing: tuple[float, float, float]
    retained: np.ndarray
    full_to_unique: np.ndarray
    native_linear: np.ndarray
    unique_linear: np.ndarray
    interior_cells: np.ndarray

    @property
    def shape(self) -> tuple[int, int, int]:
        return tuple(n - 1 for n in self.source_shape)

    @property
    def volume(self) -> float:
        return prod(self.native_mesh.periodic_lengths)

    @property
    def cell_volume(self) -> float:
        return prod(self.spacing)

    def mesh_for(self, policy: Policy) -> Mesh:
        """Return the requested topology with its qualified physical measures."""
        if policy == "keep":
            return self.native_mesh
        if policy not in ("drop_max", "periodic_quotient"):
            raise ValueError("unknown endpoint policy")
        native = self.native_mesh
        if policy == "drop_max":
            cells = self.full_to_unique[native.cells[self.interior_cells]]
            # This topology omits wrap cells. It is not a periodic cell measure.
            cell_weights = None
        else:
            cells = self.full_to_unique[native.cells]
            cell_weights = native.cell_weights
        return Mesh(
            f"{native.mesh_id}:{policy}", native.coordinates[self.retained],
            cells=cells, cell_type="hex", periodic_lengths=native.periodic_lengths,
            node_weights=np.full(len(self.retained), self.cell_volume),
            cell_weights=cell_weights,
        )

    def _values(self, values: np.ndarray, *, unique: bool = False) -> np.ndarray:
        array = np.asarray(values)
        size = len(self.retained) if unique else len(self.full_to_unique)
        if array.ndim < 1 or len(array) != size or array.dtype.kind not in "fiu":
            raise ValueError("expected real values on the declared leading node axis")
        return array

    def endpoint_audit(self, values: np.ndarray) -> dict:
        """Compare only duplicate nodes against their retained representatives."""
        array = self._values(values)
        duplicate = np.ones(len(array), dtype=bool)
        duplicate[self.retained] = False
        a = array[duplicate].reshape(int(duplicate.sum()), -1)
        b = array[self.retained[self.full_to_unique[duplicate]]].reshape(a.shape)
        finite = (np.isfinite(a) & np.isfinite(b)).all(axis=1)
        different = (a[finite] != b[finite]).any(axis=1)
        # Do not silently drop nonfinite pairs or report them as matching.
        difference = np.abs(a[finite].astype(np.float64) - b[finite].astype(np.float64))
        maximum = float(difference.max()) if difference.size else None
        return {"duplicate_nodes": len(a), "nonfinite_pairs": int((~finite).sum()),
                "mismatched_finite_pairs": int(different.sum()),
                "max_abs_finite_difference": maximum}

    def unique_values(self, values: np.ndarray, *, require_matching_endpoints: bool = True):
        """Select native retained nodes; never average or repair duplicate values."""
        array = self._values(values)
        if require_matching_endpoints:
            audit = self.endpoint_audit(array)
            if audit["nonfinite_pairs"] or audit["mismatched_finite_pairs"]:
                raise ValueError(f"nonidentical or nonfinite periodic endpoints: {audit}")
        return array[self.retained]

    def lift(self, values: np.ndarray) -> np.ndarray:
        """Recreate duplicate endpoints from unique values, explicitly (not a repair)."""
        return self._values(values, unique=True)[self.full_to_unique]

    def to_grid(self, values: np.ndarray, *, support: Literal["native", "unique"]):
        """Scatter the declared storage support into Cartesian C order; no cropping."""
        if support not in ("native", "unique"):
            raise ValueError("support must be native or unique")
        unique = support == "unique"
        array = self._values(values, unique=unique)
        shape = self.shape if unique else self.source_shape
        indices = self.unique_linear if unique else self.native_linear
        out = np.empty_like(array)
        out[indices] = array
        return out.reshape((*shape, *array.shape[1:]))


def _check_cells(cells: np.ndarray, ijk: np.ndarray, shape: tuple[int, int, int]):
    """Validate complete elementary hex tiling in bounded cell batches."""
    seen = np.zeros(prod(shape), dtype=bool)
    interior = np.empty(len(cells), dtype=bool)
    for start in range(0, len(cells), 65536):
        stop = min(start + 65536, len(cells))
        corners = ijk[cells[start:stop]]
        anchors = corners.min(axis=1)
        offsets = corners - anchors[:, None, :]
        codes = offsets @ np.array([4, 2, 1])
        if np.any(offsets > 1) or not np.all(np.sort(codes, axis=1) == np.arange(8)):
            raise ValueError("native cells must be distinct elementary Cartesian hexahedra")
        linear = np.ravel_multi_index(anchors.T, shape)
        if len(np.unique(linear)) != len(linear) or seen[linear].any():
            raise ValueError("duplicate Cartesian cell anchor")
        seen[linear] = True
        interior[start:stop] = (anchors < np.asarray(shape) - 1).all(axis=1)
    if not seen.all():
        raise ValueError("incomplete Cartesian cell tiling")
    return interior


def qualify_periodic_cartesian(
    mesh: Mesh, source_shape: tuple[int, int, int], *, lattice_tolerance: float = 1e-4,
) -> PeriodicCartesianGrid:
    """Qualify an explicit periodic box, native endpoints and elementary hex tiling.

    Tolerance is expressed in grid spacings. Shape and periodic lengths are
    supplied from audited metadata, not inferred from the number of nodes.
    """
    if (len(source_shape) != 3 or any(type(n) is not int or n < 3 for n in source_shape)
            or mesh.coordinates.shape != (prod(source_shape), 3)):
        raise ValueError("expected complete 3D endpoint-inclusive source_shape (>=3 per axis)")
    if not np.isfinite(lattice_tolerance) or not 0 < lattice_tolerance < 0.1:
        raise ValueError("invalid dimensionless lattice tolerance")
    lengths = mesh.periodic_lengths
    if lengths is None or any(length is None for length in lengths):
        raise ValueError("explicit periodic lengths on all three axes are required")
    shape = tuple(n - 1 for n in source_shape)
    spacing = tuple(float(length / n) for length, n in zip(lengths, shape, strict=True))
    dv = prod(spacing)
    if not np.isfinite(dv) or dv <= 0 or not np.isfinite(prod(lengths)):
        raise ValueError("invalid physical cell or domain volume")
    if mesh.cell_type != "hex" or mesh.cells is None or mesh.cells.shape != (prod(shape), 8):
        raise ValueError("native mesh must contain every elementary Cartesian hex")

    x = np.asarray(mesh.coordinates, dtype=np.float64)
    scaled = (x - x.min(axis=0)) / spacing
    rounded = np.rint(scaled)
    if (not np.isfinite(scaled).all() or np.any(np.abs(scaled - rounded) > lattice_tolerance)
            or np.any(rounded < 0) or np.any(rounded >= source_shape)):
        raise ValueError("coordinates do not match the declared uniform Cartesian lattice")
    ijk = rounded.astype(np.int64)
    del scaled, rounded, x
    native_linear = np.ravel_multi_index(ijk.T, source_shape)
    if not np.all(np.bincount(native_linear, minlength=prod(source_shape)) == 1):
        raise ValueError("nonbijective Cartesian coordinate mapping")
    interior_cells = _check_cells(mesh.cells, ijk, shape)
    retained = np.flatnonzero((ijk < shape).all(axis=1))
    unique_linear = np.ravel_multi_index(ijk[retained].T, shape)
    inverse = np.empty(prod(shape), dtype=np.int64)
    inverse[unique_linear] = np.arange(len(retained))
    full_to_unique = inverse[np.ravel_multi_index((ijk % shape).T, shape)]

    # Each uniform hex contributes dv/8 to each vertex. Since the tiling was
    # qualified above, the tensor-product trapezoidal weights are equivalent.
    boundary = (ijk == 0) | (ijk == shape)
    node_weights = dv * np.prod(np.where(boundary, 0.5, 1.0), axis=1)
    cell_weights = np.full(len(mesh.cells), dv)
    pushed = np.bincount(full_to_unique, weights=node_weights, minlength=prod(shape))
    if not np.allclose(pushed, dv, rtol=1e-12, atol=0):
        raise ValueError("native quadrature does not push forward to uniform periodic weights")
    for old, new in ((mesh.node_weights, node_weights), (mesh.cell_weights, cell_weights)):
        if old is not None and not np.allclose(old, new, rtol=1e-12, atol=0):
            raise ValueError("supplied weights disagree with qualified Cartesian quadrature")
    native = replace(mesh, node_weights=node_weights, cell_weights=cell_weights)
    return PeriodicCartesianGrid(native, tuple(source_shape), spacing, retained, full_to_unique,
                                 native_linear, unique_linear, interior_cells)
