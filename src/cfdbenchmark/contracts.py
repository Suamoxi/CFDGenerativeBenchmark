"""Minimal physical CFD data contracts; no model or solver dependencies."""

from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass, field
from typing import Literal

import numpy as np

Support = Literal["node", "cell"]
CONSERVATIVE_UNITS = {
    "rho": "kg/m^3",
    "rhou": "kg/(m^2*s)",
    "rhov": "kg/(m^2*s)",
    "rhow": "kg/(m^2*s)",
    "rhoE": "J/m^3",
}


def _nonempty(value: str, name: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a nonempty string")


def _numeric(values: np.ndarray, name: str) -> np.ndarray:
    array = np.asarray(values)
    if array.dtype.kind not in "fiu":
        raise TypeError(f"{name} must contain real numeric values")
    return array


def _weights(values: np.ndarray, count: int, name: str) -> np.ndarray:
    array = np.asarray(_numeric(values, name), dtype=np.float64)
    if array.shape != (count,) or not np.isfinite(array).all() or np.any(array <= 0):
        raise ValueError(f"{name} must contain one finite positive measure per point")
    if not np.isfinite(array.sum()):
        raise ValueError(f"{name} total measure must be finite")
    return array


@dataclass(frozen=True)
class Field:
    """Named by its Snapshot key; dimensional SI values on explicit support."""

    values: np.ndarray
    unit: str
    support: Support

    def __post_init__(self) -> None:
        _nonempty(self.unit, "unit")
        if self.support not in ("node", "cell"):
            raise ValueError("support must be node or cell")
        values = _numeric(self.values, "field")
        if values.ndim < 1:
            raise ValueError("field must have a leading spatial axis")
        # NaN, Inf and negative values are deliberately representable.
        object.__setattr__(self, "values", values)


@dataclass(frozen=True)
class Mesh:
    """Geometry in metres; explicit physical measures, never implicit node weights."""

    mesh_id: str
    coordinates: np.ndarray
    cells: np.ndarray | None = None
    cell_type: str | None = None
    node_weights: np.ndarray | None = None
    cell_weights: np.ndarray | None = None
    periodic_lengths: tuple[float | None, ...] | None = None

    def __post_init__(self) -> None:
        _nonempty(self.mesh_id, "mesh_id")
        x = _numeric(self.coordinates, "coordinates")
        if x.ndim != 2 or not len(x) or x.shape[1] not in (2, 3):
            raise ValueError("coordinates must have shape [N,D], N>0, D=2 or 3")
        if not np.isfinite(x).all():
            raise ValueError("coordinates must be finite")
        object.__setattr__(self, "coordinates", x)
        if self.cells is not None:
            cells = np.asarray(self.cells)
            _nonempty(self.cell_type, "cell_type")
            if cells.ndim != 2 or not cells.size or cells.dtype.kind not in "iu":
                raise ValueError("cells must be a nonempty integer connectivity matrix")
            if np.any(cells < 0) or np.any(cells >= len(x)):
                raise ValueError("cell connectivity out of range")
            object.__setattr__(self, "cells", cells)
        elif self.cell_type is not None or self.cell_weights is not None:
            raise ValueError("cell metadata requires connectivity")
        for support, values in (("node", self.node_weights), ("cell", self.cell_weights)):
            if values is not None:
                name = f"{support}_weights"
                object.__setattr__(self, name, _weights(values, self.count(support), name))
        if self.periodic_lengths is not None:
            lengths = tuple(self.periodic_lengths)
            if len(lengths) != x.shape[1] or any(
                length is not None and (not np.isfinite(length) or length <= 0)
                for length in lengths
            ):
                raise ValueError("periodic lengths must match dimensions and be positive")
            object.__setattr__(self, "periodic_lengths", lengths)

    def count(self, support: Support) -> int:
        if support == "node":
            return len(self.coordinates)
        if support == "cell" and self.cells is not None:
            return len(self.cells)
        raise ValueError(f"unavailable spatial support: {support}")

    def weights(self, support: Support) -> np.ndarray:
        self.count(support)
        weights = self.node_weights if support == "node" else self.cell_weights
        if weights is None:
            raise ValueError(f"explicit physical quadrature required for {support} support")
        return weights


@dataclass(frozen=True)
class Case:
    """Physical configuration; absent metadata is unknown, not a default value."""

    case_id: str
    eos: str | None = None
    eos_parameters: Mapping[str, float] = field(default_factory=dict)
    reference_scales: Mapping[str, float] = field(default_factory=dict)
    regime_parameters: Mapping[str, float] = field(default_factory=dict)
    boundary_conditions: Mapping[str, str] = field(default_factory=dict)
    metadata: Mapping[str, object] = field(default_factory=dict)

    def __post_init__(self) -> None:
        _nonempty(self.case_id, "case_id")
        if self.eos is not None:
            _nonempty(self.eos, "eos")
        elif self.eos_parameters:
            raise ValueError("EOS parameters require an explicit EOS")
        for mapping in (self.eos_parameters, self.reference_scales, self.regime_parameters):
            for name, value in mapping.items():
                _nonempty(name, "parameter name")
                if not np.isfinite(value):
                    raise ValueError(f"parameter {name} must be finite")
        if any(value <= 0 for value in self.reference_scales.values()):
            raise ValueError("reference scales must be positive")


@dataclass(frozen=True)
class Snapshot:
    """A physical realization, including invalid states for subsequent diagnosis."""

    sample_id: str
    mesh: Mesh
    case: Case
    fields: Mapping[str, Field]
    provenance: Mapping[str, object] = field(default_factory=dict)

    def __post_init__(self) -> None:
        _nonempty(self.sample_id, "sample_id")
        if not self.fields:
            raise ValueError("snapshot requires at least one named field")
        for name, quantity in self.fields.items():
            _nonempty(name, "field name")
            if quantity.values.shape[0] != self.mesh.count(quantity.support):
                raise ValueError(f"{name}: incompatible spatial support")
            if name in CONSERVATIVE_UNITS and (
                quantity.unit != CONSERVATIVE_UNITS[name] or quantity.values.ndim != 1
            ):
                raise ValueError(f"{name}: expected scalar in {CONSERVATIVE_UNITS[name]}")


@dataclass(frozen=True)
class Population:
    """Lazy, reiterable ensemble. IDs are identities, not implicit pairings."""

    population_id: str
    role: Literal["reference", "generated"]
    split: str
    sample_ids: tuple[str, ...]
    loader: Callable[[str], Snapshot]

    def __post_init__(self) -> None:
        _nonempty(self.population_id, "population_id")
        _nonempty(self.split, "split")
        if self.role not in ("reference", "generated"):
            raise ValueError("invalid population role")
        ids = tuple(self.sample_ids)
        if not ids or len(set(ids)) != len(ids):
            raise ValueError("population requires unique nonempty sample IDs")
        for sample_id in ids:
            _nonempty(sample_id, "sample_id")
        if not callable(self.loader):
            raise TypeError("loader must be callable")
        object.__setattr__(self, "sample_ids", ids)

    def __len__(self) -> int:
        return len(self.sample_ids)

    def __iter__(self) -> Iterator[Snapshot]:
        for sample_id in self.sample_ids:
            snapshot = self.loader(sample_id)
            if not isinstance(snapshot, Snapshot) or snapshot.sample_id != sample_id:
                raise ValueError(f"loader did not return requested snapshot {sample_id}")
            yield snapshot
