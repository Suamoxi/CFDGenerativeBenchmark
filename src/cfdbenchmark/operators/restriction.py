"""Nested positive volume restriction on uniform periodic nodal-dual cells."""

from math import prod
from numbers import Integral, Real

import numpy as np


def _triplet(values, name, *, integer=False, positive=False):
    if (not isinstance(values, (tuple, list, np.ndarray))
            or (isinstance(values, np.ndarray) and values.ndim != 1) or len(values) != 3):
        raise ValueError(f"{name} must contain three entries")
    out = []
    for value in values:
        if (isinstance(value, (bool, np.bool_)) or not isinstance(value, Integral if integer else Real)
                or not np.isfinite(value) or (positive and value <= 0)):
            raise ValueError(f"invalid {name}")
        out.append(int(value) if integer else float(value))
    return tuple(out)


class PeriodicBlockRestriction:
    """Fine dual-cell averages to exact parent-volume averages.

    Arrays use Cartesian order (nx, ny, nz, ...). Origin is the fine node at
    index (0,0,0), not the left boundary of its dual cell. The aggregate
    centers are derived, not assumed to be nodes of a supplied LES grid.
    """

    def __init__(self, shape, spacing, *, origin, factors):
        self.shape = _triplet(shape, "shape", integer=True, positive=True)
        self.spacing = _triplet(spacing, "spacing", positive=True)
        self.origin = _triplet(origin, "origin")
        self.factors = _triplet(factors, "factors", integer=True, positive=True)
        if any(n % r or n//r < 2 for n, r in zip(self.shape, self.factors, strict=True)):
            raise ValueError("factors must divide fine dimensions with coarse dimensions >= 2")
        self.coarse_shape = tuple(n//r for n, r in zip(self.shape, self.factors, strict=True))
        self.coarse_spacing = tuple(r*h for r, h in zip(self.factors, self.spacing, strict=True))
        self.coarse_origin = tuple(o+.5*(r-1)*h for o, r, h in zip(self.origin, self.factors, self.spacing, strict=True))
        self.lengths = tuple(n*h for n, h in zip(self.shape, self.spacing, strict=True))
        self.fine_cell_volume = prod(self.spacing)
        self.coarse_cell_volume = prod(self.coarse_spacing)
        self.volume = prod(self.lengths)
        positive = (*self.coarse_spacing, *self.lengths, self.fine_cell_volume, self.coarse_cell_volume, self.volume)
        if not np.isfinite((*positive, *self.coarse_origin)).all() or min(positive) <= 0:
            raise ValueError("nonrepresentable restriction geometry")

    @classmethod
    def from_grid(cls, grid, *, factors):
        from .cartesian import PeriodicCartesianGrid

        if not isinstance(grid, PeriodicCartesianGrid):
            raise ValueError("qualified PeriodicCartesianGrid required")
        return cls(grid.shape, grid.spacing, origin=grid.native_mesh.coordinates.min(axis=0), factors=factors)

    def require_target(self, shape, spacing, origin, *, lattice_tolerance=1e-6):
        """Require matching ordered aggregate lattice, modulo whole-box translations.

        Tolerance is dimensionless in units of coarse spacing. A cyclic shift
        by a coarse node is not accepted: it changes Cartesian index alignment.
        """
        n = _triplet(shape, "target shape", integer=True, positive=True)
        h = np.asarray(_triplet(spacing, "target spacing", positive=True))
        o = np.asarray(_triplet(origin, "target origin"))
        if (isinstance(lattice_tolerance, (bool, np.bool_)) or not isinstance(lattice_tolerance, Real)
                or not np.isfinite(lattice_tolerance) or not 0 <= lattice_tolerance < .25):
            raise ValueError("invalid lattice_tolerance")
        H = np.asarray(self.coarse_spacing)
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            shift = (o-np.asarray(self.coarse_origin))/np.asarray(self.lengths)
            offset = np.abs(shift-np.rint(shift))*np.asarray(self.coarse_shape)
            spacing_error = np.abs(h/H-1.)*np.asarray(self.coarse_shape)
        if (n != self.coarse_shape or not np.isfinite(offset).all() or not np.isfinite(spacing_error).all()
                or np.any(offset > lattice_tolerance) or np.any(spacing_error > lattice_tolerance)):
            raise ValueError("target lattice does not match the ordered nested aggregate geometry")

    def _values(self, values, shape):
        raw = np.asarray(values)
        if raw.dtype.kind not in "fiu" or raw.ndim < 3 or raw.shape[:3] != shape or not raw.size:
            raise ValueError(f"expected finite real values on leading Cartesian shape {shape}")
        x = np.asarray(raw, dtype=np.float64)
        if not np.isfinite(x).all():
            raise ValueError("restriction requires finite values on the entire support")
        return x

    def __call__(self, fine_field):
        x = self._values(fine_field, self.shape)
        nx, ny, nz = self.coarse_shape
        rx, ry, rz = self.factors
        if self.factors == (1, 1, 1):
            return x.copy()
        groups = x.reshape(nx, rx, ny, ry, nz, rz, *x.shape[3:])
        with np.errstate(over="ignore", invalid="ignore"):
            y = groups.mean(axis=(1, 3, 5))
        if not np.isfinite(y).all():
            raise ValueError("nonrepresentable restricted field")
        return y

    def prolong(self, coarse_field):
        """Piecewise-constant right inverse on nested child volumes (not interpolation)."""
        x = self._values(coarse_field, self.coarse_shape)
        for axis, factor in enumerate(self.factors):
            x = np.repeat(x, factor, axis=axis)
        return x

    def residual(self, fine_field):
        """Signed conservative subfilter residual with Q r = 0 in exact arithmetic."""
        x = self._values(fine_field, self.shape)
        with np.errstate(over="ignore", invalid="ignore"):
            result = x-self.prolong(self(x))
        if not np.isfinite(result).all():
            raise ValueError("nonrepresentable restriction residual")
        return result

    def coordinates(self, *, coarse):
        """Derived Cartesian centers, in C order, with no endpoint duplication."""
        shape = self.coarse_shape if coarse else self.shape
        spacing = self.coarse_spacing if coarse else self.spacing
        origin = self.coarse_origin if coarse else self.origin
        axes = [o+h*np.arange(n) for n, h, o in zip(shape, spacing, origin, strict=True)]
        x = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 3)
        if not np.isfinite(x).all() or any(np.any(np.diff(a) <= 0) for a in axes):
            raise ValueError("nonrepresentable lattice coordinates")
        return x

    def metadata(self):
        return dict(kind="nested_dual_volume_average", factors=list(self.factors),
                    fine_shape=list(self.shape), coarse_shape=list(self.coarse_shape),
                    fine_spacing_m=list(self.spacing), coarse_spacing_m=list(self.coarse_spacing),
                    fine_origin_m=list(self.origin), coarse_origin_m=list(self.coarse_origin),
                    periodic_lengths_m=list(self.lengths), fine_cell_volume_m3=self.fine_cell_volume,
                    coarse_cell_volume_m3=self.coarse_cell_volume, physical_volume_m3=self.volume,
                    reconstruction="piecewise_constant_nodal_dual_cells", prolongation="parent_constant")
