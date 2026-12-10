"""Direct positive restriction between independent uniform periodic dual volumes."""

from math import prod

import numpy as np

from .restriction import _triplet


_GEOMETRY_RTOL = 1e-12


def _axis_overlap(n, m, phase):
    """Sparse overlap rows in fine-cell units; no small-weight truncation."""
    ratio = n / m
    # Fine dual-cell i occupies [i, i+1] after shifting the origin by h/2.
    edges = phase + .5 + (np.arange(m + 1, dtype=np.float64) - .5) * ratio
    rows = []
    column = np.zeros(n, dtype=np.float64)
    width_error = 0.
    for left, right in zip(edges[:-1], edges[1:], strict=True):
        indices = np.arange(int(np.floor(left)), int(np.ceil(right)), dtype=np.intp)
        overlap = np.minimum(right, indices + 1.) - np.maximum(left, indices)
        keep = overlap > 0.
        indices, overlap = indices[keep] % n, overlap[keep]
        total = float(overlap.sum())
        if not np.isfinite(total) or total <= 0.:
            raise ValueError("nonrepresentable periodic overlap row")
        width_error = max(width_error, abs(total / ratio - 1.))
        weights = overlap / total
        np.add.at(column, indices, ratio * weights)
        indices.setflags(write=False)
        weights.setflags(write=False)
        rows.append((indices, weights))
    row_error = max(abs(float(w.sum()) - 1.) for _, w in rows)
    column_error = float(np.max(np.abs(column - 1.)))
    if max(width_error, row_error, column_error) > _GEOMETRY_RTOL:
        raise ValueError("periodic overlap fails width, constant or volume conservation qualification")
    return tuple(rows), (width_error, row_error, column_error)


class PeriodicDualVolumeRestriction:
    """Piecewise-constant fine dual cells averaged onto specified coarse cells.

    All spatial axes are uniform, periodic and co-located; arbitrary trailing
    components are supported. Same-size shifted grids are permitted, refinement
    is not. Target spacing is canonicalized to the common fine periodic length
    after checking its declared value. This operator has no assumed prolongation,
    nested composition or derivative commutation property.
    """

    def __init__(self, shape, spacing, *, origin, target_shape, target_spacing, target_origin):
        self.shape = _triplet(shape, "shape", integer=True, positive=True)
        self.spacing = _triplet(spacing, "spacing", positive=True)
        self.origin = _triplet(origin, "origin")
        self.coarse_shape = _triplet(target_shape, "target shape", integer=True, positive=True)
        declared = _triplet(target_spacing, "target spacing", positive=True)
        self.coarse_origin = _triplet(target_origin, "target origin")
        if any(m < 2 or m > n for n, m in zip(self.shape, self.coarse_shape, strict=True)):
            raise ValueError("target dimensions must be >= 2 and <= fine dimensions")
        self.lengths = tuple(n*h for n,h in zip(self.shape, self.spacing, strict=True))
        target_lengths = tuple(m*h for m,h in zip(self.coarse_shape, declared, strict=True))
        if not np.isfinite((*self.lengths, *target_lengths)).all() or min(self.lengths) <= 0.:
            raise ValueError("nonrepresentable periodic lengths")
        if not np.allclose(target_lengths, self.lengths, rtol=_GEOMETRY_RTOL, atol=0.):
            raise ValueError("fine and target periodic lengths must match")
        self.declared_target_spacing = declared
        self.coarse_spacing = tuple(L/m for L,m in zip(self.lengths, self.coarse_shape, strict=True))
        self.fine_cell_volume = prod(self.spacing)
        self.coarse_cell_volume = prod(self.coarse_spacing)
        self.volume = prod(self.lengths)
        positive = (self.fine_cell_volume, self.coarse_cell_volume, self.volume)
        if not np.isfinite(positive).all() or min(positive) <= 0.:
            raise ValueError("nonrepresentable physical volume")
        # Qualify the ideal lattices before constructing overlap stencils.
        self._axes(coarse=False)
        self._axes(coarse=True)
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            offsets = np.asarray(self.coarse_origin) - np.asarray(self.origin)
            phases = np.remainder(offsets, self.lengths) / self.spacing
        if not np.isfinite(phases).all():
            raise ValueError("nonrepresentable relative periodic origin")
        axes = [_axis_overlap(n,m,phase) for n,m,phase in zip(
            self.shape, self.coarse_shape, phases, strict=True)]
        self.stencils = tuple(rows for rows,_ in axes)
        self.axis_errors = tuple(errors for _,errors in axes)
        self.identity_axes = tuple(
            n == m and all(len(i) == 1 and i[0] == k and w[0] == 1.
                           for k,(i,w) in enumerate(rows))
            for n,m,rows in zip(self.shape, self.coarse_shape, self.stencils, strict=True))
        self.is_identity = all(self.identity_axes)

    @classmethod
    def from_grids(cls, fine, target):
        from .cartesian import PeriodicCartesianGrid

        if not isinstance(fine, PeriodicCartesianGrid) or not isinstance(target, PeriodicCartesianGrid):
            raise ValueError("qualified fine and target PeriodicCartesianGrid required")
        return cls(fine.shape, fine.spacing, origin=fine.native_mesh.coordinates.min(axis=0),
                   target_shape=target.shape, target_spacing=target.spacing,
                   target_origin=target.native_mesh.coordinates.min(axis=0))

    def __call__(self, field):
        raw = np.asarray(field)
        if raw.dtype.kind not in "fiu" or raw.ndim < 3 or raw.shape[:3] != self.shape or not raw.size:
            raise ValueError("expected finite real field on the declared fine Cartesian support")
        result = np.asarray(raw, dtype=np.float64)
        if not np.isfinite(result).all():
            raise ValueError("restriction requires finite values on the entire support")
        with np.errstate(over="ignore", invalid="ignore", under="ignore"):
            for axis, rows in enumerate(self.stencils):
                if self.identity_axes[axis]:
                    continue
                source = np.moveaxis(result, axis, 0)
                target = np.empty((len(rows), *source.shape[1:]), dtype=np.float64)
                for j,(indices,weights) in enumerate(rows):
                    target[j] = weights[0] * source[indices[0]]
                    for i,w in zip(indices[1:], weights[1:], strict=True):
                        target[j] += w * source[i]
                if not np.isfinite(target).all():
                    raise ValueError("nonrepresentable restricted field")
                result = np.moveaxis(target, 0, axis)
        return result.copy() if np.shares_memory(result, raw) else result

    def _axes(self, *, coarse):
        shape = self.coarse_shape if coarse else self.shape
        spacing = self.coarse_spacing if coarse else self.spacing
        origin = self.coarse_origin if coarse else self.origin
        with np.errstate(over="ignore", invalid="ignore"):
            axes = [o+h*np.arange(n) for n,h,o in zip(shape, spacing, origin, strict=True)]
        if any(not np.isfinite(a).all() or np.any(np.diff(a) <= 0.) for a in axes):
            raise ValueError("nonrepresentable lattice coordinates")
        return axes

    def coordinates(self, *, coarse):
        """Canonical C-order coordinates of the declared unique lattice."""
        return np.stack(np.meshgrid(*self._axes(coarse=coarse), indexing="ij"), axis=-1).reshape(-1, 3)

    def metadata(self):
        return dict(kind="direct_dual_volume_overlap", fine_shape=list(self.shape),
                    coarse_shape=list(self.coarse_shape), fine_spacing_m=list(self.spacing),
                    coarse_spacing_m=list(self.coarse_spacing),
                    declared_target_spacing_m=list(self.declared_target_spacing),
                    fine_origin_m=list(self.origin), coarse_origin_m=list(self.coarse_origin),
                    periodic_lengths_m=list(self.lengths), fine_cell_volume_m3=self.fine_cell_volume,
                    coarse_cell_volume_m3=self.coarse_cell_volume, physical_volume_m3=self.volume,
                    reconstruction="piecewise_constant_nodal_dual_cells", prolongation=None,
                    identity=self.is_identity, qualification_tolerance=_GEOMETRY_RTOL,
                    axis_raw_width_relative_error=[e[0] for e in self.axis_errors],
                    axis_constant_error=[e[1] for e in self.axis_errors],
                    axis_volume_relative_error=[e[2] for e in self.axis_errors])
