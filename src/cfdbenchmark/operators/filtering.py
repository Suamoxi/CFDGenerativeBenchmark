"""Positive same-grid filters on a qualified unique uniform periodic lattice."""

from numbers import Integral, Real

import numpy as np


def _positive_real(value, name):
    if (isinstance(value, (bool, np.bool_)) or not isinstance(value, Real)
            or not np.isfinite(value) or value <= 0):
        raise ValueError(f"{name} must be finite and positive")
    return float(value)


def _axis_weights(n, ratio, kind):
    indices = np.arange(n)
    distance = np.minimum(indices, n-indices).astype(np.float64)
    if kind == "top_hat":
        # Integrate the centered box against piecewise-constant unit dual cells.
        # Include the opposite periodic image at the seam (not just one image).
        def overlap(d):
            return np.clip(.5*(ratio+1.)-d, 0., min(1., ratio))

        weights = (overlap(distance)+overlap(n-distance))/ratio
    else:
        # Minimum-image sampled Gaussian with sigma=Delta/sqrt(12).
        with np.errstate(over="ignore", under="ignore"):
            weights = np.exp(-6.*(distance/ratio)**2)
    # Match the legacy raw-coefficient truncation, then normalize.
    weights[weights <= 1e-15] = 0.
    weights /= weights.sum()
    weights.setflags(write=False)
    return weights


class PeriodicSpatialFilter:
    """Separable positive convolution, with an explicit isotropic width in metres.

    Spatial axes are first, followed by optional component axes. Geometry and
    unique periodic storage order must already be qualified by the caller.
    No downsampling, interpolation, or modification of input values.
    """

    def __init__(self, shape, spacing, *, width_m, kind="top_hat"):
        shape, spacing = tuple(shape), tuple(spacing)
        if (len(shape) != 3 or any(isinstance(n, (bool, np.bool_))
                or not isinstance(n, Integral) or n < 2 for n in shape)):
            raise ValueError("shape must contain three integer dimensions >= 2")
        if len(spacing) != 3:
            raise ValueError("spacing must contain three positive physical steps")
        self.shape = tuple(int(n) for n in shape)
        self.spacing = tuple(_positive_real(h, "spacing") for h in spacing)
        self.width_m = _positive_real(width_m, "width_m")
        if kind not in ("top_hat", "gaussian"):
            raise ValueError("kind must be top_hat or gaussian")
        self.kind = kind
        lengths = tuple(n*h for n, h in zip(self.shape, self.spacing, strict=True))
        if not np.isfinite(lengths).all() or self.width_m > min(lengths):
            raise ValueError("filter width must not exceed any physical domain length")
        ratios = tuple(self.width_m/h for h in self.spacing)
        if not np.isfinite(ratios).all() or min(ratios) <= 0.:
            raise ValueError("nonrepresentable filter width in grid units")
        self.axis_weights = tuple(_axis_weights(n, min(r, n), kind)
                                  for n, r in zip(self.shape, ratios, strict=True))

    def __call__(self, field):
        raw = np.asarray(field)
        if raw.dtype.kind not in "fiu" or raw.ndim < 3 or raw.shape[:3] != self.shape or not raw.size:
            raise ValueError("expected a real field on the declared three spatial axes")
        result = np.asarray(raw, dtype=np.float64)
        if not np.isfinite(result).all():
            raise ValueError("filter requires finite values on the entire support")
        with np.errstate(over="ignore", invalid="ignore", under="ignore"):
            for axis, weights in enumerate(self.axis_weights):
                if weights[0] == 1.:
                    continue
                filtered = weights[0]*result
                for shift in np.flatnonzero(weights[1:])+1:
                    filtered += weights[shift]*np.roll(result, int(shift), axis=axis)
                if not np.isfinite(filtered).all():
                    raise ValueError("nonrepresentable filtered field")
                result = filtered
        # Identity filters also return an independently owned float64 array.
        return result.copy() if np.shares_memory(result, raw) else result
