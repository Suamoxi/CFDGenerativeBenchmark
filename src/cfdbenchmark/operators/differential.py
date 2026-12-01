"""Second-order centered periodic differences on a qualified unique Cartesian grid."""

import numpy as np


def _velocity_grid(velocity, spacing, *, min_size=2):
    raw = np.asarray(velocity)
    if raw.dtype.kind not in "fiu":
        raise ValueError("velocity must be real numeric")
    u = np.asarray(raw, dtype=np.float64)
    if (u.ndim != 4 or u.shape[-1] != 3 or min(u.shape[:3]) < min_size
            or not np.isfinite(u).all()):
        raise ValueError(f"expected finite velocity [Nx,Ny,Nz,3], min size {min_size}")
    h = tuple(float(v) for v in spacing)
    if len(h) != 3 or any(not np.isfinite(v) or v <= 0 for v in h):
        raise ValueError("three positive finite physical spacings required")
    return u, h


def _difference(q, axis, spacing):
    return (np.roll(q, -1, axis=axis) - np.roll(q, 1, axis=axis)) / (2*spacing[axis])


def periodic_divcurl(velocity, spacing):
    """Return div(u) [Nx,Ny,Nz] and curl(u) [Nx,Ny,Nz,3], both in s^-1.

    Input is already in unique Cartesian order; spacing is in metres. Only
    one component derivative is formed at a time (no full gradient tensor).
    """
    u, h = _velocity_grid(velocity, spacing, min_size=3)
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        div = _difference(u[..., 0], 0, h)
        for axis in (1, 2):
            div += _difference(u[..., axis], axis, h)
        curl = np.empty_like(u)
        for i, j, k in ((0, 1, 2), (1, 2, 0), (2, 0, 1)):
            curl[..., i] = _difference(u[..., k], j, h) - _difference(u[..., j], k, h)
    if not np.isfinite(div).all() or not np.isfinite(curl).all():
        raise ValueError("nonfinite centered derivative")
    return div, curl
