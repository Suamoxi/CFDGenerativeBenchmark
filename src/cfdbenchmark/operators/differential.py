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


def periodic_velocity_gradient(velocity, spacing):
    """Return A[..., i, j] = d_j u_i in s^-1, shape [Nx,Ny,Nz,3,3].

    Use the same centered stencil as periodic_divcurl on the unique periodic
    grid, with at least three points per direction. The caller qualifies the
    geometry. Allocate one gradient tensor and form one derivative at a time.
    """
    u, h = _velocity_grid(velocity, spacing, min_size=3)
    if any(not np.isfinite(2*dx) for dx in h):
        raise ValueError("nonrepresentable centered stencil spacing")
    gradient = np.empty((*u.shape[:3], 3, 3), dtype=np.float64)
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        for i in range(3):
            for j in range(3):
                derivative = _difference(u[..., i], j, h)
                if not np.isfinite(derivative).all():
                    raise ValueError("nonfinite centered derivative")
                gradient[..., i, j] = derivative
    return gradient


def _gradient_tensor(gradient):
    raw = np.asarray(gradient)
    if raw.dtype.kind not in "fiu":
        raise ValueError("velocity gradient must be real numeric")
    a = np.asarray(raw, dtype=np.float64)
    if a.ndim < 2 or a.shape[-2:] != (3, 3) or not a.size or not np.isfinite(a).all():
        raise ValueError("expected finite velocity gradient [...,3,3]")
    return a


def gradient_divcurl(gradient):
    """Return trace(A) and curl(u) from A[...,i,j]=d_j u_i, in s^-1."""
    a = _gradient_tensor(gradient)
    with np.errstate(over="ignore", invalid="ignore"):
        div = a[..., 0, 0] + a[..., 1, 1] + a[..., 2, 2]
        curl = np.empty((*a.shape[:-2], 3), dtype=np.float64)
        for i, j, k in ((0, 1, 2), (1, 2, 0), (2, 0, 1)):
            curl[..., i] = a[..., k, j] - a[..., j, k]
    if not np.isfinite(div).all() or not np.isfinite(curl).all():
        raise ValueError("nonfinite gradient-derived divergence or vorticity")
    return div, curl


def strain_rate(gradient, *, deviatoric=False):
    """Symmetric strain S, or S*=S-tr(A) I/3, in s^-1.

    Algebra is pointwise on any leading support, using the same index
    convention as periodic_velocity_gradient. Return a new tensor.
    """
    if type(deviatoric) is not bool:
        raise ValueError("deviatoric must be boolean")
    a = _gradient_tensor(gradient)
    s = np.empty_like(a)
    with np.errstate(over="ignore", invalid="ignore"):
        dilation = (a[..., 0, 0] + a[..., 1, 1] + a[..., 2, 2])/3. if deviatoric else 0.
        for i in range(3):
            s[..., i, i] = a[..., i, i] - dilation
            for j in range(i+1, 3):
                s[..., i, j] = .5*a[..., i, j] + .5*a[..., j, i]
                s[..., j, i] = s[..., i, j]
    if not np.isfinite(s).all():
        raise ValueError("nonfinite strain rate")
    return s
