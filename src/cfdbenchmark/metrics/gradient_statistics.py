"""Scalar kinematics of the full compressible velocity-gradient tensor."""

import numpy as np

from ..operators.differential import _gradient_tensor, gradient_divcurl, strain_rate
from .statistics import _finite


GRADIENT_UNITS = {
    **{f"grad_{i}_{j}": "1/s" for i in "uvw" for j in "xyz"},
    "divergence": "1/s",
    **{f"vorticity_{j}": "1/s" for j in "xyz"},
    "divergence_squared": "1/s^2", "vorticity_squared": "1/s^2",
    "gradient_squared": "1/s^2", "strain_squared": "1/s^2",
    "deviatoric_strain_squared": "1/s^2",
    "Q_gradient": "1/s^2", "R_gradient": "1/s^3",
}


def velocity_gradient_fields(gradient):
    """Co-located scalar fields for A[...,i,j]=partial_j u_i (SI).

    Q and R are the second and third characteristic-polynomial coefficients
    of the full compressible tensor: det(lambda I-A)=lambda^3-theta*lambda^2
    +Q*lambda+R. Q is not the incompressible Q criterion at nonzero trace.
    Component fields are read-only by convention views of the input tensor.
    """
    a = _gradient_tensor(gradient)
    theta, omega = gradient_divcurl(a)
    s = strain_rate(a, deviatoric=True)
    fields = {f"grad_{i}_{j}": a[..., m, n] for m, i in enumerate("uvw") for n, j in enumerate("xyz")}
    fields.update(divergence=theta, **{f"vorticity_{j}": omega[..., n] for n, j in enumerate("xyz")})
    with np.errstate(over="ignore", invalid="ignore", under="ignore"):
        d2 = theta**2
        w2 = np.einsum("...i,...i->...", omega, omega)
        a2 = np.einsum("...ij,...ij->...", a, a)
        s2 = np.einsum("...ij,...ij->...", s, s)
        # Sum of principal 2x2 minors; valid for nonzero trace.
        q = sum(a[..., i, i]*a[..., j, j]-a[..., i, j]*a[..., j, i]
                for i, j in ((0, 1), (0, 2), (1, 2)))
        r = -np.linalg.det(a)
        fields.update(divergence_squared=d2, vorticity_squared=w2, gradient_squared=a2,
                      strain_squared=s2+d2/3., deviatoric_strain_squared=s2, Q_gradient=q, R_gradient=r)
    for value in fields.values():
        _finite(value)
    return fields


def periodic_gradient_budget(fields):
    """Full uniform periodic-domain identity residuals in s^-2 (not pointwise)."""
    d2, w2, a2, s2 = (float(np.mean(fields[name])) for name in (
        "divergence_squared", "vorticity_squared", "gradient_squared", "deviatoric_strain_squared"))
    budget = dict(gradient_norm=a2, divergence=d2, vorticity=w2, twice_deviatoric_strain=2*s2,
                  gradient_closure_error=a2-(d2+w2), strain_closure_error=2*s2-(w2+4*d2/3))
    _finite(list(budget.values()))
    return budget
