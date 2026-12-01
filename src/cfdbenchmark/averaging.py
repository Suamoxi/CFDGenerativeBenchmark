"""Physical integration and spatial/Favre/ensemble averaging."""

from collections.abc import Iterable
from math import fsum, isfinite

import numpy as np

from .contracts import CONSERVATIVE_UNITS, Field, Mesh


def _inputs(quantity: Field, mesh: Mesh) -> tuple[np.ndarray, np.ndarray]:
    weights = mesh.weights(quantity.support)
    values = np.asarray(quantity.values, dtype=np.float64)
    if values.shape[0] != len(weights) or not np.isfinite(values).all():
        raise ValueError("averaging requires finite values on matching spatial support")
    return values, weights


def _reduce(values: np.ndarray, weights: np.ndarray) -> np.ndarray:
    result = np.tensordot(weights, values, axes=(0, 0))
    if not np.isfinite(result).all():
        raise ValueError("nonfinite quadrature result")
    return result


def integrate(quantity: Field, mesh: Mesh) -> np.ndarray:
    """Integral with physical measures; trailing components are preserved."""
    values, weights = _inputs(quantity, mesh)
    return _reduce(values, weights)


def spatial_mean(quantity: Field, mesh: Mesh) -> np.ndarray:
    """Volume mean in 3D; area mean in 2D."""
    values, weights = _inputs(quantity, mesh)
    return _reduce(values, weights / weights.sum())


def favre_mean(quantity: Field, density: Field, mesh: Mesh) -> np.ndarray:
    """Density-weighted spatial mean, not a scale-dependent spatial filter."""
    values, weights = _inputs(quantity, mesh)
    if density.support != quantity.support or density.unit != CONSERVATIVE_UNITS["rho"]:
        raise ValueError("density support and SI unit must match")
    rho, _ = _inputs(density, mesh)
    if rho.ndim != 1 or np.any(rho <= 0):
        raise ValueError("Favre averaging requires strictly positive scalar density")
    mass = weights * rho
    total = mass.sum()
    if not np.isfinite(total) or total <= 0:
        raise ValueError("total mass must be finite and positive")
    return _reduce(values, mass / total)


def ensemble_mean(observables: Iterable[float]) -> float:
    """Equal-realization mean of finite scalar observables; consume once."""
    count = 0

    def checked():
        nonlocal count
        for value in observables:
            value = float(value)
            if not isfinite(value):
                raise ValueError("ensemble mean requires finite observables")
            count += 1
            yield value

    total = fsum(checked())
    if not count:
        raise ValueError("empty ensemble")
    return total / count
