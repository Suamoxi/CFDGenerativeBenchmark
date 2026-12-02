"""Piecewise-linear caloric law with an explicit zero-temperature datum."""

from collections.abc import Mapping

import numpy as np


def caloric_table(table, gas_constant):
    """Validate and return T, e(T), interval cv; no extrapolation is defined."""
    if not isinstance(table, Mapping) or set(table) != {
        "temperature_K", "specific_internal_energy_J_kg"
    }:
        raise ValueError("explicit temperature_K and specific_internal_energy_J_kg table required")
    arrays = [np.asarray(table[name]) for name in ("temperature_K", "specific_internal_energy_J_kg")]
    if any(a.dtype.kind not in "fiu" or a.ndim != 1 for a in arrays):
        raise ValueError("caloric table must contain real one-dimensional arrays")
    t, e = (a.astype(np.float64) for a in arrays)
    if (len(t) < 2 or e.shape != t.shape or t[0] != 0 or not np.isfinite(t).all()
            or not np.isfinite(e).all() or np.any(np.diff(t) <= 0) or np.any(np.diff(e) <= 0)):
        raise ValueError("caloric table must start at 0 K and have strictly increasing finite T and e")
    with np.errstate(over="ignore", invalid="ignore", divide="ignore", under="ignore"):
        cv = np.diff(e) / np.diff(t)
        cp = cv + gas_constant
        gamma = 1 + gas_constant / cv
    if not np.isfinite(cv).all() or np.any(cv <= 0) or not np.isfinite(cp).all() or not np.isfinite(gamma).all():
        raise ValueError("caloric table requires finite positive specific heats and finite gamma")
    return t, e, cv


def invert_caloric_energy(energy, table):
    """Return temperature and cv, NaN outside the closed tabulated energy range.

    At interior knots choose the right interval, at the last knot the left.
    """
    t, e, cv = table
    valid = np.isfinite(energy) & (energy >= e[0]) & (energy <= e[-1])
    temperature = np.full(energy.shape, np.nan, dtype=np.float64)
    heat_capacity = temperature.copy()
    temperature[valid] = np.interp(energy[valid], e, t)
    interval = np.minimum(np.searchsorted(e, energy[valid], side="right") - 1, len(cv) - 1)
    heat_capacity[valid] = cv[interval]
    return temperature, heat_capacity


def relative_thermal_entropy(temperature, reference_temperature, table):
    """Integral of cv(T)/T for the piecewise-linear caloric law, not a solver entropy-table fit."""
    t, _, cv = table
    knots = np.log(t[1:])
    cumulative = np.r_[0., np.cumsum(cv[1:] * np.diff(knots))]

    def primitive(x):
        interval = np.minimum(np.searchsorted(t, x, side="right") - 1, len(cv) - 1)
        anchor = np.maximum(interval, 1) - 1
        return cumulative[anchor] + cv[interval] * (np.log(x) - knots[anchor])

    return primitive(temperature) - primitive(reference_temperature)
