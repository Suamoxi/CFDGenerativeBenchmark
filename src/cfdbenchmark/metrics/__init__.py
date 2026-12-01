"""Physical diagnostics on qualified CFD snapshots."""

from .conservative import conservative_report, periodic_conservative_report
from .statistics import (
    compare_global_integrals, compare_population_statistics, compare_scalar_observations,
    population_statistics, snapshot_statistics, wasserstein_1d, weighted_covariance,
    weighted_histogram, weighted_moments, weighted_quantiles,
)

__all__ = [
    "conservative_report", "periodic_conservative_report", "compare_global_integrals",
    "compare_population_statistics", "compare_scalar_observations", "population_statistics",
    "snapshot_statistics", "wasserstein_1d", "weighted_covariance", "weighted_histogram",
    "weighted_moments", "weighted_quantiles",
]
