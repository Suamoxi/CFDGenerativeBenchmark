"""Architecture-independent physical evaluation of CFD populations."""

from .averaging import ensemble_mean, favre_mean, integrate, spatial_mean
from .contracts import CONSERVATIVE_UNITS, Case, Field, Mesh, Population, Snapshot

__all__ = [
    "CONSERVATIVE_UNITS",
    "Case",
    "Field",
    "Mesh",
    "Population",
    "Snapshot",
    "ensemble_mean",
    "favre_mean",
    "integrate",
    "spatial_mean",
]
