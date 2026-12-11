"""Qualified numerical discretizations, independent of generator architecture."""

from .cartesian import PeriodicCartesianGrid, qualify_periodic_cartesian

from .differential import gradient_divcurl, periodic_divcurl, periodic_velocity_gradient, strain_rate

from .filtering import PeriodicSpatialFilter

from .restriction import PeriodicBlockRestriction
from .dual_volume import PeriodicDualVolumeRestriction
from .constraint_projection import PeriodicConstraintProjector

__all__ = ["PeriodicConstraintProjector", "PeriodicBlockRestriction", "PeriodicDualVolumeRestriction", "PeriodicSpatialFilter", "PeriodicCartesianGrid", "qualify_periodic_cartesian", "periodic_divcurl",
           "periodic_velocity_gradient", "gradient_divcurl", "strain_rate"]
