"""Qualified numerical discretizations, independent of generator architecture."""

from .cartesian import PeriodicCartesianGrid, qualify_periodic_cartesian

__all__ = ["PeriodicCartesianGrid", "qualify_periodic_cartesian"]
