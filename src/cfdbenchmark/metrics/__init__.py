"""Physical diagnostics on qualified CFD snapshots."""

from .conservative import conservative_report, periodic_conservative_report

__all__ = ["conservative_report", "periodic_conservative_report"]
