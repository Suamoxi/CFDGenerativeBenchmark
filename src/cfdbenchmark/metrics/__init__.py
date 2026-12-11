"""Physical diagnostics on qualified CFD snapshots."""

from .conservative import conservative_report, periodic_conservative_report
from .statistics import (
    compare_global_integrals, compare_population_statistics, compare_scalar_observations,
    population_statistics, snapshot_statistics, wasserstein_1d, weighted_covariance,
    weighted_histogram, weighted_moments, weighted_quantiles,
)

from .multiscale import (
    compare_multiscale_statistics, population_multiscale_statistics, scalar_spectrum,
    snapshot_multiscale_statistics, velocity_energy_spectrum, velocity_spatial_statistics,
)

from .compressibility import (
    divcurl_statistics, helmholtz_covariance, helmholtz_decomposition,
    snapshot_compressibility_statistics, velocity_wrap_statistics,
)

from .thermodynamics import (
    EOS_MODEL, TABULATED_EOS_MODEL, THERMODYNAMIC_UNITS, augment_snapshot_thermodynamics,
    compare_native_thermodynamics, configure_case_thermodynamics,
    reconstruct_thermodynamics, thermodynamic_report,
)

from .favre import favre_velocity_report
from .favre_spectrum import favre_energy_spectrum, snapshot_favre_energy_spectrum

from .joint_statistics import (
    DEFAULT_THERMODYNAMIC_PAIRS, weighted_joint_histogram, reference_joint_bins,
    snapshot_joint_statistics, population_joint_statistics, compare_joint_statistics,
)

from .spectral_binning import resolve_spectral_binning

from .pressure_dilatation import (
    pressure_dilatation, pressure_dilatation_statistics, snapshot_pressure_dilatation,
)

from .transport import (
    CONSTANT_VISCOSITY, SUTHERLAND_VISCOSITY, configure_case_transport,
    dynamic_viscosities, sutherland_viscosity,
)
from .dissipation import (
    viscous_dissipation, viscous_dissipation_statistics, snapshot_viscous_dissipation,
)

from .gradient_statistics import GRADIENT_UNITS, velocity_gradient_fields, periodic_gradient_budget

from .filtered_favre import filtered_favre_moments, snapshot_filtered_favre_moments

from .sgs_transfer import (
    deformation_work, baropycnal_work, filtered_transfer_fields,
    signed_rate_statistics, snapshot_sgs_transfers,
)

from .euler_flux import (
    euler_flux, restricted_favre_moments, restricted_euler_flux_correction,
    flux_correction_statistics, snapshot_restricted_euler_flux, snapshot_projected_euler_flux,
)

from .hierarchical_sgs import hierarchical_favre_moments, hierarchical_euler_flux

from .hierarchy_snapshot import snapshot_hierarchical_sgs

from .sr_consistency import conditional_sr_consistency, snapshot_sr_consistency

from .sr_projection import snapshot_sr_projection_control

__all__ = [
    "snapshot_sr_projection_control",
    "conditional_sr_consistency", "snapshot_sr_consistency",
    "snapshot_hierarchical_sgs",
    "hierarchical_favre_moments", "hierarchical_euler_flux",
    "euler_flux", "restricted_favre_moments", "restricted_euler_flux_correction",
    "flux_correction_statistics", "snapshot_restricted_euler_flux", "snapshot_projected_euler_flux",
    "deformation_work", "baropycnal_work", "filtered_transfer_fields",
    "signed_rate_statistics", "snapshot_sgs_transfers",
    "filtered_favre_moments", "snapshot_filtered_favre_moments",
    "GRADIENT_UNITS", "velocity_gradient_fields", "periodic_gradient_budget",
    "CONSTANT_VISCOSITY", "SUTHERLAND_VISCOSITY", "configure_case_transport",
    "dynamic_viscosities", "sutherland_viscosity",
    "viscous_dissipation", "viscous_dissipation_statistics", "snapshot_viscous_dissipation",
    "pressure_dilatation", "pressure_dilatation_statistics", "snapshot_pressure_dilatation",
    "resolve_spectral_binning",
    "DEFAULT_THERMODYNAMIC_PAIRS", "weighted_joint_histogram", "reference_joint_bins",
    "snapshot_joint_statistics", "population_joint_statistics", "compare_joint_statistics",
    "favre_velocity_report", "favre_energy_spectrum", "snapshot_favre_energy_spectrum",
    "EOS_MODEL", "TABULATED_EOS_MODEL", "THERMODYNAMIC_UNITS", "augment_snapshot_thermodynamics",
    "compare_native_thermodynamics", "configure_case_thermodynamics",
    "reconstruct_thermodynamics", "thermodynamic_report",
    "divcurl_statistics", "helmholtz_covariance", "helmholtz_decomposition",
    "snapshot_compressibility_statistics", "velocity_wrap_statistics",
    "compare_multiscale_statistics", "population_multiscale_statistics", "scalar_spectrum",
    "snapshot_multiscale_statistics", "velocity_energy_spectrum", "velocity_spatial_statistics",
    "conservative_report", "periodic_conservative_report", "compare_global_integrals",
    "compare_population_statistics", "compare_scalar_observations", "population_statistics",
    "snapshot_statistics", "wasserstein_1d", "weighted_covariance", "weighted_histogram",
    "weighted_moments", "weighted_quantiles",
]
