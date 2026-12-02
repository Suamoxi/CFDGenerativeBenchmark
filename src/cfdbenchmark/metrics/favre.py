"""B2.2a: domain Favre velocity moments and direct kinetic-energy closure."""

import numpy as np

from ..contracts import Snapshot
from .statistics import _field, _finite, weighted_covariance, weighted_moments


_VELOCITY = ("u", "v", "w")


def _velocity_sample(snapshot):
    """Co-located conservative velocity and positive volume/area and mass measures."""
    density = snapshot.fields.get("rho")
    if density is None:
        raise ValueError("Favre statistics require density")
    rho = np.asarray(density.values, dtype=np.float64)
    if not np.isfinite(rho).all() or np.any(rho <= 0):
        raise ValueError("Favre statistics require finite positive density everywhere")
    weights = snapshot.mesh.weights(density.support)
    velocity = np.column_stack([_field(snapshot, name).values for name in _VELOCITY])
    _finite(velocity)
    with np.errstate(over="ignore", invalid="ignore", under="ignore", divide="ignore"):
        mass = weights * rho
        total_mass = mass.sum()
        if (not np.isfinite(mass).all() or np.any(mass <= 0)
                or not np.isfinite(total_mass) or total_mass <= 0):
            raise ValueError("positive finite mass measure required at every point")
        if np.any(mass/total_mass <= 0) or np.any(weights/weights.sum() <= 0):
            raise ValueError("nonrepresentable normalized spatial or mass measure")
    return density.support, rho, weights, velocity, mass


def _velocity_moments(velocity, weights):
    result = weighted_covariance(velocity, weights)
    covariance = np.asarray(result["covariance"])
    tke = float(_finite(np.sum(.5*np.diag(covariance))))
    return dict(result, tke_m2_s2=tke,
                component_moments={name: weighted_moments(velocity[:, i], weights)
                                   for i, name in enumerate(_VELOCITY)})


def favre_velocity_report(snapshot: Snapshot) -> dict:
    """Full-support volume and mass weighted velocity statistics, in SI.

    This is domain averaging, not a local Favre filter. The energy channel and
    EOS are not prerequisites. Missing or invalid input yields unavailable;
    neither density nor fluctuation energy is clipped.
    """
    report = dict(protocol="favre_velocity_si_v1", sample_id=snapshot.sample_id,
                  case_id=snapshot.case.case_id, mesh_id=snapshot.mesh.mesh_id,
                  velocity_components=list(_VELOCITY), velocity_unit="m/s",
                  covariance_unit="m^2/s^2")
    try:
        support, rho, weights, velocity, mass = _velocity_sample(snapshot)
        measure = float(weights.sum())
        mass_measure = float(mass.sum())
        with np.errstate(over="ignore", invalid="ignore", divide="ignore", under="ignore"):
            mean_density = float(_finite(mass_measure/measure))
            if mean_density <= 0:
                raise ValueError("nonrepresentable positive mean density")
            reynolds = _velocity_moments(velocity, weights)
            favre = _velocity_moments(velocity, mass)
            mean = np.asarray(favre["mean"])
            fluctuation = velocity - mean
            fraction = mass/mass_measure
            # Direct central second moment, not total energy minus bulk energy.
            kf = favre["tke_m2_s2"]
            bulk = float(_finite(np.sum((mean/np.sqrt(2.))**2)))
            total = float(_finite(np.sum((velocity*np.sqrt(fraction[:, None]/2.))**2)))
            closure = float(_finite((total-bulk)-kf))
            specific = dict(total=total, bulk=bulk, fluctuation=kf, closure_error=closure)
            density_energy = {key: float(_finite(mean_density*value)) for key,value in specific.items()}
            dimension = snapshot.mesh.coordinates.shape[1]
            integrated = ({key: float(_finite(mass_measure*value)) for key,value in specific.items()}
                          if dimension == 3 else None)
            fluctuation_mean = _finite(fraction @ fluctuation)
            # <rho (u - <u>)>, evaluated directly rather than by subtraction of means.
            mass_flux = _finite(mean_density*(fraction @ (velocity-np.asarray(reynolds["mean"]))))
            relative_closure = float(_finite(closure/total)) if total > 0 else None
    except ValueError as exc:
        return dict(report, status="unavailable", reason=str(exc))
    return dict(report, status="ok", support=support, stored_count=len(rho),
                measure_unit="m^3" if dimension == 3 else "m^2", physical_measure=measure,
                mass_measure=mass_measure, mass_measure_unit="kg" if dimension == 3 else "kg/m",
                mean_density_kg_m3=mean_density, reynolds=reynolds, favre=favre,
                mass_weighted_fluctuation_mean_m_per_s=fluctuation_mean.tolist(),
                turbulent_mass_flux_kg_m2_s=mass_flux.tolist(),
                kinetic_energy=dict(specific_m2_s2=specific, mean_density_J_m3=density_energy,
                                    integrated_J=integrated, relative_closure_error=relative_closure))
