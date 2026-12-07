"""Explicit constant and Sutherland molecular transport declarations."""

from collections.abc import Mapping
from dataclasses import replace
from numbers import Real

import numpy as np

from ..contracts import Case


CONSTANT_VISCOSITY = "constant_dynamic_viscosity"
SUTHERLAND_VISCOSITY = "sutherland_dynamic_viscosity"
_CONSTANT = {"dynamic_viscosity_Pa_s", "bulk_viscosity_Pa_s"}
_SUTHERLAND = {"reference_dynamic_viscosity_Pa_s", "reference_temperature_K",
               "sutherland_temperature_K", "bulk_viscosity_Pa_s"}


def _parameter(value, name, *, positive=False):
    if (isinstance(value, (bool, np.bool_)) or not isinstance(value, Real)
            or not np.isfinite(value) or value < 0 or (positive and value == 0)):
        raise ValueError(f"{name} requires a finite {'positive' if positive else 'nonnegative'} number")
    return float(value)


def _configuration(case, configuration):
    if not isinstance(configuration, Mapping) or set(configuration) != {
        "case_id", "model", "parameters", "provenance"
    }:
        raise ValueError("explicit transport case_id, model, parameters and provenance required")
    if configuration["case_id"] != case.case_id:
        raise ValueError("transport configuration case_id does not match the physical case")
    model, p, provenance = (configuration[k] for k in ("model", "parameters", "provenance"))
    if not isinstance(provenance, str) or not provenance.strip():
        raise ValueError("explicit transport provenance required")
    if model not in (CONSTANT_VISCOSITY, SUTHERLAND_VISCOSITY):
        raise ValueError("unsupported molecular transport model")
    if not isinstance(p, Mapping) or set(p) != (_CONSTANT if model == CONSTANT_VISCOSITY else _SUTHERLAND):
        raise ValueError("explicit model parameters including bulk_viscosity_Pa_s required; unknown parameters rejected")
    positive = {"reference_dynamic_viscosity_Pa_s", "reference_temperature_K"}
    parameters = {k: _parameter(v, k, positive=k in positive) for k, v in p.items()}
    return dict(case_id=case.case_id, model=model, parameters=parameters, provenance=provenance)


def configure_case_transport(case: Case, configuration: Mapping) -> Case:
    """Attach explicit molecular transport; never infer or override a declaration."""
    config = _configuration(case, configuration)
    if "transport" in case.metadata and case.metadata["transport"] != config:
        raise ValueError("transport configuration conflicts with existing case metadata")
    return replace(case, metadata={**case.metadata, "transport": config})


def _transport(case):
    return _configuration(case, case.metadata.get("transport"))


def sutherland_viscosity(temperature, *, reference_dynamic_viscosity_Pa_s,
                         reference_temperature_K, sutherland_temperature_K):
    """Molecular dynamic viscosity in Pa*s from finite positive T in K."""
    mu0 = _parameter(reference_dynamic_viscosity_Pa_s, "reference_dynamic_viscosity_Pa_s", positive=True)
    t0 = _parameter(reference_temperature_K, "reference_temperature_K", positive=True)
    c = _parameter(sutherland_temperature_K, "sutherland_temperature_K")
    raw = np.asarray(temperature)
    if raw.dtype.kind not in "fiu":
        raise ValueError("temperature must be real numeric")
    t = np.asarray(raw, dtype=np.float64)
    if not t.size or not np.isfinite(t).all() or np.any(t <= 0):
        raise ValueError("Sutherland viscosity requires finite positive temperature")
    with np.errstate(over="ignore", invalid="ignore", divide="ignore", under="ignore"):
        # Algebraic equivalent of (T/T0)**1.5 * (T0+C)/(T+C).
        mu = mu0*np.sqrt(t/t0)*(1.+c/t0)/(1.+c/t)
    if not np.isfinite(mu).all() or np.any(mu <= 0):
        raise ValueError("nonrepresentable positive Sutherland viscosity")
    return mu


def dynamic_viscosities(case: Case, *, temperature=None):
    """Return (shear, bulk) molecular viscosities in Pa*s; bulk is explicit constant."""
    config = _transport(case)
    p = config["parameters"]
    if config["model"] == CONSTANT_VISCOSITY:
        mu = p["dynamic_viscosity_Pa_s"]
    else:
        mu = sutherland_viscosity(temperature, **{k: p[k] for k in _SUTHERLAND-{"bulk_viscosity_Pa_s"}})
    return mu, p["bulk_viscosity_Pa_s"]
