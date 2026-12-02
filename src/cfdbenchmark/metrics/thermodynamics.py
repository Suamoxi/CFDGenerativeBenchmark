"""Explicit ideal-gas reconstruction and native EOS checks."""

from collections.abc import Mapping
from dataclasses import replace
from numbers import Real

import numpy as np

from ..contracts import CONSERVATIVE_UNITS, Case, Field, Snapshot
from .conservative import _fraction, _kinetic_density
from .tabulated import caloric_table, invert_caloric_energy, relative_thermal_entropy


EOS_MODEL = "calorically_perfect_gas"
TABULATED_EOS_MODEL = "tabulated_ideal_gas"
_TABLE_UNITS = {"cv_eos": "J/(kg*K)", "cp_eos": "J/(kg*K)", "gamma_eos": "1"}
_REQUIRED = {"gamma", "gas_constant_J_kg_K", "internal_energy_offset_J_kg"}
_ENTROPY = {"entropy_reference_temperature_K", "entropy_reference_density_kg_m3"}
THERMODYNAMIC_UNITS = {
    "specific_internal_energy": "J/kg",
    "specific_thermal_energy": "J/kg",
    "pressure_eos": "Pa",
    "temperature_eos": "K",
    "sound_speed_eos": "m/s",
    "mach_local_eos": "1",
    "entropy_relative_eos": "J/(kg*K)",
}


def _number(value, name):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real) or not np.isfinite(value):
        raise ValueError(f"{name} requires an explicit finite real number")
    return float(value)


def _parameters(parameters):
    if not isinstance(parameters, Mapping):
        raise ValueError("EOS parameters must be a mapping")
    keys = set(parameters)
    if not _REQUIRED <= keys or keys - _REQUIRED - _ENTROPY:
        raise ValueError("explicit gamma, gas_constant_J_kg_K and internal_energy_offset_J_kg required; unknown parameters rejected")
    if keys & _ENTROPY and not _ENTROPY <= keys:
        raise ValueError("entropy requires both reference temperature and reference density")
    p = {name: _number(value, name) for name, value in parameters.items()}
    gamma, gas_constant = p["gamma"], p["gas_constant_J_kg_K"]
    if gamma <= 1 or gas_constant <= 0 or any(p[name] <= 0 for name in keys & _ENTROPY):
        raise ValueError("gamma must exceed 1; gas constant and entropy reference values must be positive")
    with np.errstate(over="ignore", invalid="ignore", divide="ignore", under="ignore"):
        cv = float(np.divide(gas_constant, gamma - 1))
        cp = cv + gas_constant
    if not np.isfinite([cv, cp]).all() or cv <= 0:
        raise ValueError("specific heats must be finite and positive")
    return p, cv, cp


def _tabulated_parameters(parameters, table):
    if not isinstance(parameters, Mapping) or set(parameters) not in (
        {"gas_constant_J_kg_K"}, {"gas_constant_J_kg_K"} | _ENTROPY
    ):
        raise ValueError("tabulated EOS requires gas_constant_J_kg_K and optional entropy reference pair")
    p = {name: _number(value, name) for name, value in parameters.items()}
    if any(value <= 0 for value in p.values()):
        raise ValueError("gas constant and entropy reference values must be positive")
    arrays = caloric_table(table, p["gas_constant_J_kg_K"])
    if _ENTROPY <= p.keys() and p["entropy_reference_temperature_K"] > arrays[0][-1]:
        raise ValueError("entropy reference temperature outside caloric table")
    return p, arrays


def _table_record(arrays):
    return dict(temperature_K=arrays[0].tolist(), specific_internal_energy_J_kg=arrays[1].tolist())


def _eos_metadata(case):
    return {key: case.metadata[key] for key in ("eos_table", "eos_source") if key in case.metadata}


def configure_case_thermodynamics(case: Case, configuration: Mapping) -> Case:
    """Attach an explicit, case-specific EOS declaration; never infer or override it."""
    if not isinstance(configuration, Mapping):
        raise ValueError("EOS configuration must be a mapping")
    model = configuration.get("model")
    required = {"case_id", "model", "parameters", "provenance"}
    if model == TABULATED_EOS_MODEL:
        required.add("table")
    if set(configuration) != required:
        raise ValueError("EOS configuration requires case_id, model, parameters, provenance and table for tabulated EOS")
    if configuration["case_id"] != case.case_id:
        raise ValueError("EOS configuration case_id does not match the physical case")
    provenance = configuration["provenance"]
    if not isinstance(provenance, str) or not provenance.strip():
        raise ValueError("explicit EOS provenance required")
    metadata = {**case.metadata, "eos_provenance": provenance}
    if model == EOS_MODEL:
        p, _, _ = _parameters(configuration["parameters"])
    elif model == TABULATED_EOS_MODEL:
        p, arrays = _tabulated_parameters(configuration["parameters"], configuration["table"])
        metadata["eos_table"] = _table_record(arrays)
    else:
        raise ValueError(f"unsupported EOS model: {model}")
    if case.eos is not None and (case.eos != model or dict(case.eos_parameters) != p
            or (model == TABULATED_EOS_MODEL and case.metadata.get("eos_table") != metadata["eos_table"])):
        raise ValueError("EOS configuration conflicts with existing case thermodynamics")
    return replace(case, eos=model, eos_parameters=p, metadata=metadata)


def _gas(case):
    if case.eos != EOS_MODEL:
        raise ValueError(f"explicit {EOS_MODEL} EOS required; got {case.eos!r}")
    return _parameters(case.eos_parameters)


def _state(snapshot):
    missing = [name for name in CONSERVATIVE_UNITS if name not in snapshot.fields]
    if missing:
        raise ValueError(f"missing conservative fields: {missing}")
    fields = [snapshot.fields[name] for name in CONSERVATIVE_UNITS]
    support = fields[0].support
    if any(field.support != support for field in fields):
        raise ValueError("mixed conservative field support")
    return [np.asarray(field.values, dtype=np.float64) for field in fields], support


def reconstruct_thermodynamics(snapshot: Snapshot) -> dict[str, Field]:
    """Reconstruct SI scalar fields with an explicit ideal-gas caloric law.

    The internal energy datum is e=e_offset+cv*T. Retain finite negative thermal
    energy, temperature and pressure; undefined/nonrepresentable quantities are
    NaN. Source fields are never changed. No spatial quadrature is required.
    """
    table = None
    if snapshot.case.eos == TABULATED_EOS_MODEL:
        parameters, table = _tabulated_parameters(snapshot.case.eos_parameters,
                                                  snapshot.case.metadata.get("eos_table"))
        offset = table[1][0]
    else:
        parameters, cv, _ = _gas(snapshot.case)
        offset = parameters["internal_energy_offset_J_kg"]
    (rho, mx, my, mz, total), support = _state(snapshot)
    gas_constant = parameters["gas_constant_J_kg_K"]
    density_ok = np.isfinite(rho) & (rho > 0)
    momentum_ok = np.isfinite(mx) & np.isfinite(my) & np.isfinite(mz)
    eligible = density_ok & momentum_ok & np.isfinite(total)
    kinetic = _kinetic_density(rho, (mx, my, mz), eligible)
    units = {**THERMODYNAMIC_UNITS, **_TABLE_UNITS} if table is not None else THERMODYNAMIC_UNITS
    values = {name: np.full(rho.shape, np.nan, dtype=np.float64)
              for name in units if name != "entropy_relative_eos" or _ENTROPY <= parameters.keys()}
    with np.errstate(over="ignore", invalid="ignore", divide="ignore", under="ignore"):
        e = (total[eligible] - kinetic[eligible]) / rho[eligible]
        thermal = e - offset
        if table is None:
            temperature = thermal / cv
        else:
            temperature, local_cv = invert_caloric_energy(e, table)
            values["cv_eos"][eligible] = local_cv
            values["cp_eos"][eligible] = local_cv + gas_constant
            values["gamma_eos"][eligible] = 1 + gas_constant / local_cv
        pressure = rho[eligible] * (gas_constant * temperature)
        for name, array in (("specific_internal_energy", e), ("specific_thermal_energy", thermal),
                            ("temperature_eos", temperature), ("pressure_eos", pressure)):
            values[name][eligible] = array
        # All acoustic quantities require a representable positive thermal state.
        t, p = values["temperature_eos"], values["pressure_eos"]
        acoustic = eligible & np.isfinite(t) & (t > 0) & np.isfinite(p) & (p > 0)
        a = values["sound_speed_eos"]
        gamma = parameters["gamma"] if table is None else values["gamma_eos"][acoustic]
        a[acoustic] = np.sqrt(gamma) * np.sqrt(gas_constant * t[acoustic])
        acoustic &= np.isfinite(a) & (a > 0)
        speed = np.hypot(np.hypot(mx[acoustic] / rho[acoustic], my[acoustic] / rho[acoustic]),
                         mz[acoustic] / rho[acoustic])
        values["mach_local_eos"][acoustic] = speed / a[acoustic]
        if "entropy_relative_eos" in values:
            t0 = parameters["entropy_reference_temperature_K"]
            rho0 = parameters["entropy_reference_density_kg_m3"]
            thermal_entropy = (cv * (np.log(t[acoustic]) - np.log(t0)) if table is None
                               else relative_thermal_entropy(t[acoustic], t0, table))
            values["entropy_relative_eos"][acoustic] = (
                thermal_entropy - gas_constant * (np.log(rho[acoustic]) - np.log(rho0)))
    for value in values.values():
        value[~np.isfinite(value)] = np.nan
    return {name: Field(value, units[name], support) for name, value in values.items()}


def augment_snapshot_thermodynamics(snapshot: Snapshot) -> Snapshot:
    """Add EOS-derived fields for the existing statistics/spectra APIs, without overwriting native fields."""
    fields = reconstruct_thermodynamics(snapshot)
    overlap = set(fields) & set(snapshot.fields)
    if overlap:
        raise ValueError(f"EOS-derived field names already exist: {sorted(overlap)}")
    return replace(snapshot, fields={**snapshot.fields, **fields}, provenance={
        **snapshot.provenance, "thermodynamic_reconstruction": {
            "model": snapshot.case.eos, "parameters": dict(snapshot.case.eos_parameters),
            "eos_provenance": snapshot.case.metadata.get("eos_provenance"),
            **_eos_metadata(snapshot.case),
        },
    })


def thermodynamic_report(snapshot: Snapshot) -> dict:
    """Admissibility counts on the supplied support; missing EOS stays unavailable."""
    return _thermodynamic_report(snapshot)


def _thermodynamic_report(snapshot: Snapshot, *, fields=None) -> dict:
    """Reuse fields reconstructed from this exact snapshot by the internal caller."""
    tabulated = snapshot.case.eos == TABULATED_EOS_MODEL
    report = dict(protocol="tabulated_ideal_gas_si_v1" if tabulated else "calorically_perfect_gas_si_v1",
                  sample_id=snapshot.sample_id,
                  case_id=snapshot.case.case_id, mesh_id=snapshot.mesh.mesh_id,
                  eos=snapshot.case.eos, eos_parameters=dict(snapshot.case.eos_parameters),
                  eos_provenance=snapshot.case.metadata.get("eos_provenance"), **_eos_metadata(snapshot.case))
    try:
        if fields is None:
            fields = reconstruct_thermodynamics(snapshot)
        if tabulated:
            _, table = _tabulated_parameters(snapshot.case.eos_parameters, snapshot.case.metadata.get("eos_table"))
            cv = cp = None
        else:
            _, cv, cp = _gas(snapshot.case)
    except ValueError as exc:
        return dict(report, status="unavailable", reason=str(exc))
    support = snapshot.fields["rho"].support
    weights = snapshot.mesh.node_weights if support == "node" else snapshot.mesh.cell_weights
    rho = np.asarray(snapshot.fields["rho"].values, dtype=np.float64)
    masks = {"density_invalid": ~np.isfinite(rho) | (rho <= 0)}
    for name in ("specific_thermal_energy", "pressure_eos", "temperature_eos", "sound_speed_eos"):
        x = fields[name].values
        masks[f"{name}_invalid"] = ~np.isfinite(x) | (x <= 0)
    masks["mach_local_eos_unavailable"] = ~np.isfinite(fields["mach_local_eos"].values)
    if tabulated:
        energy = fields["specific_internal_energy"].values
        masks["outside_table_energy_range"] = np.isfinite(energy) & ((energy < table[1][0]) | (energy > table[1][-1]))
    masks["thermodynamic_state_invalid"] = np.logical_or.reduce(list(masks.values()))
    if "entropy_relative_eos" in fields:
        masks["entropy_relative_eos_unavailable"] = ~np.isfinite(fields["entropy_relative_eos"].values)
    minima = {}
    for name, field in fields.items():
        defined = field.values[np.isfinite(field.values)]
        minima[name] = dict(unit=field.unit, value=float(defined.min()) if defined.size else None,
                            finite_count=int(defined.size))
    return dict(report, status="ok", support=support, stored_count=len(rho),
                measure_unit="m^3" if snapshot.mesh.coordinates.shape[1] == 3 else "m^2",
                cv_J_kg_K=cv, cp_J_kg_K=cp,
                thermodynamic_admissible=not bool(masks["thermodynamic_state_invalid"].any()),
                fractions={name: _fraction(mask, weights) for name, mask in masks.items()},
                finite_minima=minima,
                entropy_status=("piecewise_cv_integral_relative_reference" if tabulated else "defined_relative_reference")
                               if "entropy_relative_eos" in fields else "reference_state_not_supplied")


def compare_native_thermodynamics(snapshot: Snapshot, *, rtol: float,
                                  pressure_atol_pa: float, temperature_atol_K: float) -> dict:
    """Pointwise comparison to independently supplied native pressure and temperature.

    No invalid nodes are dropped. The caller declares tolerances in advance.
    This checks the specified EOS on this snapshot, not all solver configurations.
    """
    tolerances = {name: _number(value, name) for name, value in (
        ("rtol", rtol), ("pressure_atol_pa", pressure_atol_pa), ("temperature_atol_K", temperature_atol_K))}
    if min(tolerances.values()) < 0:
        raise ValueError("alignment tolerances must be nonnegative")
    fields = reconstruct_thermodynamics(snapshot)
    report = dict(protocol="native_thermodynamic_alignment_si_v1", sample_id=snapshot.sample_id,
                  case_id=snapshot.case.case_id, eos=snapshot.case.eos,
                  eos_parameters=dict(snapshot.case.eos_parameters),
                  eos_provenance=snapshot.case.metadata.get("eos_provenance"),
                  tolerances=tolerances, fields={}, **_eos_metadata(snapshot.case))
    for native_name, atol in (("pressure", tolerances["pressure_atol_pa"]),
                              ("temperature", tolerances["temperature_atol_K"])):
        reconstructed = fields[f"{native_name}_eos"]
        native = snapshot.fields.get(native_name)
        entry = dict(unit=reconstructed.unit, absolute_tolerance=atol,
                     relative_tolerance=tolerances["rtol"], pass_=False)
        if native is None or native.unit != reconstructed.unit or native.support != reconstructed.support or native.values.shape != reconstructed.values.shape:
            entry.update(status="unavailable", reason="missing or incompatible independent native field")
        else:
            x, y = np.asarray(native.values, dtype=np.float64), reconstructed.values
            valid = np.isfinite(x) & (x > 0) & np.isfinite(y) & (y > 0)
            entry.update(total_count=len(x), valid_count=int(valid.sum()), invalid_count=int((~valid).sum()))
            if not valid.all():
                entry.update(status="unavailable", reason="native or reconstructed field is invalid on full support")
            else:
                with np.errstate(over="ignore", invalid="ignore", divide="ignore", under="ignore"):
                    error = np.abs(y-x)
                    relative = error/x
                    bound = atol+tolerances["rtol"]*np.abs(x)
                    maximum = float(error.max())
                    rms = maximum*float(np.sqrt(np.mean((error/maximum)**2))) if maximum else 0.
                if not np.isfinite(error).all() or not np.isfinite(relative).all() or not np.isfinite(bound).all() or not np.isfinite(rms):
                    entry.update(status="unavailable", reason="nonrepresentable alignment error or tolerance")
                else:
                    failures = int(np.count_nonzero(error > bound))
                    entry.update(status="ok", pass_=failures == 0, mismatch_count=failures,
                                 max_abs_error=maximum, rms_abs_error=rms, max_relative_error=float(relative.max()))
        entry["pass"] = entry.pop("pass_")
        report["fields"][native_name] = entry
    report["pass"] = all(entry["pass"] for entry in report["fields"].values())
    return report
