"""Read the qualified AVBP single-species sensible-enthalpy database convention."""

import hashlib
import re
from collections.abc import Mapping
from dataclasses import replace
from pathlib import Path

import numpy as np

from ..metrics.thermodynamics import TABULATED_EOS_MODEL, _number, configure_case_thermodynamics


def _species_record(text, name):
    records = []
    current = None
    for line in text.splitlines():
        line = line.split("!", 1)[0].strip()
        match = re.fullmatch(r"(\w+)\s*=\s*(.*?)", line)
        if match is None:
            continue
        key, value = match.groups()
        if key == "species_name":
            if current is not None:
                records.append(current)
            current = {} if value == name else None
        if current is not None:
            if key in current:
                raise ValueError(f"duplicate {key} in AVBP species {name}")
            current[key] = value
    if current is not None:
        records.append(current)
    if len(records) != 1:
        raise ValueError(f"expected exactly one AVBP species named {name}")
    return records[0]


def _values(record, key, count):
    try:
        values = np.asarray([float(x.replace("D", "E").replace("d", "e"))
                             for x in record[key].split()], dtype=np.float64)
    except (KeyError, ValueError) as exc:
        raise ValueError(f"invalid or missing AVBP species {key}") from exc
    if values.shape != (count,) or not np.isfinite(values).all():
        raise ValueError(f"AVBP species {key} requires {count} finite values")
    return values


def configure_eos(case, configuration, *, base_dir):
    """Resolve an explicit generic EOS or a hash-pinned AVBP species declaration.

    AVBP path supports a single gaseous species with zero formation enthalpy,
    51 molar sensible-enthalpy entries at 0,100,...,5000 K, and no energy shift.
    The caller qualifies fixed composition, the energy definition and EOS choice.
    """
    if not isinstance(configuration, Mapping) or "avbp_species_database" not in configuration:
        return configure_case_thermodynamics(case, configuration)
    if set(configuration) != {"case_id", "model", "parameters", "provenance", "avbp_species_database"}:
        raise ValueError("unexpected AVBP EOS configuration keys")
    source = configuration["avbp_species_database"]
    if configuration["model"] != TABULATED_EOS_MODEL or not isinstance(source, Mapping) or set(source) != {
        "path", "sha256", "species", "universal_gas_constant_J_mol_K"
    }:
        raise ValueError("explicit tabulated EOS database path, SHA256, species and universal gas constant required")
    name = source["species"]
    if not isinstance(name, str) or not re.fullmatch(r"[A-Za-z0-9_+-]+", name):
        raise ValueError("explicit single species name required")
    ru = _number(source["universal_gas_constant_J_mol_K"], "universal gas constant")
    if ru <= 0:
        raise ValueError("universal gas constant must be positive")
    path = (Path(base_dir)/Path(source["path"]).expanduser()).resolve()
    raw = path.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    if digest != source["sha256"]:
        raise ValueError("AVBP species database SHA256 mismatch")
    record = _species_record(raw.decode("utf-8"), name)
    if record.get("species_type") != "gaseous" or _values(record, "species_formation_enthalpy", 1)[0] != 0:
        raise ValueError("only a gaseous single species with zero formation enthalpy is supported")
    molar_mass = float(_values(record, "species_molecular_weight", 1)[0])
    if molar_mass <= 0:
        raise ValueError("species molar mass must be positive")
    h = _values(record, "species_enthalpy_table", 51)
    if h[0] != 0:
        raise ValueError("AVBP sensible enthalpy must vanish at the first table entry")
    gas_constant = ru/molar_mass
    t = np.arange(51, dtype=float)*100.
    e = h/molar_mass-gas_constant*t
    p = configuration["parameters"]
    if not isinstance(p, Mapping) or "gas_constant_J_kg_K" in p:
        raise ValueError("AVBP specific gas constant is derived from the declared molar mass and Ru")
    generic = {k:v for k,v in configuration.items() if k != "avbp_species_database"}
    generic.update(parameters={**p, "gas_constant_J_kg_K": gas_constant},
                   table=dict(temperature_K=t.tolist(), specific_internal_energy_J_kg=e.tolist()))
    configured = configure_case_thermodynamics(case, generic)
    provenance = dict(format="avbp_single_species_molar_sensible_enthalpy_v1", path=str(path), sha256=digest,
                      species=name, universal_gas_constant_J_mol_K=ru, molar_mass_kg_mol=molar_mass,
                      formation_enthalpy_J_mol=0., temperature_step_K=100., temperature_count=51,
                      interpolation="piecewise_linear", additional_energy_offset_J_kg=0.)
    if case.metadata.get("eos_source", provenance) != provenance:
        raise ValueError("AVBP EOS source conflicts with existing case thermodynamics")
    return replace(configured, metadata={**configured.metadata, "eos_source": provenance})
