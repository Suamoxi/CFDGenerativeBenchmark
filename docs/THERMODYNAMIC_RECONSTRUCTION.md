# B2.1 — Explicit thermodynamic reconstruction

## Scope and scientific prerequisite

This milestone provides a standalone constant-caloric ideal-gas backend. The existing B1 integrated evaluation and M49 preset are unchanged. A successful B1 report does not imply a known thermodynamic EOS. B2.2 will integrate EOS-dependent diagnostics, density-weighted energy/spectra and joint statistics into the population benchmark.

The source audit used GraphAttention commit `3a54efb1d707e5a4b885ecc9ef325639ff12642b`: [HIT_LES_FORCED case](https://github.com/Suamoxi/GraphAttention/blob/3a54efb1d707e5a4b885ecc9ef325639ff12642b/cases/HIT_LES_FORCED.yaml), [M47 reference conditioning](https://github.com/Suamoxi/GraphAttention/blob/3a54efb1d707e5a4b885ecc9ef325639ff12642b/docs/M47_REFERENCE_PHYSICS_CONDITIONING.md), [M47 physical inputs](https://github.com/Suamoxi/GraphAttention/blob/3a54efb1d707e5a4b885ecc9ef325639ff12642b/configs/m47_physical_conditions_re54_re94_air_sutherland_300K.yaml), and [AIR mixture database](https://github.com/Suamoxi/GraphAttention/blob/3a54efb1d707e5a4b885ecc9ef325639ff12642b/data/avbp_reference/mixture_database.dat). The documented M3.3 Mach-reference sound speed is a prescribed normalization convention and not an independently verified thermodynamic sound speed. The transport mixture database does not supply the actual caloric model or energy datum of HIT_LES_FORCED. Do not assign gamma=1.4, R=287.05, or e0=0 solely from those reference values.

Before assigning the backend to a real case, inspect the frozen solver run parameters, active mixture/species thermodynamic data, caloric law, definition of stored total energy and energy reference convention. If the solver uses temperature-dependent heat capacities, different composition, a nonideal EOS, or another energy convention, do not force the constant-caloric backend. Obtain the actual model and extend the implementation accordingly. Independent native p/T comparison is a qualification gate, not a mechanism to fit undocumented coefficients.

## 1. Mathematical convention and fields

For a fixed-composition calorically perfect gas require gamma>1, R>0 and a finite signed internal-energy datum e0 in J/kg. Then cv=R/(gamma-1), cp=cv+R, e=e0+cv*T. With conservative SI state (rho, m_x, m_y, m_z, rhoE),

    e = (rhoE - |m|^2/(2*rho))/rho
    e_thermal = e - e0
    T = e_thermal/cv
    p = rho*R*T
    a = sqrt(gamma*R*T)
    Ma_local = |m/rho|/a

The implementation reuses the existing scaled B1.2 kinetic-density calculation. It preserves pointwise SI node or cell support; no quadrature is needed for the pointwise reconstruction.

| Derived name | Unit |
| --- | --- |
| specific_internal_energy | J/kg |
| specific_thermal_energy | J/kg |
| pressure_eos | Pa |
| temperature_eos | K |
| sound_speed_eos | m/s |
| mach_local_eos | 1 |
| entropy_relative_eos | J/(kg*K), optional |

The local Mach number includes the mean/bulk velocity; it is not the prescribed one-component RMS Mach number or a turbulence Mach definition. Pressure and temperature are Galilean invariant for consistent conservative states, whereas this local Mach number is frame dependent.

If both positive reference values T0 and rho0 are provided, compute entropy relative to that state,

    s-s0 = cv*(ln(T)-ln(T0)) - R*(ln(rho)-ln(rho0)).

No absolute entropy is inferred. Without both reference values, the entropy field is not produced. Do not confuse these entropy reference values with the internal-energy datum or with nondimensionalization reference scales.

A finite negative thermal energy, temperature or pressure is retained; invalid acoustic quantities and nonrepresentable results are NaN. A missing/mixed conservative state or missing/unsupported EOS yields an explicit error or unavailable thermodynamic report. There is no clipping, source field repair or partial-support integration. The admissibility report includes count/physical-measure fractions with explicit denominators, finite minima and derived specific heats. Negative raw e is not automatically invalid when the energy datum differs from zero. The B1 legacy conservative e>0 criterion remains unchanged; interpret it separately from datum-aware thermodynamic admissibility.

## 2. Explicit declaration

Use a separate JSON document tied to the physical case. The following is a schema template, deliberately not a valid qualified EOS; replace null values with actual solver-derived values and provide evidence.

~~~json
{
  "case_id": "HIT_LES_FORCED",
  "model": "calorically_perfect_gas",
  "parameters": {
    "gamma": null,
    "gas_constant_J_kg_K": null,
    "internal_energy_offset_J_kg": null
  },
  "provenance": "REPLACE with actual solver input files, energy definition and caloric-law evidence"
}
~~~

Optional entropy parameters must be supplied together: entropy_reference_temperature_K and entropy_reference_density_kg_m3. The parameter names encode SI units. The API rejects missing mandatory parameters, unrecognized parameters/models, nonfinite values, nonpositive gas constants, gamma<=1, contradictory case IDs and attempts to replace a different existing EOS declaration. Provenance is a caller declaration, not independently established by parsing the JSON.

## 3. Native qualification

Use several original native reference snapshots from the same frozen case, with independently saved native pressure and temperature. The existing AVBP adapter reads Additionals/pressure and Additionals/temperature; if the solver output does not contain these fields, obtain them from the solver before using this check.

~~~bash
python examples/verify_thermodynamics.py \
    --case-file "$CASE_FILE" \
    --eos-file "$EOS_FILE" \
    --mesh-file "$MESH_FILE" \
    --reference-file "$REFERENCE_FILE" \
    --reference-id "$REFERENCE_ID" \
    --mesh-order-provenance "$ORDER_EVIDENCE" \
    --rtol "$RTOL" \
    --pressure-atol-pa "$PRESSURE_ATOL_PA" \
    --temperature-atol-k "$TEMPERATURE_ATOL_K"
~~~

Provide all paths and tolerances explicitly. No generic tolerances are imposed. The mesh must be the actual native-order mesh; the caller qualifies the correspondence. Connectivity indexing can be supplied as --connectivity-indexing zero or one if auto is ambiguous. The comparison uses the full native stored support, not a reduced periodic projection. Pointwise pass means abs(reconstructed-native)<=atol+rtol*abs(native) at every point, with finite positive native and reconstructed fields. The script emits JSON with EOS/admissibility, per-field counts, maximum absolute/RMS/relative errors when defined, case and EOS-config SHA-256, native input path/size/mtime and order evidence. It exits 0 if both p/T comparisons and the thermodynamic admissibility check pass, 1 otherwise. Missing required datasets or malformed input can raise a structural error. This script does not use a model, saved generated tensor or physical volume weights. It is not the B0.5 native-to-generated-artifact alignment check.

Agreement on several independent snapshots over the relevant thermodynamic range and consistent source metadata are needed before adopting the EOS for the case. The manufactured script test verifies success and failure, not AVBP EOS qualification.

## 4. Python API

~~~python
import json
from pathlib import Path
from dataclasses import replace
from cfdbenchmark.metrics import (
    configure_case_thermodynamics,
    reconstruct_thermodynamics,
    augment_snapshot_thermodynamics,
    thermodynamic_report,
    snapshot_statistics,
)

configuration = json.loads(Path("qualified_case_eos.json").read_text())
case = configure_case_thermodynamics(snapshot.case, configuration)
snapshot = replace(snapshot, case=case)
fields = reconstruct_thermodynamics(snapshot)
audit = thermodynamic_report(snapshot)
augmented = augment_snapshot_thermodynamics(snapshot)
stats = snapshot_statistics(
    augmented, ("pressure_eos", "temperature_eos", "mach_local_eos")
)
~~~

The augmentation function adds derived fields without changing native pressure/temperature or conservative data. Name collisions are rejected. The augmented snapshot can be passed explicitly to existing B1 scalar statistic and spectrum APIs, with their original qualified physical support and quadrature requirements. This is not yet automatic in the integrated command-line runner.

## 5. Verification and remaining development

The isolated 23-test numerical and manufactured HDF5 checks are recorded in [traceability](TRACEABILITY.md). The user reports B1's 152 tests pass. Run the complete updated suite in the supported cluster environment; 175 tests are expected with optional dependencies. Actual HIT thermodynamic inputs and native alignment are still required. No GraphAttention source, existing B1 configuration or generated fields were modified.

B2.2 will add Favre TKE, density-weighted spectra including all Fourier support contributions, thermodynamic joint statistics and optional integration into full benchmark runs. If actual solver metadata invalidates the first EOS assumption, add the correct caloric/EOS model before qualifying that campaign.
