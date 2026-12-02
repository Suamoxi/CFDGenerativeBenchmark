# B2.1 — Explicit thermodynamic reconstruction

## Scope and scientific prerequisite

This milestone provides standalone constant-caloric and tabulated ideal-gas backends. The existing B1 integrated evaluation and M49 preset are unchanged. A successful B1 report does not imply a known thermodynamic EOS. B2.2 will integrate EOS-dependent diagnostics, density-weighted energy/spectra and joint statistics into the population benchmark.

The initial source audit used GraphAttention commit `3a54efb1d707e5a4b885ecc9ef325639ff12642b`: [HIT_LES_FORCED case](https://github.com/Suamoxi/GraphAttention/blob/3a54efb1d707e5a4b885ecc9ef325639ff12642b/cases/HIT_LES_FORCED.yaml), [M47 reference conditioning](https://github.com/Suamoxi/GraphAttention/blob/3a54efb1d707e5a4b885ecc9ef325639ff12642b/docs/M47_REFERENCE_PHYSICS_CONDITIONING.md), [M47 physical inputs](https://github.com/Suamoxi/GraphAttention/blob/3a54efb1d707e5a4b885ecc9ef325639ff12642b/configs/m47_physical_conditions_re54_re94_air_sutherland_300K.yaml), and [AIR mixture database](https://github.com/Suamoxi/GraphAttention/blob/3a54efb1d707e5a4b885ecc9ef325639ff12642b/data/avbp_reference/mixture_database.dat). The documented M3.3 Mach-reference sound speed is a prescribed normalization convention and not an independently verified thermodynamic sound speed. The transport mixture database alone does not supply the actual caloric model or energy datum of HIT_LES_FORCED. Do not assign gamma=1.4, R=287.05, or e0=0 solely from those reference values.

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

For the constant-caloric backend, a finite negative thermal energy, temperature or pressure is retained; invalid acoustic quantities and nonrepresentable results are NaN. A missing/mixed conservative state or missing/unsupported EOS yields an explicit error or unavailable thermodynamic report. There is no clipping, source field repair or partial-support integration. The admissibility report includes count/physical-measure fractions with explicit denominators, finite minima and derived specific heats. Negative raw e is not automatically invalid when the energy datum differs from zero. The B1 legacy conservative e>0 criterion remains unchanged; interpret it separately from datum-aware thermodynamic admissibility.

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

Provide all paths and tolerances explicitly. No generic tolerances are imposed. The mesh must be the actual native-order mesh; the caller qualifies the correspondence. Connectivity indexing can be supplied as --connectivity-indexing zero or one if auto is ambiguous. The comparison uses the full native stored support, not a reduced periodic projection. Pointwise pass means abs(reconstructed-native)<=atol+rtol*abs(native) at every point, with finite positive native and reconstructed fields. The script emits JSON with EOS/admissibility, per-field counts, maximum absolute/RMS/relative errors when defined, case and EOS-config SHA-256, native input path/size/mtime and order evidence. It exits 0 if both p/T comparisons and the thermodynamic admissibility check pass (and, for the AVBP database configuration, the composition check passes), 1 otherwise. Missing required datasets or malformed input can raise a structural error. This script does not use a model, saved generated tensor or physical volume weights. It is not the B0.5 native-to-generated-artifact alignment check.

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

The isolated 23-test constant-caloric and 18-test tabulated numerical and manufactured HDF5 checks are recorded in [traceability](TRACEABILITY.md). The user reports B1's 152 tests pass. Run the complete updated suite in the supported cluster environment; 193 tests are expected with optional dependencies. The HIT_LES_FORCED native p/T convention has a user-reported one-snapshot check near 300 K; repeat it with the committed script and on additional snapshots. No GraphAttention source, existing B1 configuration or generated fields were modified.

B2.2a now provides direct Favre TKE and kinetic-energy closure without requiring an EOS; see [Favre statistics](FAVRE_STATISTICS.md). B2.2b–d will add density-weighted spectra including all Fourier support contributions, thermodynamic joint statistics and optional integration into full benchmark runs. Other compositions, chemical reference energies, real gases and alternative caloric laws require explicit qualified models.


## 6. Tabulated ideal gas and AVBP single-species input

The generic tabulated_ideal_gas backend declares a gas_constant_J_kg_K and a table with temperature_K and specific_internal_energy_J_kg arrays. It requires a first temperature of 0 K, strictly increasing finite temperatures and energies, and positive finite interval heat capacities. The first energy is the datum e(0); specific_thermal_energy = e-e(0). For each interval,

    cv_i = (e[i+1]-e[i])/(T[i+1]-T[i])
    T = T[i] + (e-e[i])/cv_i
    cp_i = cv_i + R
    gamma_i = 1 + R/cv_i
    p = rho*R*T
    a = sqrt(gamma_i*R*T).

Select the right interval at interior knots and the left at the final knot. Return cv_eos, cp_eos and gamma_eos in addition to the common thermodynamic fields. Finite energies outside the tabulated support are retained and counted in outside_table_energy_range; no extrapolated or clipped temperature is returned. The zero-temperature table endpoint is numerical support but not an admissible physical state. Optional entropy uses the exact piecewise integral of cv(T)/T minus R*ln(rho/rho0) relative to a positive in-table reference temperature and positive reference density. This is a relative entropy of the interpolated caloric law, not AVBP entropy-table interpolation. Native sound-speed and entropy agreement have not been independently established.

For the actual HIT_LES_FORCED case use [configs/hit_les_forced_eos.json](../configs/hit_les_forced_eos.json). This JSON is resolved by configure_eos(case, configuration, base_dir=...) in cfdbenchmark.io.avbp_thermodynamics. It loads the declared database path relative to the JSON directory if not absolute, verifies its SHA-256, parses the uniquely named gaseous species and requires zero formation enthalpy. The convention for this adapter is 51 molar sensible-enthalpy entries at 0,100,...,5000 K. It converts e_i=H_s,i/W-R*T_i, with R=Ru/W, no added energy shift. An explicit universal gas constant is required; the specific constant is not taken from nondimensionalization metadata. Fortran D/d exponents are supported. Database path/hash, species, W, Ru, conversion convention and resolved SI table are included in case/report metadata. Generic explicitly supplied SI tables and the constant-caloric model are also accepted by configure_eos.

The retained case is AIR, nonreactive, real_gas=no, transport=computed, with molar mass 0.0288506688 kg/mol and Ru=8.3143 J/(mol*K). The resulting R is 288.1839605742519 J/(kg*K). The cluster species database hash is 4d41e4bad08f277276681fa73d19e7d55bf311b6e60ecd1190598e2866ac82fd, matching the recovered source template. The user reported native species-density equality and all 35937 points of solut_hit_00010510.h5 at 297.5774–301.99945 K in range. With the retained gas constant, temperature RMS/max errors were 8.82208e-6/1.52578e-5 K and pressure RMS/max errors were 0.00227050/0.00390606 Pa. These are user-run checks of the convention, not a local execution against the cluster snapshot. The database is not redistributed in this repository. Do not copy this configuration to other mixtures without qualification.

Run the standalone native verification on the cluster (from repository root, with the package installed). The suggested absolute tolerances are above the observed p/T rounding residuals, not universal solver tolerances; the relative tolerance is zero. The mesh-order assertion is caller evidence, not an automatic mesh/solution ordering proof.

~~~bash
RUN=/scratch/coop/theret/HIT_LES_FORCED/RUN
python examples/verify_thermodynamics.py \
    --case-file /scratch/coop/theret/GraphAttention/cases/HIT_LES_FORCED.yaml \
    --eos-file configs/hit_les_forced_eos.json \
    --mesh-file "$RUN/../MESH/mesh.mesh.h5" \
    --reference-file "$RUN/SOLUT/solut_hit_00010510.h5" \
    --reference-id solut_hit_00010510 \
    --mesh-order-provenance "Native HIT_LES_FORCED solution and case mesh" \
    --rtol 0 --pressure-atol-pa 0.01 --temperature-atol-k 0.00005
~~~

For the database configuration the script also reads RhoSpecies/AIR and requires exact equality with native rho on the full support, recording invalid/mismatch counts and mass-fraction error. Missing composition data fail qualification rather than imply pure species. No benchmark or generated-field evaluation is executed. Repeat the check on additional native snapshots, especially over a wider thermodynamic range, before claiming general AVBP alignment. Sound speed, entropy, precise solver version and the wider-range native convention remain open. The benchmark integration is deliberately deferred to B2.2; the existing B1 report remains unchanged.

## Integrated evaluation

The B2.2d campaign option `eos_file` is resolved through the same configure_eos adapter as the native qualification example. The report retains the actual resolved SI table, EOS parameters/provenance and hashes of the EOS JSON and any source species database. The native verification remains a separate qualification procedure: the integrated frozen generation artifact does not contain independent native pressure/temperature/composition observations. See [integrated B2](INTEGRATED_B2.md).
