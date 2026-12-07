# B2.2d — Integrated thermodynamic, Favre and joint-statistics evaluation

## Scope and configuration

B2 extends the independent-population, qualified periodic Cartesian HIT benchmark. It consumes the same canonical SI conservative fields and existing saved reference/generated samples as B1. It does not regenerate samples or train networks.

The extension is opt-in. The existing B1-only preset and its physical definitions, descriptor groups, report protocol and replay behavior remain supported. The B2 preset is configs/m49_periodic_e1000_b2.json. It copies the M49 epoch-1000 Heun-50 validation artifact, manifest, case and mesh configuration and uses the separately qualified configs/hit_les_forced_eos.json. The latter pins the actual AIR species database hash and the retained AVBP Ru=8.3143 convention. The preset requests the same automatic spectral layout as the B1 preset.

Additional campaign options:

| Setting | Default | Meaning |
| --- | --- | --- |
| options.enable_b2 | false | Enable the additive B2 population extension |
| eos_file | absent | Path to explicit EOS JSON, relative to campaign JSON or absolute; requires enable_b2 |
| options.joint_histogram_bins | 64 | Finite bins per joint axis; zero disables joint histogram calibration |
| options.histogram_bins | 200 | Existing B1 marginal bin count, also used for B2 thermodynamic marginals; zero disables marginal calibration |
| options.histogram_sigma | 10 | Reference pooled-standard-deviation multiplier for both marginal and joint bin calibration |
| options.num_k_bins | auto | Common spectral layout for all B1/B2 spectra |
| options.spatial_w1_points | 2048 | Existing per-realization midpoint quantile representatives, also used for thermodynamic marginals |

An explicitly supplied EOS JSON is configured with the existing configure_eos function. It must match the case ID and declared model, and a database-backed EOS requires the expected source hash. The EOS file and database path, size, mtime and SHA-256 are recorded with the other input provenance. Their content hashes are checked against the loaded EOS declaration at completion. Case EOS parameters, SI table, source convention and provenance are included in the report. An EOS is not inferred from the nondimensionalization. If no EOS is declared, B2 still evaluates the velocity-based diagnostics, while EOS fields and thermodynamic admissibility are explicitly unavailable. Programmatic callers may supply a configured Case. Existing reserved EOS-derived field names are rejected rather than substituted for reconstructed values. Conflicting case physical metadata, including a different tabulated caloric law, is rejected across calibration and both populations.

## Execution

Use the full supported-environment test suite first, and run the standalone native thermodynamic qualification described in THERMODYNAMIC_RECONSTRUCTION.md. The integrated run is not an independent native p/T/composition comparison.

~~~bash
cd /scratch/coop/theret/CFDGenerativeBenchmark
git pull --ff-only
python -m pytest -q

python -m cfdbenchmark \
    --config configs/m49_periodic_e1000_b2.json \
    --output results/m49_periodic_e1000_b2 \
    --plots \
    --hash-artifact
~~~

Use a new output directory. Set num_k_bins to a positive integer in a copied configuration if a fixed resolution is required. The M49 unique 32^3 grid resolves to 16 bins in automatic mode, preserving the existing spherical nonzero Fourier support and full energy accounting.

One shared reference-only pass calibrates all requested marginal and joint edges. The joint edges use the reference volume-mixture statistics and are common to both spatial and mass measures; the marginal and joint bin counts can differ. The pass is skipped when both histogram bin counts are zero (for B1 only, the original marginal setting controls the pass). The main evaluation reads each reference and generated realization once. The B2 extension reconstructs the EOS fields once on the qualified unique view during that pass and reuses them for the thermodynamic report, marginal statistics, scalar spectra and joint statistics. For native endpoint-inclusive input it additionally evaluates the stored thermodynamic admissibility. It retains only scalar/curve descriptors, optional marginal quantile representatives, and aggregated joint histogram matrices. Temporary EOS field arrays and joint histogram reports are not retained for all realizations. This is lazy field loading, not a guarantee of bounded memory independent of realization count: saved descriptors and the existing B1 summaries grow with the number of realizations. Measure memory/runtime on production meshes before claiming scalability.

## Observables and availability

The top-level B1 report remains integrated_periodic_hit_si_v2. When enabled, the additive b2 section has protocol integrated_b2_si_v1, resolved case metadata, calibration settings, reference/generated population summaries and comparisons.

- Thermodynamic admissibility is reported on the stored and qualified unique support, with separate invalid point/measure fractions, finite minima and availability counts. Only matching endpoint policies permit stored-to-stored comparisons. Unique-view comparisons always use the common physical grid. Native duplicate defects remain in the B1 conservative audit and stored thermodynamic report.
- Thermodynamic marginal statistics evaluate all B2.1 field names (specific internal and thermal energy, pressure, temperature, sound speed, local Mach, optional relative entropy and table-specific cv/cp/gamma). The marginals use volume weights, common reference-defined SI bins, unpaired scalar statistics and approximate spatial Wasserstein-1. Fields not supplied by the declared EOS, including entropy without its reference state and interval heat-capacity fields for the constant-caloric backend, remain explicitly unavailable. The extension does not request one full covariance matrix across these optional fields; the joint diagnostics describe selected couplings.
- Scalar thermodynamic spectra use the same B1.4 centered scalar spectrum kernel and shared nonzero shell geometry. Units are (field unit)^2*m for spectral density. The transformed Favre fluctuation field sqrt(rho)*(u-u_tilde) is not recentered. Its spectrum density is J/m^2 and integrated shell powers and energy budgets are J/m^3. The zero mode is excluded from all spectral curves and bands, but retained in the complete budget. The direct real-space Favre report is separately cross-checked against the complete spectrum. Empty shells have no per-coordinate comparison observation. No artificial curve smoothing.
- Favre and Reynolds domain means, component moments, covariance/correlation, TKE, turbulent mass flux and kinetic-energy decomposition are reported per realization and compared as individual scalar observations. B1.7's historical algebraic energy split is retained unchanged; B2 reports direct centered energy and its numerical closure residual. These are domain statistics, not local filtered stresses.
- Joint distributions use the default rho-pressure, rho-temperature and pressure-temperature pairs, spatial and mass measures, common finite bins plus explicit underflow/overflow categories, and equal-realization mixture covariance. Joint and marginal discrete total variation, pooled covariance bias, and scalar Pearson-correlation and outside-probability comparisons are available. No joint histogram is inferred for constant/unavailable reference axes, and covariance and histogram availability are separate. B2 compares pairwise distributions, not the entire high-dimensional law.

The B2 report retains compact per-realization joint descriptors but not the per-realization joint histogram matrices. All comparisons retain availability or subset scope; undefined statistics are null, not zero. Each B2 scalar comparison records its SI unit. No new combined acceptance score or nearest-reference descriptor group is introduced.

## Additional outputs

The original B1 files and plots are still produced. The B2 section adds:

| File | Content |
| --- | --- |
| b2_scalar_comparisons.csv | Dimensional thermodynamic admissibility, Favre statistics/energy, spectral accounting and per-realization marginal summary comparisons |
| b2_marginal_comparisons.csv | Thermodynamic spatial marginal W1 approximation, histogram TV, counts and scopes |
| b2_curve_comparisons.csv | Nonzero-shell thermodynamic and Favre spectral comparisons, coordinates, units, ensemble means and counts |
| b2_spectral_band_comparisons.csv | Whole-shell band-power comparisons with support and mode counts, excluding zero mode |
| b2_joint_comparisons.csv | Pair/measure joint and marginal TV, covariance bias, correlation and outside-probability comparisons, availability |
| b2_histograms.csv | Aggregate marginal densities and tails |
| b2_joint_histograms.csv | Complete aggregate two-dimensional bin probability matrices with explicit x/y tail categories and finite-interior density |
| plots/b2_*.png | Optional marginal PDFs, spectral ensemble means with empirical 5–95% envelopes, shared-scale reference/generated interior joint-density panels |

The joint-density panels omit infinite-width tail regions from the axes but show the outside probability; the CSV and JSON retain all tails. The scalar, curve and band comparisons are not calibrated acceptance criteria. The empirical quantile bands describe realization variability, not uncertainty in the estimated population mean.

Saved B1.7 report replay keeps the additive B2 section and original field-run provenance without accessing the EOS or field inputs again. Replay cannot compute B2 from a B1-only report or rebin a saved spectrum into a new shell geometry. A fresh field evaluation is required.

## Verification scope

Twelve integrated regression cases are added in tests/test_b2_evaluation.py: constant-caloric and tabulated EOS ensembles, standalone parity and B1 comparison preservation, lazy shared calibration and no-calibration paths, native endpoint defects and mixed endpoint policies, missing EOS, out-of-table states with available velocity diagnostics, case-table mismatch and reserved-field rejection, nonzero spectral bands, CSV/JSON/plot output, settings validation, and an on-disk HDF5/Torch CLI test with a manufactured hash-pinned AVBP species table, hash failure and B2-preserving replay. These are test definitions, not executed results. The complete updated package could not be checked out locally because GitHub DNS and archive retrieval were unavailable; run the full cluster suite (308 expected with all optional dependencies).

The user previously confirmed the automatic-layout suite passes (296 tests expected). Native AVBP pressure/temperature convention is qualified by the user-reported one-snapshot numerical check near 300 K; the committed native verification script should still be run if not already done. Wider temperature ranges, independent native sound speed/entropy, real-artifact parity and production-scale resource requirements remain open. After the new cluster regression, run the frozen M49 B2 benchmark and inspect its output integrity and numerical closure before proceeding to B3 pressure-dilatation and compressible spatial diagnostics.

## B3 extension

B3.4 optionally reuses the already augmented unique EOS snapshot in B2 and the same reference calibration/main field-loading passes. B2-only runs retain their diagnostic definitions. The B3 extension uses a separate versioned report and optional explicit transport JSON; it does not infer viscosity from the EOS. See [integrated B3](INTEGRATED_B3.md).
