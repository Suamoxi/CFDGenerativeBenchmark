# B4.5c.1 — Operator-matched restricted population statistics

## Scope and scientific interpretation

The user reports the B4.5b cluster suite passed (728 expected, exact count not supplied). B4.5c is split into three small checkpoints: this first one compares two fine-field populations under the same positive operator; the next addresses nested hierarchies and scale bands; the third addresses explicit matched coarse-state and SR consistency and campaign integration. This split avoids confusing unpaired distribution agreement with a paired conditioning constraint.

For a prescribed positive Q, each reference or generated fine realization is restricted independently to Q(U), with the B4.5a/b local Favre stress, kinetic-energy partitions, filtered-fine pressure Q(p_f), state-consistent coarse pressure p(Q(U)), and full physical Euler correction Q(F(U))-F(Q(U)). Neither a new EOS nor a new numerical operator is introduced. One common restriction is selected for both populations; do not compare a direct target overlap against a different nested operator merely because their dimensions agree.

## Standalone Python API

    from cfdbenchmark.b45 import evaluate_restricted_population

    report = evaluate_restricted_population(
        reference, generated, fine_grid,
        reference_policy="periodic_quotient",
        generated_policy="periodic_quotient",
        target_grid=coarse_grid,
        histogram_bins=200, histogram_sigma=10.,
        spatial_w1_points=2048,
    )

Both grids are qualified PeriodicCartesianGrid instances. Alternatively pass factors=(2,2,2) instead of target_grid for the nested restriction; exactly one is required. The source populations must use the same qualified source geometry and exporter ordering under their declared policies, matching case physical metadata including the EOS table/source/provenance, and a common split. Both roles are explicit; IDs do not imply pairing. The restriction is constructed once and reused. Geometry, physical case, endpoint policies, snapshot protocol and dimensional field lists are included in the report. The API is standalone and does not change B1–B4.4 runner, CLI, configuration or report replay. Evaluate different operators with separate reports for now; no multi-operator shared loading claim.

## Retained observables and reductions

There are 38 local scalar fields on the canonical target lattice: restricted density and total energy; three kinetic-energy densities; three pressure quantities (filtered, coarse EOS, and commutator); six independent SGS stress components; three density-velocity covariance components; three restricted momentum components; three Favre velocity components; and 15 Euler correction components (direction first, conservative channel second). All use explicit target dual volumes. Mass, momentum and energy flux corrections have units kg/(m^2*s), Pa and W/m^2 respectively; never combine these dimensions in a single norm.

There are 38 per-realization scalar descriptors, including physical conservative integrals, kinetic-energy integrals, grouped flux RMS and maximum absolute values, fine/coarse thermodynamic admissibility and invalid fractions, and numerical closure diagnostics. Closure errors are numerical audit quantities, not physical quality scores. The nine family statuses describe evaluation availability; in particular a completed thermodynamic audit can report an inadmissible state. Pressure fields with nonfinite or nonpositive values are not compared as valid pressures; available kinematics remain independently comparable. Missing/incomplete populations remain explicitly unavailable or available_subset, never assigned zero error.

For each field, use existing B1.3 weighted moments, realization quantiles, equal-realization spatial mixture, exact scalar W1 and optional approximate spatial W1 (equal-count midpoint quantile representatives). Common marginal histogram edges are calibrated only from reference pooled mean/std with explicit tails. Constant or unavailable reference mixtures have no automatic edges. Optional normalization by reference standard deviation remains undefined at zero denominator. No new covariance or global acceptance score. Endpoint audit is retained per realization; no field repair or use of source auxiliary p/u.

Reference-only calibration adds one reference loading pass when histogram_bins > 0. Main evaluation loads each realization once per population and processes a single snapshot at a time; it does not retain local fields or reload them during comparison. The stored descriptor arrays still scale with realization count, field count, bins and representative count; for 360 realizations, 38 fields and 2048 representatives the float64 representative arrays alone could occupy 360*38*2048*8 = 224133120 bytes (about 214 MiB), excluding histograms and temporary arrays. This is a shape-based bound, not a measured resource result. Representatives and per-realization histograms are removed after final comparison; aggregate histogram masses, tails, per-realization moments/quantiles, case and operator metadata remain. Report protocol restricted_population_si_v1.

## Verification

The 5 focused reduction cases and 16 qualified snapshot/evaluator cases passed together with all 52 prior B4.5b geometry/flux/snapshot cases in an isolated source tree (73 passed in 1.34 s; Python 3.13.5, NumPy 2.3.5, pytest 9.0.2). The exact existing contracts, Cartesian operator, nested restriction, direct restriction, complete Euler flux module and tabulated caloric module were hash-checked. Needed existing statistics, Favre, thermodynamic, mesh validation, calibration and fixture function bodies were reproduced from pinned source; local reduced package exports and modules are not the complete installed package. The tested snapshot path uses actual EOS reconstruction and qualified geometry, not mock EOS results. The new source and test Git blob hashes match the staged files.

Coverage: both restriction families and EOS backends, mixed endpoint policies, reversed/unpaired sample identities, dimensional tensor component extraction, standalone parity, reference-only calibration and tails, unequal population counts, independent invalid-state availability, constant reference mixtures, disabled calibration/representatives, strict JSON, no reload during reduction, metadata/order/split and option rejection. A manufactured density scaling gives reference rho_bar mixture mean 3 kg/m^3 and pooled std 1 kg/m^3, reference edges [1,5] kg/m^3 for sigma=2, all generated density probability in the upper tail and histogram TV=1. Identical matched populations give zero spatial W1 and histogram TV for tested available fields. No native AVBP, real M49, upstream runtime parity or production-scale resource measurement occurred.

Direct GitHub checkout was blocked by DNS. Run the full supported Python 3.11/3.12 regression, 749 tests expected with all optional dependencies (728 prior + 21 new). B4.5c.2 next: distinguish exact nested scale-band partition from explicitly composed or independently direct nonnested restrictions. B4.5c.3: explicitly paired coarse conditions and SR consistency, independent native LES controls where actually available, and campaign integration. Existing B4.5a/b geometry and physics definitions remain unchanged.
