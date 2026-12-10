# B4.4 — Integrated same-grid multiscale SGS and energy-transfer diagnostics

## 1. Scope and configuration

B4.4 adds an opt-in extension of the existing periodic HIT runner. The input fields remain on the qualified unique periodic Cartesian lattice. Set enable_b2=true, enable_b4=true and an explicit nonempty b4_filters sequence. B3 may independently be enabled. The earlier B1–B3 physical comparison definitions are unchanged; B4 has a separate integrated_b4_si_v1 section. The case and EOS signature is shared with B2.

~~~json
{
  "enable_b2": true,
  "enable_b3": true,
  "enable_b4": true,
  "b4_filters": [
    ["top_hat", 0.00003542549547336183],
    ["top_hat", 0.00007085099094672366],
    ["top_hat", 0.00014170198189344732]
  ]
}
~~~

These are an example options fragment for M49, not a complete configuration or a prescription for the AVBP LES filter. Each pair is the kernel ("top_hat" or "gaussian") and a positive finite isotropic width in metres. Duplicate pairs are rejected, but equal physical widths with different kernels are valid separate scales. Widths must not exceed the smallest domain length, and the centered derivative requires at least three unique points per direction. The ordering is retained in identifiers scale_000, scale_001, etc. Disabled B4 requires an empty b4_filters list. No automatically inferred scales or default LES filter width.

The preset configs/m49_periodic_e1000_b4.json copies the frozen B3 campaign and explicitly specifies the proposed widths 2h, 4h and 8h using the configured box length and 32^3 unique grid. Each report records physical width and all three width/spacing ratios. The preset still has no qualified molecular transport declaration; B3 molecular dissipation remains unavailable. B4 inviscid work does not require that declaration.

After complete regression, an exploratory campaign may be run:

~~~bash
python -m cfdbenchmark \
    --config configs/m49_periodic_e1000_b4.json \
    --output results/m49_periodic_e1000_b4 \
    --plots \
    --hash-artifact
~~~

No rerun is required to develop the next numerical milestone. This preset consumes frozen fields, not generator checkpoints. Since the M49 fields originate from LES, the additional filter describes interscale interactions within the represented fields. It is not the true missing DNS-to-LES closure, a mesh restriction, or the native AVBP implicit filter. B4.5 will address matched restriction and SGS/SR consistency.

## 2. Physical observables and independent availability

Use one B4.1 filter at a time, retaining B4.2 conservative and Favre moment definitions and the B4.3 FD2 derivatives/sign conventions. The 27 local scalar marginals are:

- rho_bar, rhoE_bar;
- kinetic_filtered, kinetic_resolved, kinetic_sgs (J/m^3);
- pressure_bar=G(p(U)), pressure_resolved=p(G(U)), pressure_commutator and temperature_resolved;
- six independent tau_ij components in Pa (tau_xx, tau_xy, tau_xz, tau_yy, tau_yz, tau_zz);
- b_x, b_y, b_z, density-velocity covariance in kg/(m^2*s);
- pi, pi_deviatoric, pi_dilatational, lambda, pi_plus_lambda;
- pressure_dilatation_resolved, pressure_dilatation_favre, pressure_dilatation_filtered_fine, pressure_dilatation_subfilter.

All nine transfer/conversion rates have units W/m^3. See FILTERED_FAVRE_MOMENTS.md and SGS_TRANSFER.md for the exact definitions. Positive Pi+Lambda means forward interscale kinetic-energy transfer; negative means backscatter. Positive resolved pressure conversion means kinetic-energy production. The subfilter pressure conversion is a signed correction, not an interscale flux. Never combine these into a universal score or assume a complete filtered energy balance.

For each rate q, compare per-realization net, signed positive and negative contributions, mean absolute rate, sign-split closure, integrated instantaneous power, RMS, sign-volume fractions and net/absolute ratio when defined. The negative contribution is signed; for transfer rates its magnitude describes backscatter intensity, while the negative volume fraction describes spatial prevalence. A small net can conceal large opposite contributions. The 152 explicit scalar descriptors include these budgets, kinetic-energy integrals, raw stress negativity, original/shifted energy closure, fine/filtered EOS admissibility and invalid fractions, constant-gamma identity residual where defined, deformation split RMS and global pressure-work mean closure. Numerical residuals are not physical transfer mechanisms.

Retain per-scale family availability (six B4.2 and seven B4.3 families) and field-specific statistical availability. An available thermodynamic report may describe an inadmissible state, so retain its separate admissibility indicator and invalid fractions. A missing EOS does not remove valid deformation work; an unavailable filtered-state EOS does not remove valid fine-filtered pressure and baropycnal work. Missing pressure does not give zero transfer, and a valid p_bar cannot be replaced with p_res. Invalid finite nonpositive pressure_resolved or temperature_resolved are excluded as whole unavailable marginals, not selectively masked; B4.2 admissibility still records the underlying defects. No clipping or repair. A failed statistical reduction remains unavailable independently of local array availability.

## 3. Shared evaluation and population comparisons

The existing reference-only calibration pass is shared with B1–B3. At each scale the same reference pooled mean/std convention defines histogram edges using histogram_bins and histogram_sigma. Constant/unavailable reference fields have no automatic edges. With histogram_bins=0 no B4 marginal calibration is performed; moments and optional spatial W1 remain available. No generated-data calibration.

B2 reconstructs fine EOS fields once on the qualified unique view per required pass. B4 uses those fields and the B2 fine-state report (computed once during reference calibration and reused from B2 in the main pass). Each filtered conservative state is separately reconstructed because the EOS is nonlinear in general. Fine conservative velocity used for the fine pressure product is formed once per realization per pass. The B4.2 standalone wrapper and B4.3 report reducer are factored for shared internal use without changing array-level formulas or standalone public APIs. The filter coefficient vectors are prepared once per configured scale. B4 does not retain full filtered fields across scales; it still evaluates B4.2 density/momentum moments and filtered-state EOS separately at each scale. This is not a claim that every intermediate array or derivative is shared.

The same reference/generated physical measure and case are used for each scale, with Cartesian scalar arrays mapped back to unique storage order. Raw endpoint defects remain in the existing B1 audit; no native duplicate is repaired or assigned an independent periodic stencil. B4 reserves its derived scalar names on source snapshots to prevent using auxiliary fields in their place. One population realization at a time is loaded, without an extra B4 loading pass. Each available realization contributes equal probability measure. Per-scale comparisons are unpaired: common histogram TV including tails, exact scalar W1, approximate spatial W1 using equal-count midpoint quantile representatives, and per-realization moments/quantiles. Normalized distances remain undefined at zero reference denominator. Missing quantities remain null and comparisons on incomplete populations explicitly indicate available_subset.

Intermediate spatial W1 representatives are stored as compact NumPy float64 arrays until comparison, and both these arrays and per-sample histograms are removed before serialization. The final report retains per-sample scalar descriptors, availability reasons, moments and quantiles plus population histograms. Peak temporary fields still include full stress/gradient arrays, and the descriptor memory grows with number of scales, realizations, fields, bins and representative count. For 360 realizations, 3 scales, 27 fields and 2048 representatives, the representative data alone would occupy at most 360*3*27*2048*8 = 477757440 bytes (about 456 MiB) before comparison, excluding all other data and copies. This is an upper bound from array shapes, not a measured resource result. Production memory/runtime qualification remains open.

## 4. Outputs and replay

The separate b4 report section has case, field_units, derivative, support, sign conventions, and scales. Each scale records filter metadata, common reference calibration, reference/generated compact reports and comparisons. The additional CSVs are:

| Output | Content |
| --- | --- |
| b4_scalar_comparisons.csv | Dimensional scalar descriptor and per-realization marginal-moment comparisons |
| b4_marginal_comparisons.csv | Approximate spatial W1, histogram TV and field availability |
| b4_histograms.csv | Aggregate reference/generated PDFs with explicit tail probabilities |
| b4_availability.csv | Family availability counts per population |
| b4_scale_curves.csv | Selected kinetic and rate means, q05/q50/q95 and availability per scale |

Every row includes the scale identifier, filter kind, physical width and three width/spacing ratios. Optional plots include selected PDFs (K_sgs, Pi, Lambda, Pi+Lambda and subfilter pressure conversion) at each width, and selected scale curves with mean and realization 5–95% range. The ranges are not confidence intervals. Different filter families are plotted separately; no interpolation across unavailable scale values is used. All marginal PDFs remain available in CSV, avoiding a plot for every component/scale. The existing summary.json completion-marker and saved-report replay path are retained. Replay can reproduce B4 outputs from a complete B4 report; it cannot compute B4 from a B3-only report or repair previously truncated reports.

## 5. Verification

The exact staged b4.py and test_b4_scale_statistics.py were tested in an isolated numerical source tree along with the exact refactored sgs_transfer.py. Four new tests and all 44 preceding SGS-transfer array tests passed (48 passed in 0.98 s, Python 3.13.5, NumPy 2.3.5, pytest 9.0.2). The new tests use actual B4.1 filters, B4.2 array moments, B4.3 transfer and signed reductions, exact contracts.py and reproduced B1.3 statistical helper bodies. They cover separate top-hat/Gaussian scales, storage permutation and tensor component extraction, invalid filtered-state pressure exclusion, availability subsets, exact zero discrepancies for identical kinematic populations, histogram normalization including tails, no field reloading during population reduction, JSON-safe report compaction, sample identity and filter/derived-name validation. They deliberately do not execute the EOS/mesh snapshot adapters or complete integrated runner; the local isolated imports for those unused paths are stubs that raise if called. See TRACEABILITY.md for hashes.

Eighteen additional tests in tests/test_b4_evaluation.py cover nine malformed scale lists, option and geometry validation, both EOS models with common loading passes and standalone parity, B1/B2 preservation, identity filter, reference-only calibration, missing EOS and disabled histogram/spatial W1, available subsets, filtered EOS outside the table, mixed policies and duplicate audits, reserved names, CSV/plot/report replay, and coexistence with B3 when no transport is declared. These tests are added but not executed locally because direct GitHub checkout was blocked by DNS. Run the complete supported-environment regression (628 expected with optional dependencies: 606 prior + 4 focused + 18 option/integration). No new M49 run, native solver qualification or production resource measurement occurred. The user reports all B4.3 tests passed. B4.5 is next after the B4.4 regression; B2 integrity, maximum individual Favre closure, pinned dnstoles parity and native transport remain independent open qualification gates.

## Subsequent operator-matched development

The user reports the complete B4.4 cluster suite passed. B4.5a adds a standalone nested restriction and full physical Euler-flux correction; B4.4 remains same-grid scale analysis. It does not convert an existing B4.4 report into a DNS-to-LES closure target. See [nested restriction and Euler flux](NESTED_EULER_FLUX.md).
