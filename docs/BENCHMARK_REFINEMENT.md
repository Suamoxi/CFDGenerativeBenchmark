# B1.7 — Physically grouped comparisons and report replay

## Scope

The integrated report protocol is now integrated_periodic_hit_si_v2. B1.7 is descriptor/report postprocessing of the qualified common unique periodic view. It neither evaluates model architectures nor changes any B1.2–B1.5 field kernel. It replaces the historical single nearest-reference distance, adds two physically interpretable comparison families, and can operate on an existing B1.6 summary.

## 1. Zero modes and energy separation

For the common unique physical volume V, take the five conservative domain means (M/V, P_x/V, P_y/V, P_z/V, E_total/V). The zero Fourier mode of each uncentered conservative field on the uniform periodic unique grid equals its domain mean under the normalized DFT convention. Compare these values as unpaired empirical populations. Retain the dimensional mean bias, exact scalar W1 and availability counts.

Use the case-supplied positive SI rho_ref and U_ref to form physical scales rho_ref, rho_ref U_ref, rho_ref U_ref^2. Report both bias and W1 divided by the corresponding physical scale. This preserves measurable discrepancies for invariant reference means without dividing by tiny reference-population fluctuations. It is not a conservation constraint between arbitrarily paired samples. No scale is inferred if missing; the dimensional comparisons remain available.

The Reynolds energy split uses the mean velocity returned by B1.4 and the existing full fluctuation quadratic mean:

- mean specific velocity energy = |mean(u)|^2/2;
- Reynolds fluctuation energy = mean(|u-mean(u)|^2)/2.

Both are in m^2/s^2; their physical normalization is U_ref^2. Separately, use the existing global totals to compute

- K_bulk = M |P/M|^2/2;
- K_fluctuation = K_total - K_bulk.

These integrated energies are in J and have the case scale rho_ref U_ref^2 V. This is an algebraic density-weighted bulk/fluctuation separation when mass is positive and the kinetic integral and bulk velocity are available. No EOS is needed; no new density-weighted spectral or Favre distribution estimator is introduced. The remainder is not clipped, including small negative values caused by arithmetic cancellation. Raw domain velocity means use U_ref. Missing/nonfinite derived quantities remain unavailable.

## 2. Spectral-band observables

Default relative edges: (0, 0.25, 0.5, 1). The boundaries partition the nonzero spherical spectral support of B1.4/B1.5, normalized by the inscribed Nyquist cutoff, not the Hermitian-safe support. Assign each occupied radial shell as a whole by its center, with left-inclusive, right-exclusive bands except the final upper boundary. This is a shell-center band approximation, not an exact rebinning of individual Fourier modes.

For each band b, sum the saved scalar and Reynolds shell powers. For Fourier covariance curves integrate density times each shell width. Report total/longitudinal/transverse energy, component and cospectral terms, and diagonal/cross longitudinal contributions. Retain their signs. For nonzero appropriate denominators, compute the ratios from the integrated values:

- dilatational fraction = sum_b(longitudinal shell energy) / sum_b(total shell energy);
- cross cancellation = -sum_b(cross shell energy) / sum_b(diagonal shell energy).

These are per-realization ratios before population comparison, not ratios of ensemble means or averages of shell fractions. An empty band is unavailable (not a zero observation); a band with occupied modes and exactly zero energy has zero energy and an undefined corresponding ratio. Record the support identifier, normalized bounds, physical cutoff, occupied shell indices, mode counts and units. Common band metadata must agree across the populations; different spectral supports are not implicitly mixed. All-unavailable source spectra have their reasons in the original per-sample reports. Retain raw SI comparisons and counts, including the legacy std-normalized scalar W1 as an optional individual diagnostic; it is not used as a grouped score.

## 3. Three separate descriptor spaces

For each group, compute RMS Euclidean nearest distances on the active feature vector, using the reference-only mean and the positive scale s_j for each feature. Report fidelity (generated to reference), coverage (reference to generated), and reference leave-one-out distance. There is no combined distance across groups.

| Group | Features | Normalization |
| --- | --- | --- |
| conservation | Five conservative domain means | Fixed case convective scales above |
| fluctuations | Per-field spatial std, scalar spectral-band powers, within-snapshot off-diagonal correlations when requested | max(reference population std, epsilon times characteristic scale) |
| compressibility | Full-domain RMS divergence and vorticity (trim 0), Hermitian-safe dilatational fraction, integrated spherical longitudinal diagonal and cross contributions divided by spherical total energy | max(reference population std, epsilon times characteristic scale) |

For a spatial std descriptor the characteristic scale is the RMS over reference realizations of the spatial std; for each corresponding scalar spectral band it is that RMS squared (the mean full spatial variance, not the individual band energy). Correlation and dimensionless coupling features have characteristic scale 1. The gradient descriptors share the characteristic RMS sqrt(E_ref[theta_RMS^2+omega_RMS^2]) in s^-1, rather than the possibly tiny RMS divergence scale. The compressibility group distinguishes the safe-support fraction and the raw-sphere covariance terms; the latter are not substitutes for safe-support energies.

The default descriptor_relative_floor is epsilon=0.05, a configurable numerical/physical scale-floor convention, not a calibrated tolerance or a demonstrated optimal weighting. Use the same settings for comparable reports. Omit a reference feature only if it lacks finite values in every reference realization or a usable positive scale. A constant reference feature is retained if such a scale exists. A zero characteristic fluctuation scale does not license a guessed floor; the dimensional diagnostic remains separate. Generated rows missing active descriptors are explicitly unavailable for that group. A group can be unavailable; it must not be interpreted as a zero discrepancy. Record actual reference std, chosen scale, characteristic scale, omitted feature reasons, available IDs and raw descriptors. A zero reference leave-one-out baseline produces an undefined ratio. No independence, uncertainty or memorization guarantee follows from these distances; matched-count/reference-block calibration remains B5.

## 4. Configuration and replay

New optional BenchmarkOptions fields are spectral_band_edges (strictly increasing from 0 to 1) and descriptor_relative_floor (finite, strictly positive). The M49 preset and generic template explicitly contain the defaults. Full evaluation via --config automatically produces the v2 report.

Existing v1 or v2 summaries can be reprocessed without CFD input files:

~~~bash
python -m cfdbenchmark --from-report results/m49_periodic_e1000/summary.json --output results/m49_periodic_e1000_b17 --plots
~~~

Keep the original report unchanged. The replay reads the saved JSON, recomputes only the B1.7 descriptors/comparisons, and writes the new output directory. Existing per-sample reports and earlier physical comparison sections are retained. The old combined nearest-reference output is replaced rather than interpreted as a valid composite. Input report identity and current source digest are recorded separately from original field-run provenance. The two added tables are zero_mode_comparisons.csv and spectral_band_comparisons.csv; nearest_reference.csv now includes a group column and plots have group-specific names. All three group distances and both new families are also in summary.json.

## 5. Verification gate

The added manufactured tests and saved-report replay are recorded in [traceability](TRACEABILITY.md). Test the full raw-field evaluator path on the supported cluster environment. The replay verifies that an existing report's common physical observables are preserved, not that those observables equal independently produced upstream results.

Before declaring V0.1 scientifically qualified, compare the same frozen reference/generated IDs to the pinned GraphAttention results on the common definitions, with explicit numerical tolerances and matched units/support. Record intentionally different definitions separately (e.g. scalar power normalization and the new descriptor grouping). This is numerical regression of the benchmark, not an architecture comparison. The independent native-reference alignment and production resource checks also remain open. B2 extends the physics, not the model assessment campaign.
