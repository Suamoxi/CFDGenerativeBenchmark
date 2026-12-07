# B3.4 — Integrated compressible gradient and energy-conversion statistics

## Scope and configuration

B3 is an opt-in extension of the existing periodic HIT runner. Enable both options.enable_b2 and options.enable_b3. This preserves the B1-only and B2-only paths and their physical comparison definitions; when B3 is enabled the case signature additionally records the explicit transport declaration (or null). The existing B1/B2 report sections remain, with an additional b3 section using protocol integrated_b3_si_v1. There is no new generator execution or model checkpoint loading.

The preset configs/m49_periodic_e1000_b3.json is based on the B2 preset, using the same frozen M49 validation artifact and explicit AIR EOS. It intentionally does not declare transport. An optional campaign-level transport_file points to a JSON accepted by configure_case_transport, relative to the campaign JSON or absolute. It requires enable_b3. The declaration must identify the case, model, parameters and provenance, and explicitly supply a bulk-viscosity coefficient. See VISCOUS_DISSIPATION.md for supported constant/Sutherland models. The CLI records the transport file's path, size, mtime and SHA-256 and rechecks the content hash against the loaded declaration. The identical transport law must apply to both populations. A missing declaration is not an implicit inviscid or Stokes model. Invalid explicit declarations are structural errors.

For M49, the active molecular viscosity and bulk-viscosity convention still need native qualification. No transport coefficients have been selected for the actual M49 campaign. The current preset computes kinematics and pressure-dilatation, while explicitly reporting unavailable molecular dissipation. Add a case-qualified transport_file to a copy of the preset after qualification. Run the complete supported-environment regression before the real-artifact evaluation.

~~~bash
python -m cfdbenchmark \
    --config configs/m49_periodic_e1000_b3.json \
    --output results/m49_periodic_e1000_b3 \
    --plots \
    --hash-artifact
~~~

Choose a new output directory. With the current preset this is a partial physical B3 evaluation (no dissipation), not full native transport qualification.

## Local kinematic fields

Use A_ij=partial_j u_i in s^-1 from B3.1 on the qualified unique periodic grid. The B3.1 second-order centered stencil is unchanged, including high-wavenumber attenuation and Nyquist-direction blindness. The existing B1 divergence/curl path remains independent and lightweight. Define theta=tr(A), vorticity omega=curl(u), S=(A+A^T)/2 and S_star=S-theta I/3.

The velocity_gradient_fields array-level operator returns 20 scalar fields:

- Nine components grad_{u,v,w}_{x,y,z} in s^-1;
- divergence and three vorticity components in s^-1;
- divergence_squared, vorticity_squared, gradient_squared=A:A, strain_squared=S:S, and deviatoric_strain_squared=S_star:S_star, in s^-2;
- Q_gradient and R_gradient, in s^-2 and s^-3 respectively.

The full compressible invariants are coefficients of the characteristic polynomial:

    det(lambda I-A) = lambda^3-theta*lambda^2+Q_A*lambda+R_A,
    Q_A = 0.5*(theta^2-tr(A^2)),
    R_A = -det(A).

Q_A is computed as the sum of principal second-order minors. It is not the usual incompressible Q criterion at nonzero trace. The B3 marginal distributions do not constitute a joint Q-R topology analysis.

The periodic_gradient_budget operator retains full uniform-domain quadratic means and signed closure errors:

    <A:A> - (<theta^2>+<|omega|^2>),
    2<S_star:S_star> - (<|omega|^2>+4<theta^2>/3).

These are discrete full-domain identities, not pointwise or arbitrary-weight formulas. The kernel rejects invalid/nonrepresentable tensors or scalar contractions; no finite-subset masking or clipping is applied.

## Energy-conversion diagnostics

The snapshot B3 extension additionally derives pressure_dilatation=p*theta and dissipation_shear, dissipation_bulk, dissipation_total, all in W/m^3. It reuses the B3.2 and B3.3 numerical definitions and reductions. Positive pressure-dilatation is a kinetic-energy source, whereas positive viscous dissipation is a kinetic-energy sink. Both are conversion between reservoirs rather than an SGS interscale energy flux.

Pressure requires finite positive EOS pressure on the complete unique support. The Sutherland model requires finite positive EOS temperature; constant molecular transport does not require EOS or energy. Either dissipation model also requires valid velocity and explicitly nonnegative molecular coefficients. Unavailable kinematic, pressure-dilatation or dissipation prerequisites are reported separately. A failure of the full gradient family makes both gradient-dependent conversions unavailable; absence of transport does not prevent pressure conversion or kinematic diagnostics. Per-field statistical failures are retained independently. A finite but invalid pressure/temperature is not used. These are resolved molecular estimates using the chosen discrete derivative, not native AVBP viscous stress, SGS dissipation, numerical dissipation or a complete energy balance.

The B3 per-sample report preserves the B3.2 signed compression/expansion and net conversion, RMS, absolute rate, sign fractions, covariance/correlation and numerical closures, and B3.3 shear/bulk/total means and integrated rates, viscosity statistics, bulk fraction, RMS, closure and mass-specific mean <Phi>/<rho>. Scalar comparisons include an explicit unit and available-subset scope. Missing quantities remain null.

## Population workflow and reporting

Reference-only calibration shares the existing B1/B2 pass. B3 marginal bins use the same histogram_bins and histogram_sigma options, based exclusively on equal-realization reference volume-mixture statistics. Constant or unavailable axes have no automatic edges; disabled histogram calibration does not suppress moments or requested spatial W1 representatives. Both populations use the same edges and explicit uniform physical volume weights. No independent generated-data calibration, renormalization after tail deletion or arbitrary fallback range is used. Each main pass loads one realization at a time, reuses the B2-reconstructed EOS fields, and forms one B3 full velocity gradient. B3 local scalar arrays are mapped back to the exact unique storage order before evaluating the existing B1.3 statistics. Native duplicate defects remain observable in the B1 raw endpoint audit; B3 uses only the retained unique view and no repaired native stencil. B3 reserves its derived field names to prevent accidentally using input auxiliary fields.

The B3 population mixture gives equal weight to available realization distributions. Report per-field moments, empirical quantiles, mean histogram with tails, exact unpaired scalar descriptor W1 and approximate spatial W1 from common-count midpoint quantile representatives. After comparisons, retain compact per-sample statistics and family reports and aggregate histograms, but remove B3 per-sample histograms and spatial W1 representative arrays. This does not change the stored B1/B2 formats or guarantee constant memory with ensemble size. Full gradient/strain temporary arrays still require production resource qualification. Q and R are compared as marginal fields, not joint distributions. No new spectra, smoothing, transfer estimates or global acceptance score are introduced.

Additional CSVs:

| File | Content |
| --- | --- |
| b3_scalar_comparisons.csv | Dimensional per-realization conversion, dissipation and kinematic budget comparisons, and marginal moment comparisons |
| b3_marginal_comparisons.csv | Field-wise approximate spatial W1, histogram TV, availability |
| b3_histograms.csv | Aggregate reference/generated PDFs and tail probabilities |
| b3_availability.csv | Counts for kinematics, pressure_dilatation and dissipation |

Optional b3_pdf_*.png plots display the finite interior densities with tail probability annotations. Unavailable or uncalibrated histograms are not plotted. The report retains the resolved field units, bin calibration, transport declaration, family availability and comparison scopes. Saved-report replay preserves B3 without rereading field/transport inputs, and cannot compute B3 from an earlier B2-only report.

## Verification scope

The 14 new gradient-invariant tests passed, including analytic nonzero-trace tensors, independent characteristic-polynomial checks, strain and rotation, full periodic identities and rejection of invalid/nonrepresentable tensors. The 50 preceding array-level transport/dissipation tests also passed after factoring out the shared dissipation reduction. One hundred manufactured random periodic pressure fields produced exactly identical results through the public and shared precomputed pressure-dilatation reductions. The staged gradient module, gradient tests, dissipation module and pressure-dilatation module match the tested source hashes. These are isolated numerical checks using pinned dependencies or verbatim helper bodies, not full package execution.

Ten integrated regression cases in tests/test_b3_evaluation.py cover both transport laws, B1/B2 comparison preservation, shared calibration, standalone parity, absent EOS/transport and unavailable subsets, native duplicate defects/mixed endpoint policies, transport metadata and reserved names, option validation, report output/replay, and CLI transport-file provenance. These have not been executed locally because direct GitHub checkout is blocked by DNS. The expected full suite size is 473 (449 prior + 14 gradient + 10 integration), with all optional dependencies in the supported Python environment. No new M49 run or native solver qualification was performed. The earlier B2 report-integrity and maximum per-realization Favre-closure issues remain open; the B3 compaction does not repair previously truncated reports. B4 follows complete B3 regression and the relevant transport qualification, beginning with an audit of the existing dnstoles implementation.
