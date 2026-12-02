# B1.4 — Spectra and periodic spatial statistics

## Scope and input contract

Protocol: periodic_multiscale_si_v1. The first implementation operates on the B1.1 qualified periodic Cartesian mesh, using the retained unique periodic representatives in native order before scattering into Cartesian C order. Inputs are dimensional SI. Scalar spectra support rectangular uniform grids; axis-averaged velocity spatial statistics require a cubic grid and equal positive spacing (relative tolerance 1e-6). No interpolation, arbitrary radial pair enumeration, density weighting or assumption of exact statistical isotropy is made.

For keep-policy artifacts, the wrapper reports an independent endpoint audit of all requested raw field dependencies, even if a derived calculation fails, then selects the retained analysis view without repairing or averaging the duplicate endpoints. This is the legacy FFT analysis convention, not a declaration that inconsistent data satisfy periodic boundary conditions. Consult the B1.2 stored/unique conservative reports and endpoint audits together. Reduced artifacts do not contain independent duplicates; the endpoint audit is null. A nonfinite value on the retained support makes its diagnostic unavailable. Raw finite scalar fields may be evaluated even when the conservative state is inadmissible. Velocity is reconstructed from momentum/rho, with finite strictly positive rho on the retained support. No EOS is inferred.

## Spectra

For N unique grid points, let a(k) be the Fourier coefficient normalized by N (equivalently NumPy's orthonormal forward FFT divided by sqrt(N)). For scalar q the mode weight is |a_q(k)|^2; for the velocity vector it is 0.5 sum_i |a_ui(k)|^2. The snapshot wrapper subtracts the per-realization spatial mean of each component before transforming. The lower-level spectrum functions also accept subtract_mean=False; the resulting total is a quadratic mean, not the fluctuation variance.

Wavenumbers are angular wavenumbers in rad/m, from 2*pi*fftfreq(n, d=spacing). Retain nonzero modes satisfying |k| <= min_i(pi/dx_i). Use num_k_bins uniform radial bins from zero to the cutoff. The standalone APIs retain their 32-bin default; num_k_bins="auto" resolves to floor(n/2) on a unique cubic grid with equal spacing. This is the integrated benchmark default. Explicit positive integer counts preserve the historical layout, also on rectangular grids. On even cubic grids the automatic width is 2*pi/L, and on odd grids it is n/(n-1) times 2*pi/L. The resolver is shared by scalar, Reynolds, Favre and Fourier-covariance spectra. No spectral smoothing is applied to numerical comparisons. The last bin includes the cutoff. Shell power is the sum of mode weights in that bin; density is shell power divided by bin width, not an average per mode. Scalar density has units (scalar SI unit)^2*m; the Reynolds velocity-energy density has units m^3/s^2.

Report:
- physical_quadratic_mean: direct physical-space scalar mean-square or half velocity mean-square after the selected mean treatment.
- retained: sum of all nonzero mode weights inside the Nyquist sphere, equal to the sum of shell powers.
- zero_mode: the zero Fourier coefficient's quadratic weight.
- outside_sphere: all remaining nonzero modes.
- fourier_total: retained + zero_mode + outside_sphere; parseval_error is Fourier total minus direct physical quadratic mean.
- nyquist_plane_union: weight on the union of even-grid Nyquist planes. It overlaps the other categories; never add it as a fourth disjoint budget term.

All bins, including empty bins, are retained in the per-realization report, with their mode counts. Empty bins have zero shell power but are unavailable for population comparisons, not evidence of spectral agreement. For comparison with the historical scalar raw shell powers, multiply new shell_power by N and retain only occupied bins. The historical velocity spectrum is obtained directly by retaining occupied bins of density (up to FP64 rounding). The velocity convention is the Reynolds fluctuation energy per unit mass in the unweighted spatial sense, not the Favre or density-weighted turbulent kinetic energy; the latter remains B2. The Nyquist diagnostic does not imply a derivative or projection convention, which must be qualified separately in B1.5.

## Spatial correlations and increments

For a cubic grid of n unique points per axis and spacing h, evaluate lags ell = 0,...,max_lag with r=ell*h, max_lag <= floor(n/2). The default is the half-box range. Each direction is a positive Cartesian axis; use periodic shifts, not interpolation or all-direction radial sampling. Let u' be the componentwise spatial fluctuation and C_ij(r) = average_x[u'_i(x) u'_i(x+r e_j)] (i is velocity component, j separation direction). With variance v_i:
- R_L = mean_j(C_jj/v_j).
- R_T = mean over the six i != j of C_ij/v_i.
- R_vec = mean_j(sum_i C_ij / sum_i v_i).

These match the historical normalization when all component variances are positive. If any component variance is zero, the complete longitudinal/transverse normalized curves are undefined (null); do not change the direction weights by omitting components. Vector correlation remains defined when total variance is positive. Valid raw increment statistics remain available even for degenerate components.

For delta_j u(x,r) = u(x+r e_j)-u(x):
- S_p^L(r) = mean_j average_x[(delta_j u_j)^p], p=2,3,4.
- S_abs3^L uses |delta_j u_j|^3 rather than its signed cube.
- S2_vector = mean_j average_x[|delta_j u|^2].
- Longitudinal flatness = S4^L / (S2^L)^2. It is undefined when S2^L is zero (including r=0).
Units are (m/s)^p for order p, dimensionless for flatness/correlations. Report r_m and r_over_box. The signed third-order increment is a scale-dependent asymmetry diagnostic; it is not itself a complete compressible kinetic-energy flux or a universal four-fifths-law test.

## Population comparison

Evaluate one realization at a time with the same qualified geometry, requested fields and settings. The shell geometry is reused within each population. Curves report available realization counts, mean, standard deviation, and 5/50/95% linearly interpolated empirical quantiles per coordinate (these are ensemble curve summaries, not B1.3 weighted spatial quantiles). Per-sample spectra retain their Fourier energy budgets and endpoint audits. Comparisons use exact empirical W1 of the per-realization values at each occupied bin or valid lag, and generated-minus-reference mean bias. No arbitrary pairing. Missing values are null and comparisons explicitly distinguish complete, available_subset and unavailable. Different endpoint storage policies may be compared on the same unique grid; use endpoint audits separately. Shape, spacing, mode counts, settings, case and split must match; no cross-resolution interpolation is currently implemented.

## API

~~~python
from cfdbenchmark.metrics import (
    snapshot_multiscale_statistics, population_multiscale_statistics,
    compare_multiscale_statistics,
)

# grid: a qualified PeriodicCartesianGrid, and both populations loaded on
# their explicitly selected grid.mesh_for(policy) with verified native order.
options = dict(fields=("rho", "rhou", "rhov", "rhow", "rhoE", "u", "v", "w"),
               num_k_bins=32, max_lag=16)
r = population_multiscale_statistics(reference, grid, policy=reference_policy, **options)
g = population_multiscale_statistics(generated, grid, policy=generated_policy, **options)
comparison = compare_multiscale_statistics(r, g)

first = r["per_sample"][0]["spectra"]["velocity_energy"]
budget = first["accounting"]
curve = comparison["curves"]["spatial/longitudinal_s4"]
~~~

For grids with fewer than 32 unique nodes per axis, reduce max_lag accordingly. For large production grids select an explicit lag range appropriate to the scientific question. The full complex FFT is O(N log N) per component and direct spatial shifts are O(N*max_lag); working arrays are O(N) for one mesh/realization plus small retained descriptors, not all snapshots. Actual peak memory and runtime at large HIT resolutions remain to be measured. No FFT-based correlation acceleration or GPU backend is claimed.

## Verification

Run the full test suite with python -m pytest -q. Manufactured analytical cases and isolated comparisons with legacy formulas are recorded in [traceability](TRACEABILITY.md). Direct full upstream execution, frozen real-artifact parity and production-scale performance remain distinct gates. Divergence/curl, Helmholtz fractions, spectral covariance, thermodynamic spectra and density-weighted spectra will be addressed in subsequent milestones.
