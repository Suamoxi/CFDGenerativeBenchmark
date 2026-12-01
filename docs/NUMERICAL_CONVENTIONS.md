# Numerical conventions — B0

## Representation and support

Coordinates are in metres. Core field values are dimensional SI. Units are explicit canonical labels (not an automatic unit-conversion system). The conservative names rho, rhou, rhov, rhow, rhoE require respectively kg/m^3, kg/(m^2*s) for each momentum component, and J/m^3. They are scalar fields on node or cell support. Additional fields declare their SI unit and support explicitly. No EOS parameters, physical scales, periodicity, or regime values are inferred.

ML standardized tensors must be inverse-standardized and physically dimensionalized in an adapter. Record original representation, scales and transformations in provenance. B0.5 reads the current already inverse-standardized GraphAttention tensors and applies the explicit M3.3 physical scales only. See [input adapters](INPUT_ADAPTERS.md). A file containing only standardized tensors is rejected.

Mesh coordinates have shape [N,D], D=2 or 3. B0 accepts node-based data and homogeneous cell connectivity, with optional positive physical quadrature measures for node and cell support. Mixed elements and surface/face fields are not supported by this initial contract. In 3D, weights represent volume in m^3; in 2D, area in m^2. The caller must qualify weights, mesh topology and periodic identification; structural checks alone do not qualify a numerical discretization. Periodic lengths, when known, are a tuple with positive lengths for periodic axes and None for nonperiodic axes. A missing tuple means unknown periodicity.

Arrays are retained without copying large fields where possible. Frozen dataclasses prevent attribute reassignment, not in-place mutation of underlying arrays or mappings. Treat them as read-only after construction.

## Averaging

For an explicitly supplied physical quadrature measure w_i, integrate q as sum_i w_i q_i and compute the spatial mean as sum_i w_i q_i / sum_i w_i. The leading array dimension is the declared spatial support; trailing axes are components. Arithmetic averaging is justified only after verifying uniform physical weights. Missing weights are an error, not permission to assume them.

Favre mean is the weighted mean with weights w_i rho_i, requiring finite strictly positive scalar density with matching support and the canonical density unit. A population mean gives equal weight to each realization, not each node. A spatial PDF over multiple realizations should be a mixture of normalized physical measures with equal realization weight. Pooled node weighting is only equivalent when all realizations have equal uniform measures and equal node counts.

Use float64 reductions and reject nonfinite inputs to averaging kernels. The data contract deliberately preserves nonfinite state values, so future admissibility diagnostics can report them. Never silently omit them from a population denominator. Missing/invalid diagnostics must report explicit status and counts at the evaluation layer.

## Statistical diagnostics (B1.3)

Physical measures are normalized per realization, then each available realization receives equal weight. Marginal moments use population variance (ddof=0), standardized central skewness and non-excess kurtosis; constant fields have undefined skewness/kurtosis. Weighted quantiles use the inverse empirical CDF, not the legacy interpolated NumPy quantiles. Histograms use explicit common SI bin edges, retain tail probability and do not renormalize the interior. Covariance uses one complete co-located vector sample per realization. Report within/between/pooled variance and covariance separately. No invalid point is dropped; unavailable realizations and subset comparisons are explicitly identified. Exact weighted empirical W1 is evaluated on supplied samples; large spatial population W1 can use a fixed number of midpoint empirical quantiles per realization, with approximation explicitly labeled. See [statistical diagnostics](STATISTICAL_DIAGNOSTICS.md).

## Conservative diagnostics (B1.2)

Use the complete co-located five-field SI conservative state. Retain the legacy M47 stored-count fractions and provide physical-measure fractions with explicit denominators. Finite negative raw densities and energies remain in algebraic conserved integrals; nonfinite or undefined derived fields invalidate their own full-domain integrals. Do not mask invalid nodes to report a partial integral as a full-domain integral. For an endpoint-inclusive mesh report both native and retained analysis views with the endpoint audit; reduced artifacts have no independently observed duplicate planes. See [conservative diagnostics](CONSERVATIVE_DIAGNOSTICS.md) for precise support and missing-data rules.

## Cartesian and spectral backends (B1)

B1.1 qualifies complete endpoint-inclusive 3-D uniform Cartesian hex tilings against explicit source shape and physical periodic box lengths. See [Cartesian operators](CARTESIAN_OPERATORS.md). Native volume weights are cell-incidence weights; the unique periodic measure is uniform. drop_max retains the open cell topology but full periodic nodal weights, and deliberately has no cell quadrature. Use the periodic quotient if full periodic cell support is required. Qualify uniform Cartesian spacing, coordinate mapping, periodic duplicate endpoints, and physical lengths before using FFT or periodic differences. Duplicate endpoint mismatch is a separate observable; excluding duplicate planes must not hide a violation. Keep zero modes, spherical cutoffs, out-of-sphere contributions and ambiguous even-grid Nyquist planes explicit. Preserve exact legacy spectral support for parity, then introduce distinct new metric identifiers. Use rad/m for physical angular wavenumber. Never interpret a spectrum as a density-weighted kinetic-energy spectrum unless the transformed field and normalization establish this.

B1.4 uses an orthonormal forward FFT divided by sqrt(N) in the quadratic spectrum, equivalently Fourier coefficients normalized by N. Scalar shell density integrates to retained mean-square fluctuation; legacy velocity shell density integrates to retained specific Reynolds energy. The spherical cutoff is min(pi/dx_i); report the zero mode and all out-of-sphere energy separately, and even-grid Nyquist-plane union energy as an overlapping diagnostic. Empty spectral bins are kept in the budget with zero power and mode count zero, but excluded from statistical curve comparisons. Velocity correlations and increments use positive axis-aligned periodic shifts on a cubic grid with equal spacing; zero denominators are unavailable, not zero. No arbitrary-mesh spectral interpolation or all-direction pair averaging is implicit. See [multiscale diagnostics](MULTISCALE_DIAGNOSTICS.md).

## Verification

Separate analytical verification, numerical regression to a pinned source, and physical discrimination. Set tolerances per operator and numerical precision. B1.1 qualifies uniform Cartesian volume quadrature; B1.4 implements FFT spectra and axis-aligned velocity spatial statistics on that qualified geometry. Gradients, Helmholtz decomposition, filters, general-mesh volumes and EOS remain subsequent milestones.
