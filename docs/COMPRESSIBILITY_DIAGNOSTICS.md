# B1.5 — Compressibility and Fourier covariance

## Scope

Protocol periodic_compressibility_si_v1. Evaluate the velocity reconstructed from finite, positive density and three finite co-located momentum fields in SI on a B1.1 qualified uniform rectangular periodic Cartesian grid. No EOS is needed; a missing or invalid total-energy field does not itself prevent velocity diagnostics. This is not a thermodynamic admissibility certificate. For keep-policy fields, audit the raw stored rho and momentum endpoint pairs before selecting the retained analysis view. A retained-grid diagnostic can be valid even when stored endpoints disagree; always inspect the endpoint audit and B1.2 stored diagnostics. Reduced endpoint policies have no independently observed duplicate planes. No source field is modified.

The low-level array functions take unique Cartesian-order velocity [Nx,Ny,Nz,3] in m/s and physical spacing (dx,dy,dz) in metres. They assume the grid/order has already been qualified. The snapshot wrapper verifies mesh ordering, lengths and nodal weights against the qualified grid. All operations are NumPy CPU FP64. Differential and wrap diagnostics require at least three unique points along each axis; Fourier diagnostics support at least two.

## Local gradients and periodic boundaries

Use the second-order centered periodic difference of each velocity component along each coordinate axis. Its Fourier symbol is i sin(k_j h_j)/h_j, unlike the continuous derivative i k_j. Return divergence and curl fields in s^-1 from periodic_divcurl; do not identify their RMS ratio with a longitudinal velocity-energy fraction. divcurl_statistics reports mean divergence, RMS divergence, RMS vorticity (vector magnitude), enstrophy = half the mean squared vorticity, divergence-to-vorticity RMS ratio, and divergence gradient fraction = mean(div^2)/(mean(div^2)+mean(|curl|^2)). Zero denominators are unavailable.

Each specified trim t excludes t layers at each face from the reduction, without changing the stencil. Default trims=(0,) covers the entire periodic domain. A trim >= 1 ensures that the retained centered stencils do not cross a wrap seam. Optional core_trim labels disjoint layers d=min(i,nx-1-i,j,ny-1-j,k,nz-1-k), d=0,...,core_trim-1, and the core d>=core_trim. Report point/volume fractions, mean squared gradients, each layer's contribution to the total squared gradient, and divergence enrichment (fraction of total squared divergence divided by voxel fraction). These layers are index-based, not physical wall distances; a periodic seam is not a physical boundary.

velocity_wrap_statistics compares the actual one-cell last-unique-to-first-unique increment RMS with ordinary interior increments and face-adjacent interior increments. Vector RMS is over components and points, with an additional normal-component report. Nonzero wrap increments are not necessarily defects. Duplicate stored endpoint pairs should instead coincide; these are audited separately. No independent full native velocity-face RMS is currently reconstructed.

## Helmholtz energy accounting

Let a(k) be the Fourier coefficient normalized by N (equivalently the orthonormal transform divided by sqrt(N)), after componentwise spatial mean removal. At each nonzero k, set n=k/|k|, a_d=n(n dot a), a_s=a-a_d. Energies per mode are E=|a|^2/2, L=|n dot a|^2/2, T=E-L. The subtraction is bounded below by zero only for numerical roundoff; an appreciably negative value raises an error. For each support report total, dilatational, solenoidal, mode count, fraction L/E, and the energy-closure residual. Units m^2/s^2.

| Support identifier | Inclusion | Interpretation |
| --- | --- | --- |
| all_nonzero_raw | all nonzero signed FFT modes | Legacy M47 full-grid algebraic projection |
| nyquist_sphere_raw | 0 < |k| <= min(pi/h_i) | Legacy M47 radial spectral/covariance support |
| hermitian_safe_nonzero | all nonzero modes outside the union of even-grid Nyquist planes | M49 real-inverse-compatible retained energy |

The supports are not additive or interchangeable. In particular, the safe support can retain modes outside the sphere; the raw sphere can include Nyquist-plane modes. The full physical Reynolds energy equals Fourier total within numerical precision. Report zero-mode energy, energy outside the sphere, and energy on the union of Nyquist planes separately. The excluded Nyquist energy overlaps the outside-sphere budget and must not be added as another disjoint term.

For even grid sizes, signed FFT Nyquist components need not reverse sign under conjugation. A raw mixed-mode projection can violate Hermitian symmetry. The conservative M49 inverse convention removes every plane with a Nyquist component and the zero mode; the remaining projected fields have real inverse transforms. helmholtz_decomposition returns real solenoidal, dilatational and retained velocity arrays, along with their budget and original/excluded energies. This is a filtered diagnostic view, not a correction or model inference procedure. Some individual Nyquist modes can admit real projections under other conventions. The chosen exclusion policy guarantees compatibility without asserting that all Nyquist energy is intrinsically spurious.

The energies are unweighted velocity fluctuation energies, not density-weighted or Favre kinetic energy. Pressure-dilatation, acoustic-mode identification, and compressible kinetic-energy transfer require additional physics.

## Fourier covariance

The spherical spectrum uses B1.4 radial bins, normalized as density per angular wavenumber in rad/m. At each mode L = D+C, with

- D = 0.5 sum_i n_i^2 |a_i|^2.
- C = sum_{i<j} n_i n_j Re(a_i conjugate(a_j)).

Report component energy spectra, total/longitudinal/transverse spectra, signed cross contributions xy/xz/yz, their sum, the diagonal contribution, the half-normalized ordinary cospectra Re(a_i conjugate(a_j))/2, and the closure residual. The cross terms retain their sign. The cancellation diagnostic -C/D is evaluated on summed shell or support energies, when D>0; it equals 1 for perfectly transverse modes with nonzero diagonal longitudinal energy, but is undefined when D=0 and is not constrained to [0,1]. It must be interpreted alongside L/E and the actual energies. A matching component spectrum does not guarantee a matching vector coupling.

Retain the M47.7 disjoint angular sectors based on sorted absolute components (a<=b<=c) of the unit wave vector: axis_like when c>=0.9; otherwise face_diagonal_like when b>=0.6 and a<=0.35; otherwise body_diagonal_like when a>=0.4; other for the remainder. For each sector and shell report counts, total and longitudinal spectral densities, and L/E. These heuristic sectors are not equal-solid-angle bins or a complete test of isotropy. Empty bins are kept with count zero and zero power; ratios with zero energy are null, not zero.

## API

~~~python
from cfdbenchmark.metrics import snapshot_compressibility_statistics
from cfdbenchmark.operators import periodic_divcurl

# grid is qualified, snapshot uses its explicit saved-artifact policy.
# Example trims for a 32^3 unique grid; smaller grids need smaller trims.
report = snapshot_compressibility_statistics(
    snapshot, grid, policy=policy,
    trims=(0, 2, 4, 8), core_trim=4, num_k_bins=32,
)
gradient = report["divcurl"]
spectral = report["helmholtz_covariance"]
if gradient["status"] == "ok":
    chi = gradient["trims"]["0"]["divergence_to_vorticity_rms"]
if spectral["status"] == "ok":
    fraction = spectral["budgets"]["hermitian_safe_nonzero"]["dilatational_fraction"]
~~~

For per-realization arrays call helmholtz_decomposition(velocity, spacing) or periodic_divcurl(velocity, spacing) directly. The snapshot report contains small scalar/curve descriptors, not full projected fields. Each diagnostic has an independent status and an unavailable reason where needed. Integrating per-sample reports, explicit available counts, reference calibration and unpaired comparisons is B1.6. Use the same support and numerical conventions across populations.

## Verification and limitations

Run python -m pytest -q. Manufactured plane-wave, convergence, spectral closure, boundary and permutation tests and isolated legacy-formula comparisons are recorded in [traceability](TRACEABILITY.md). The full complex FFT, covariance and directional sector arrays have O(N) working memory with significant constants, and production-scale performance has not yet been measured. No general-mesh differential operator, EOS-dependent diagnostics, SGS transfer, Hann window or oracle rescaling is implemented here.
