# B2.2b — Density-weighted Favre fluctuation spectra

## Definition and physical support

This standalone diagnostic uses finite SI density rho>0 and velocity u on an equally weighted, unique, uniform three-dimensional periodic Cartesian grid. It requires no total energy or EOS. On N unique nodes,

    rho_bar = sum(rho)/N
    u_tilde = sum(rho*u)/sum(rho)
    u'' = u-u_tilde
    q = sqrt(rho)*u''
    qhat(k) = (1/N)*sum_x q(x)*exp(-i k.x).

The physical and Fourier quadratic means are

    K_F = rho_bar*k_F = mean(|q|^2)/2
        = sum_k |qhat(k)|^2/2,

where k_F is the mass-specific Favre TKE computed directly from half the trace of the mass-weighted covariance, in m^2/s^2. K_F is the volumetric fluctuation energy in J/m^3, not total kinetic energy including the bulk motion. The transformed field q has units kg^(1/2)/(m^(1/2)*s). A mass-specific energy spectrum can be obtained by dividing the volumetric spectrum and all associated energy terms by rho_bar; the stored spectrum remains volumetric.

The implementation reuses the B1.3 weighted_covariance kernel and B1.4 vector-energy FFT, with subtract_mean=False. Since mean(rho*u'')=0 does not imply mean(sqrt(rho)*u'')=0, the zero mode of q must not be removed. It is not the zero mode of the unweighted velocity or momentum, and does not indicate a residual bulk velocity by itself. In the constant-density limit the spectrum equals rho times the original Reynolds velocity energy spectrum (up to roundoff). A spatially constant velocity produces exactly zero fluctuation energy.

## Shells and complete accounting

Use the existing B1.4 angular-wavenumber bins in rad/m, with spherical cutoff min(pi/dx_i). Shell powers are sums of volumetric mode energies (J/m^3); shell density is shell power divided by shell width (J/m^2, radian dimensionless). Retained shell density integrates to the energy of the nonzero modes inside the spherical support, not to the total fluctuation energy in general.

The accounting section records the following in J/m^3:

- physical_quadratic_mean = mean(|q|^2)/2;
- zero_mode = |mean(q)|^2/2;
- retained = sum of the nonzero modes inside the inscribed Nyquist sphere;
- outside_sphere = sum of the remaining nonzero modes;
- fourier_total = zero_mode+retained+outside_sphere;
- nyquist_plane_union = energy on the union of all even-grid Nyquist planes, an overlapping diagnostic rather than an additive contribution;
- parseval_error = fourier_total-physical_quadratic_mean.

The separate direct_fluctuation_energy_J_m3 is rho_bar*k_F from the weighted covariance, and favre_closure_error_J_m3 is fourier_total minus that value. relative_favre_closure_error divides this signed residual by the direct energy when positive; a zero-energy state has an undefined relative residual. These are arithmetic checks, not model acceptance tolerances. Empty spectral bins have zero power and zero mode count, not an observed zero-energy shell.

This construction does not decompose the density-weighted field into solenoidal and dilatational velocities; the B1 velocity Helmholtz diagnostic retains its own physical meaning. No claim is made about SGS fluxes or spectral transport.

## API and availability

~~~python
from cfdbenchmark.metrics import favre_energy_spectrum, snapshot_favre_energy_spectrum

# The caller qualifies the unique, uniform, periodic array geometry.
result = favre_energy_spectrum(rho, velocity, spacing, num_k_bins=32)

# Or use an existing B1.1 qualified grid and a canonical SI snapshot.
result = snapshot_favre_energy_spectrum(
    snapshot, grid, policy="periodic_quotient", num_k_bins=32
)
~~~

The array API takes density [nx,ny,nz], velocity [nx,ny,nz,3] and spacing in metres; it raises ValueError for invalid numerical inputs/settings. The snapshot API accepts B1.1 keep, drop_max and periodic_quotient endpoint policies and uses the same qualified geometry/order and nodal weights as B1.4. Velocity is reconstructed from density and the three momentum densities, not auxiliary stored velocity. For keep, every present raw conservative dependency has a separate duplicate-endpoint audit, including if the spectral calculation is unavailable. The spectrum itself uses the retained unique view; duplicate defects are not repaired. Reduced views have no independent endpoint observations. Wrong mesh, policy and bin settings are structural errors; invalid fields or nonrepresentable spectral results yield status=unavailable with a reason. No point is silently omitted and no density or energy is clipped.

Successful output protocol is favre_energy_spectrum_si_v1, with field_definition, field_unit, energy_unit, density_unit, shape, spacing_m, mean_density_kg_m3, favre_mean_velocity_m_per_s, favre_tke_m2_s2, direct_fluctuation_energy_J_m3, favre_closure_error_J_m3, relative_favre_closure_error, the standard B1.4 shell coordinates, counts, powers, density, transformed field mean and accounting. Snapshot results additionally carry identity, status, endpoint policy and endpoint audit.

The physical FFT and Reynolds-spectrum definitions are unchanged. B2.2d spectral-layout preparation adds num_k_bins="auto" to all spectral entrypoints and makes it the integrated B1 runner/preset default; standalone defaults remain 32. The Favre spectrum uses the same shell resolver, including its nonzero shell support and separately accounted zero mode. The full B2 population integration remains pending. B2.2c now implements standalone thermodynamic joint statistics; see [joint statistics](JOINT_STATISTICS.md). The integrated population workflow remains reserved for B2.2d.

## Numerical verification

The 26 focused manufactured tests verify a nonzero transformed-field zero mode, uniform-density Reynolds equivalence, complete spherical and out-of-sphere budgets, overlapping Nyquist-plane accounting, odd/even rectangular grids, independent FFT shell estimates, Galilean invariance, density scaling, constant velocity, invalid numerical inputs, mesh qualification, all endpoint policies and permutation invariance. The tests reuse the existing Cartesian fixture. Together with the 16 Favre and 41 thermodynamic tests, 83 tests pass in an isolated verification tree. An independent 100-field regression against direct quadrature and forward-normalized FFT gives maximum relative discrepancy of 1.25e-15 against B2.2a fluctuation energy. See TRACEABILITY.md for verification scope. Run the full supported-environment suite (235 tests expected with optional dependencies). These are manufactured numerical checks, not model assessment or production performance measurements.

## Population integration

B2.2d reuses the already resolved shell geometry and reports the Favre spectrum separately as `spectrum/favre_energy` in J/m^2. The complete energy accounting and independent closure against B2.2a remain in J/m^3. Whole-shell band integrals include only nonzero modes. The B2 population summary and curve comparisons include ensemble means, empirical quantiles and available counts. See [integrated B2](INTEGRATED_B2.md).
