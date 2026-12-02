# Scientific specification — B0

## Objective and tracks

Evaluate generated CFD fields against qualified reference populations, independently of generator architecture. The initial track A is unconditional generation at fixed regime and mesh. Track B conditions on physical regime and mesh; track C conditions on coarse fields for stochastic super-resolution and SGS modelling. B and C are planned, not implemented.

Use a profile of observables, not a universal scalar score. For each observable record definition, units, required fields/operators, support, averaging convention, numerical validity domain and comparison method. Report per-regime metrics and counts of invalid/unavailable samples.

## Physical state

The initial nonreacting state consists of density rho, momentum densities rhou/rhov/rhow and total energy density rhoE, in SI. Velocity is momentum divided by density. Internal energy density is rhoE - |rho u|^2/(2 rho). An explicit EOS and its parameters are required to reconstruct pressure, temperature and sound speed. B2.1 implements both a constant-caloric ideal gas with explicit gamma, gas constant R and energy datum e0 such that e=e0+cv*T, and a fixed-composition tabulated ideal gas with a strictly monotone piecewise-linear internal energy law and explicit gas constant. This backend is not an assumption about all AVBP cases. Relative entropy requires an explicit reference temperature and density. Thermodynamic admissibility tests e-e0, p, T and sound speed rather than treating raw e>0 as universally necessary. The B1 conservative positivity convention remains unchanged and is not sufficient or necessary for thermodynamic admissibility with an arbitrary energy datum.

Additional named fields are permitted. Partial states are representable; each diagnostic declares its own prerequisites. Invalid physical states must remain observable. Structural errors (inconsistent support, units, geometry) are rejected.

## Evaluation hierarchy

| Level | Observables | Scientific conventions |
| --- | --- | --- |
| 0 | Finite/positive density, internal energy, pressure and temperature; global integrals; boundary consistency | Report invalid stored points separately from weighted invalid measure; no clipping or arbitrary global-integral matching. |
| 1 | Means, variances, moments, marginal and joint PDFs, Wasserstein distances, Favre TKE | Distinguish spatial from realization variability; use common reference normalization and tails. |
| 2 | Spectra, correlations, structure functions, flatness | Document physical distances, mean removal, spectral support, bins, units and resolution. |
| 3 | Divergence, vorticity, Helmholtz fractions, spectral covariance, pressure–dilatation, dissipation | Specify derivative operator and boundary handling; do not interpret a velocity Helmholtz fraction as a density-weighted kinetic-energy fraction. |
| 4 | Favre-filtered SGS stress, deformation work, baropycnal work, filtered pressure–dilatation | Specify filter kernel, width, boundary handling, commutation assumptions and resolved scale. |
| 5 | Population fidelity, coverage, diversity, training memorization, conditional consistency, reference uncertainty | Unpaired ensembles by default; distinguish training references from held-out references and use independent trajectories or decorrelated blocks. |

## Energy conventions

Reynolds velocity fluctuation energy (legacy): k_R = <|u - <u>|^2>/2, in m^2/s^2.

Favre mean velocity: u_tilde = <rho u>/<rho>. Favre TKE: k_F = <rho |u - u_tilde|^2>/(2 <rho>), in m^2/s^2.

B2.2a computes the full domain Favre covariance C_F=<rho u'' u''^T>/<rho> and k_F=tr(C_F)/2 directly using positive mass weights, independent of EOS or rhoE. It also reports Reynolds and Favre component moments, turbulent mass flux <rho' u'>=<rho>(u_tilde-<u>) and the direct total, bulk and fluctuating kinetic energies. This is domain averaging, not a local Favre filter or SGS stress. See [Favre statistics](FAVRE_STATISTICS.md).

Total kinetic energy per volume: K = <rho |u|^2>/2, in J/m^3. B2.2b implements the volumetric density-weighted turbulent spectrum of sqrt(rho)(u-u_tilde) on the qualified unique periodic Cartesian grid. The complete Fourier-energy sum equals <rho> k_F, including the possibly nonzero transformed-field zero mode and out-of-sphere energy. The shell density integrates only over retained spherical support. Never recenter the transformed field; a vanishing mass-weighted velocity fluctuation mean does not imply a vanishing volume mean of sqrt(rho)(u-u_tilde). Preserve legacy velocity spectra under separate identifiers. See [Favre spectra](FAVRE_SPECTRA.md).

## Transfers (planned)

For a qualified filter F_l, use bar(q)=F_l(q), tilde(u_i)=bar(rho u_i)/bar(rho).
SGS stress tau_ij=bar(rho u_i u_j)-bar(rho) tilde(u_i) tilde(u_j).
Deformation work Pi=-tau_ij partial_j tilde(u_i).
Baropycnal work Lambda=(partial_j bar(p)/bar(rho)) [bar(rho u_j)-bar(rho) bar(u_j)].
Resolved pressure–dilatation P=bar(p) div(bar(u)). All three rates have units W/m^3. Positive Pi+Lambda denotes net forward interscale kinetic-energy transfer; positive P is a resolved kinetic-energy source (internal-energy sink) with this sign convention. P is conversion, not interscale transfer. Do not assert a complete filtered balance without checking commutation, viscous, forcing and transport terms.

## Comparison protocol

For scalar observables and distributions, report physical errors and reference-normalized errors (with explicit denominators and undefined zero denominators), curve discrepancies on common support, and reference-to-reference uncertainty at matched ensemble sizes. Do not pair independently generated snapshots with arbitrary reference snapshots. Negative controls include spectrum-matched Gaussian and phase-randomized fields, channel shuffling, smoothing, and duplicated training samples. Check their admissibility separately.

B0 provides data contracts and input adapters. B1.1 qualifies periodic Cartesian geometry and volume weights. B1.2 implements the conservative subset of level 0 (finite states, density/internal-energy checks, global integrals and duplicate endpoint audit); EOS-dependent admissibility remains B2. See [conservative diagnostics](CONSERVATIVE_DIAGNOSTICS.md). B1.3 implements the marginal statistics and covariance subset of level 1, equal-realization population mixtures and unpaired scalar comparisons. The full spatial population Wasserstein distance is approximated only when explicitly requested; exact weighted empirical W1 remains available for supplied arrays. See [statistical diagnostics](STATISTICAL_DIAGNOSTICS.md). B1.4 implements the level-2 periodic Cartesian subset: scalar and Reynolds velocity spectra with complete mode accounting, velocity correlations, signed and absolute longitudinal structure functions, vector S2 and flatness. See [multiscale diagnostics](MULTISCALE_DIAGNOSTICS.md). B1.5 implements the velocity-based subset of level 3: periodic centered divergence and curl, enstrophy, boundary-depth localization and wrap increments, Helmholtz energy budgets and Fourier covariance. Three explicit Fourier supports are retained; only the support excluding even-grid Nyquist planes is qualified for a real inverse projection. See [compressibility diagnostics](COMPRESSIBILITY_DIAGNOSTICS.md). B1.6 integrates these diagnostics in a single offline periodic HIT execution, with unpaired population comparisons and held-out descriptor fidelity/coverage/leave-one-out distances. This nearest-reference diagnostic is not training memorization detection or independent reference uncertainty calibration. See [integrated benchmark](INTEGRATED_BENCHMARK.md). B1.7 replaces the single pooled nearest-reference descriptor distance with three independent physical groups (conservation, fluctuations, compressibility); normalization uses explicit case scales or a reference-only characteristic floor. It also reports domain zero modes, algebraic bulk/fluctuation kinetic energies and whole-shell spectral band comparisons. These complement, rather than replace, the existing dimensional observables. The grouping and floors are reporting conventions, not calibrated acceptance tolerances. See [benchmark refinement](BENCHMARK_REFINEMENT.md). B2.1 adds explicit EOS-derived scalar fields, datum-aware admissibility and independent native pressure/temperature alignment. The tabulated backend adds interval-specific cv, cp and gamma, rejects extrapolation, and can configure a hash-pinned AVBP single-species molar sensible-enthalpy database. Relative entropy is integrated from cv(T)/T; it is not asserted to reproduce AVBP's native entropy table. See [thermodynamic reconstruction](THERMODYNAMIC_RECONSTRUCTION.md). B2.2a adds the standalone direct Favre velocity report and independently evaluated kinetic-energy closure. B2.2b adds standalone density-weighted Favre spectra with full Fourier accounting. B2.2c adds pairwise empirical joint distributions (default density–pressure, density–temperature and pressure–temperature) for explicitly supplied SI fields under spatial and mass measures. It reports covariance, correlations and complete finite-bin plus tail probability matrices, comparing equal-realization mixtures by discrete joint and marginal total variation without model/reference snapshot pairing. See [joint statistics](JOINT_STATISTICS.md). Existing B1 campaign execution is unchanged; B2.2d will integrate the new diagnostics. Thermodynamic spatial couplings and other evaluation levels remain planned.
