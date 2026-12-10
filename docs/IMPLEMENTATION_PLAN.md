# Implementation plan

| Milestone | Scope | Gate |
| --- | --- | --- |
| B0.1–B0.2 | Minimal NumPy package; scientific and numerical contracts | Review specification and package installation |
| B0.3–B0.4 | Mesh, Case, Snapshot, Population; integration and averaging; manufactured tests | Run tests for support, units, invalid-state representation, explicit weights and lazy loading |
| B0.5 | GraphAttention and AVBP adapters | Same physical field gives equivalent canonical data through both paths; verify reference scales and provenance |
| B1.1 | Cartesian mapping, periodic endpoints, mesh integration | Permutation invariance and periodic/native quadrature parity |
| B1.2–B1.3 | Legacy admissibility, global integrals, PDFs, moments, Wasserstein | Analytical checks and regression against pinned kernels |
| B1.4–B1.5 | Spectra, structure functions, divergence/curl, Helmholtz and Fourier covariance | Manufactured waves, energy closure and documented spectral support |
| B1.6 | Nearest-reference, population comparison, reporting | Frozen M49/M50 artifact execution without loading model checkpoints |
| B1.7 | Physically scaled descriptor groups, explicit zero modes and energy separation, integrated spectral bands, report replay | Manufactured group/band tests; preservation of prior physical diagnostics; full integrated regression and same-artifact legacy parity |
| B2.1 | Explicit constant-caloric and tabulated ideal-gas EOS, derived fields and native pressure/temperature/composition checks | Manufactured thermodynamic states and qualification against actual solver metadata/native fields |
| B2.2a | Domain Favre velocity moments, covariance, direct TKE and kinetic-energy decomposition | Analytical weighted moments, constant-density and Galilean invariance, direct energy closure |
| B2.2b | Density-weighted fluctuation spectra | Parseval closure including zero mode and all excluded Fourier support |
| B2.2c | Thermodynamic joint statistics | Common-support probability mass, explicit tails and population comparisons |
| B2.2d (spectral layout) | Shared automatic spectral binning and explicit override | Common shell geometry, zero-mode/Parseval invariance and integrated regression |
| B2.2d (population integration) | Integration into the benchmark | Lazy evaluation, qualified EOS metadata, population comparisons, reporting and regression |
| B3.1 | Full periodic velocity-gradient tensor and strain-rate algebra | All nine derivative components, second-order convergence, B1 divergence/curl parity and periodic integral identities |
| B3.2 | Pressure–dilatation | Manufactured pressure/velocity coupling, signed kinetic/internal-energy conversion and support validity |
| B3.3 | Viscous dissipation with explicit transport law | Manufactured shear/rotation/dilatation, transport qualification and nonnegative constitutive dissipation |
| B3.4 | Compressible gradient statistics and integrated population evaluation | Dimensional statistics, comparison availability, shared field evaluation and reporting |
| B4.1 | Audit dnstoles and qualify positive same-grid periodic filters | Explicit physical width, kernel parity, constant/bound/mean preservation and derivative commutation |
| B4.2 | Filtered conservative moments and Favre stress | Direct filtered moments, PSD and kinetic-energy partition; distinguish filtered pressure from EOS of filtered state |
| B4.3 | Deformation work, baropycnal work and filtered pressure conversion | Signed transfer and trace/deviatoric split, Galilean invariance, pressure coupling and derivative convention |
| B4.4 | Multiscale population evaluation and reporting | Common reference calibration, explicit filter widths, independent availability and resource checks |
| B4.5a | Exact nested dual-volume restriction, parent-constant SR residual, full Euler-flux correction | Derived shifted aggregate geometry, integral and right-inverse identities, Favre stress and flux telescoping, explicit fine/coarse EOS |
| B4.5b | Target-matched nonnested positive restriction and operator qualification | Direct periodic dual-volume overlap for actual target coordinates; separate explicit filtering from restriction; no assumed nesting/right inverse |
| B4.5c.1 | Operator-matched SGS and Euler-flux population statistics | Common positive operator, reference-only calibration, dimensional descriptors, explicit availability and lazy loading |
| B4.5c.2a | Hierarchical array and scale-band diagnostics | Qualified nested telescoping, independent positive composition, signed direct/composed operator defects, explicit EOS |
| B4.5c.2b | Qualified hierarchy snapshots and population evaluation | State-dependent EOS availability, common operator hierarchy, reference-only calibration and dimensional comparisons |
| B4.5c.3a | Explicit paired coarse-conditioned SR consistency | Qualified target geometry and explicit condition identities; nested residual orthogonality and independent admissibility; draw/condition availability |
| B4.5c.3b | Signed projection controls and campaign/report integration | Separate signed residual controls from positive covariance operators; explicit campaign configurations and reproducible reports |
| B5 | Negative controls, reference uncertainty, coverage, conditional calibration | Controlled defect discrimination; independent reference sampling |
| B6 | Unstructured numerical backends | Mesh refinement, quadrature and gradient convergence across geometries |

**Current scope:** B0–B3 and B4.1–B4.4 integrated; user reports the B4.5c.2b cluster regression passed (805 expected with optional dependencies; exact count not supplied). B4.5c.3a adds explicit paired conservative SR consistency, nested orthogonal residual/leakage partition, independent fine/restricted/condition B2 EOS audits, and per-draw/equal-condition population summaries. The 40 new tests and 30 previous hierarchy integration tests passed in an isolated tree (70 total), with actual contracts, Cartesian qualification, both restriction families, hierarchy, EOS and caloric table source hash-matched; some helper dependencies and previous fixtures are reproduced. Full supported regression expected 845 tests. B4.5c.3b signed projection controls and campaign/report integration remain. No automatic conditioning provenance inference, native LES equivalence, real-artifact evaluation, upstream runtime parity, or production performance qualification. Earlier B2 integrity, per-realization Favre closure, native solver qualification, reference parity and resource gates remain open.

V0.1 requires B0 and B1, including real-artifact regression. V0.2 adds B2–B3; V0.3 adds B4–B5. V1.0 requires validated B6 support, not merely a mesh-agnostic interface.

Open qualification for B0.5: run examples/verify_adapters.py on representative frozen GraphAttention generation artifacts with matching split manifest, mesh/configuration/reference metadata, and native AVBP snapshots. The example now supports all three endpoint policies, requiring explicit source shape and periodic lengths for reduced artifacts. Compare several reference realizations before qualifying a real campaign. For B2 repeat native thermodynamic qualification on additional cases and independently validate sound speed/entropy where available; for B4 audit physical filters in dnstoles. For B5 determine snapshot frequency and decorrelation.
