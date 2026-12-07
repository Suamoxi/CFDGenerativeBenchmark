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
| B4 | Qualified filters, SGS stress and interscale transfers | Audit dnstoles first; constant preservation, filtered-product and flux verification |
| B5 | Negative controls, reference uncertainty, coverage, conditional calibration | Controlled defect discrimination; independent reference sampling |
| B6 | Unstructured numerical backends | Mesh refinement, quadrature and gradient convergence across geometries |

**Current scope:** B0–B2 integrated; user reports the complete B3.3 suite passed (449 tests expected). B3.4 implements opt-in integrated gradient, pressure–dilatation and molecular dissipation statistics on the qualified unique support. It shares the reference-only calibration and main field passes with B1/B2, reuses B2 EOS fields and one B3 gradient tensor per realization, and exports separate B3 population and per-realization descriptors. All 14 new gradient tests and 50 prior transport/dissipation tests passed in an isolated numerical tree; 100 manufactured pressure-dilatation checks confirm identical public and shared reduction results. Ten integration/CLI/report regressions are added but not executed locally; run the complete supported-environment regression (473 expected with optional dependencies). M49 transport is still unqualified, so its B3 preset deliberately leaves dissipation unavailable until an explicit transport declaration is supplied. No native solver qualification, model assessment or campaign execution occurred. B4 begins with a pinned audit of dnstoles after B3 verification. B2 report integrity, maximum individual Favre closure, native-reference parity and production-scale qualification remain open.

V0.1 requires B0 and B1, including real-artifact regression. V0.2 adds B2–B3; V0.3 adds B4–B5. V1.0 requires validated B6 support, not merely a mesh-agnostic interface.

Open qualification for B0.5: run examples/verify_adapters.py on representative frozen GraphAttention generation artifacts with matching split manifest, mesh/configuration/reference metadata, and native AVBP snapshots. The example now supports all three endpoint policies, requiring explicit source shape and periodic lengths for reduced artifacts. Compare several reference realizations before qualifying a real campaign. For B2 repeat native thermodynamic qualification on additional cases and independently validate sound speed/entropy where available; for B4 audit physical filters in dnstoles. For B5 determine snapshot frequency and decorrelation.
