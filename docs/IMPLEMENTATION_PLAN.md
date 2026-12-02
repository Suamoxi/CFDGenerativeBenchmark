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
| B2.2 | Favre energy, density-weighted spectra, thermodynamic joint statistics and integration into the benchmark | Density-weighted energy closure, population comparisons and thermodynamic qualification |
| B3 | Compressible spatial diagnostics | Manufactured gradients and verified pressure–dilatation/dissipation |
| B4 | Qualified filters, SGS stress and interscale transfers | Audit dnstoles first; constant preservation, filtered-product and flux verification |
| B5 | Negative controls, reference uncertainty, coverage, conditional calibration | Controlled defect discrimination; independent reference sampling |
| B6 | Unstructured numerical backends | Mesh refinement, quadrature and gradient convergence across geometries |

**Current scope:** B0 and B1.1–B1.7 implemented; user reports the complete 152-test B1 suite passed on their side. B2.1 implements both explicit constant-caloric and tabulated ideal-gas EOS and native alignment. The new tabulated case configuration pins the actual HIT_LES_FORCED species database hash and the user-reported native p/T verification on solut_hit_00010510.h5. The 23 existing and 18 new thermodynamic tests passed in an isolated source check. The recovered actual species database also passed a 100,000-state manufactured forward/inverse test across its temperature table. The tested implementation, CLI, test and config files match staged Git blob hashes. Full-suite execution with the updated package in the supported environment is required (193 tests expected with optional dependencies); run the committed native qualification script on the actual snapshot. Sound speed, entropy and wider temperature range remain independently unqualified. Existing B1 runner and M49 configuration remain unchanged. B2.2 Favre energy, joint statistics and integration are next. V0.1 retains independent native-reference alignment, same-artifact legacy numerical parity and production-scale resource qualification gates; model/architecture comparison is not required.

V0.1 requires B0 and B1, including real-artifact regression. V0.2 adds B2–B3; V0.3 adds B4–B5. V1.0 requires validated B6 support, not merely a mesh-agnostic interface.

Open qualification for B0.5: run examples/verify_adapters.py on representative frozen GraphAttention generation artifacts with matching split manifest, mesh/configuration/reference metadata, and native AVBP snapshots. The example now supports all three endpoint policies, requiring explicit source shape and periodic lengths for reduced artifacts. Compare several reference realizations before qualifying a real campaign. For B2 repeat native thermodynamic qualification on additional cases and independently validate sound speed/entropy where available; for B4 audit physical filters in dnstoles. For B5 determine snapshot frequency and decorrelation.
