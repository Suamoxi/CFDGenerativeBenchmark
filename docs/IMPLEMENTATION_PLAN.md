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
| B2.2d | Integration into the benchmark | Lazy evaluation, qualified EOS metadata, population comparisons, reporting and regression |
| B3 | Compressible spatial diagnostics | Manufactured gradients and verified pressure–dilatation/dissipation |
| B4 | Qualified filters, SGS stress and interscale transfers | Audit dnstoles first; constant preservation, filtered-product and flux verification |
| B5 | Negative controls, reference uncertainty, coverage, conditional calibration | Controlled defect discrimination; independent reference sampling |
| B6 | Unstructured numerical backends | Mesh refinement, quadrature and gradient convergence across geometries |

**Current scope:** B0–B1, B2.1 and B2.2a–b implemented; user reports the complete B2.2b suite passed (235 tests expected). B2.2c adds standalone joint empirical distributions of co-located SI fields, volume/area and mass weighting, reference-only common bin calibration, complete tail probability accounting, equal-realization mixture covariance and joint/marginal histogram total variation. All 32 new tests passed in an isolated source check; a deterministic 100-sample-set regression against NumPy histogram2d confirms the full bin probability matrix and probability closure. New tested source and test files match staged Git blob hashes. The existing B1 runner, EOS preset and field kernels remain unchanged. Full-suite execution with the updated package in the supported environment is required (267 tests expected with optional dependencies). B2.2d integrated population evaluation, including qualified EOS reconstruction and existing Favre and joint diagnostics, remains next. No native solver validation, model assessment or campaign execution in this step. V0.1 retains independent native-reference alignment, same-artifact legacy numerical parity and production-scale resource qualification gates.

V0.1 requires B0 and B1, including real-artifact regression. V0.2 adds B2–B3; V0.3 adds B4–B5. V1.0 requires validated B6 support, not merely a mesh-agnostic interface.

Open qualification for B0.5: run examples/verify_adapters.py on representative frozen GraphAttention generation artifacts with matching split manifest, mesh/configuration/reference metadata, and native AVBP snapshots. The example now supports all three endpoint policies, requiring explicit source shape and periodic lengths for reduced artifacts. Compare several reference realizations before qualifying a real campaign. For B2 repeat native thermodynamic qualification on additional cases and independently validate sound speed/entropy where available; for B4 audit physical filters in dnstoles. For B5 determine snapshot frequency and decorrelation.
