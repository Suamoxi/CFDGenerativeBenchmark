# Implementation plan

| Milestone | Scope | Gate |
| --- | --- | --- |
| B0.1–B0.2 | Minimal NumPy package; scientific and numerical contracts | Review specification and package installation |
| B0.3–B0.4 | Mesh, Case, Snapshot, Population; integration and averaging; manufactured tests | Run tests for support, units, invalid-state representation, explicit weights and lazy loading |
| B0.5 | GraphAttention and AVBP adapters | Same physical field gives equivalent canonical data through both paths; verify reference scales and provenance |
| B1.1 | Cartesian mapping, periodic endpoints, mesh integration | Permutation invariance and periodic/native quadrature parity |
| B1.2–B1.3 | Legacy admissibility, global integrals, PDFs, moments, Wasserstein | Analytical checks and regression against pinned kernels |
| B1.4–B1.5 | Spectra, structure functions, divergence/curl, Helmholtz and Fourier covariance | Manufactured waves, energy closure and documented spectral support |
| B1.6 | Nearest-reference, population comparison, reporting | Frozen M49/M50 artifact parity without loading model checkpoints |
| B2 | EOS, thermodynamic fields, Favre energy and joint statistics | Analytical thermodynamic states and density-weighted energy closure |
| B3 | Compressible spatial diagnostics | Manufactured gradients and verified pressure–dilatation/dissipation |
| B4 | Qualified filters, SGS stress and interscale transfers | Audit dnstoles first; constant preservation, filtered-product and flux verification |
| B5 | Negative controls, reference uncertainty, coverage, conditional calibration | Controlled defect discrimination; independent reference sampling |
| B6 | Unstructured numerical backends | Mesh refinement, quadrature and gradient convergence across geometries |

**Current scope:** B0.1–B0.5 and B1.1 implemented. All 49 tests passed in a Python 3.13.5 source-tree check (33 previous + 16 Cartesian/CLI cases). The user reports the preceding tests pass in their working environment; exact supported-version qualification details have not been supplied. B1.1 uses explicit box lengths and source shape, validates the complete elementary hex tiling, and implements native/unique mapping and physical quadrature. A direct regression executing the pinned GraphAttention implementation and a real native-reference alignment check remain open. Next development: B1.2 admissibility and global integrals; B1.3 statistical kernels thereafter.

V0.1 requires B0 and B1, including real-artifact regression. V0.2 adds B2–B3; V0.3 adds B4–B5. V1.0 requires validated B6 support, not merely a mesh-agnostic interface.

Open qualification for B0.5: run examples/verify_adapters.py on representative frozen GraphAttention generation artifacts with matching split manifest, mesh/configuration/reference metadata, and native AVBP snapshots. The example now supports all three endpoint policies, requiring explicit source shape and periodic lengths for reduced artifacts. Compare several reference realizations before qualifying a real campaign. For B2 obtain actual mixture/EOS definitions; for B4 audit physical filters in dnstoles. For B5 determine snapshot frequency and decorrelation.
