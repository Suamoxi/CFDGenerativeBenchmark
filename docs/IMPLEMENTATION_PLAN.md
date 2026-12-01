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

**Current scope:** B0 and B1.1–B1.6 implemented. All 136 tests passed in a Python 3.13.5 source-tree check (127 previous + 9 integrated cases), including an end-to-end CLI on manufactured AVBP-layout HDF5 and GraphAttention-layout torch.save files, and agreement with standalone B1.3–B1.5 calls. Fifty independent nearest-distance formula comparisons passed. The user reports the preceding tests pass in their working environment. V0.1 implementation is available; real M49/M50 artifact regression, supported-version installation and production-scale measurements remain open. Next gate: execute and qualify a frozen M49/M50 campaign on the cluster before claiming V0.1 benchmark parity. B2 thermodynamic reconstruction may proceed independently of real-data access, but its EOS convention must be obtained from case metadata.

V0.1 requires B0 and B1, including real-artifact regression. V0.2 adds B2–B3; V0.3 adds B4–B5. V1.0 requires validated B6 support, not merely a mesh-agnostic interface.

Open qualification for B0.5: run examples/verify_adapters.py on representative frozen GraphAttention generation artifacts with matching split manifest, mesh/configuration/reference metadata, and native AVBP snapshots. The example now supports all three endpoint policies, requiring explicit source shape and periodic lengths for reduced artifacts. Compare several reference realizations before qualifying a real campaign. For B2 obtain actual mixture/EOS definitions; for B4 audit physical filters in dnstoles. For B5 determine snapshot frequency and decorrelation.
