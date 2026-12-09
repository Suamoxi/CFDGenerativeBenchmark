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
| B4.5 | Operator-matched restriction, SGS Euler flux and SR consistency | Separate mesh transfer from filtering; matched coarse geometry, full flux identities and positive/signed operator distinctions |
| B5 | Negative controls, reference uncertainty, coverage, conditional calibration | Controlled defect discrimination; independent reference sampling |
| B6 | Unstructured numerical backends | Mesh refinement, quadrature and gradient convergence across geometries |

**Current scope:** B0–B3 integrated; user reports all B4.2 tests passed on the cluster (550 expected). B4.3 adds standalone deformation work (direct, deviatoric and dilatational contributions), baropycnal work, total signed interscale transfer, resolved and Favre pressure–dilatation, filtered fine conversion and subfilter pressure conversion. Reuse the B4.2 moments, B3.1 FD2 gradient and B3.2 signed product. Each family retains independent availability, with signed volume-weighted rate statistics and periodic mean pressure-work closure. All 44 new numerical tests passed in an isolated tree; 12 snapshot cases are added and syntax checked but not executed locally. Run the complete supported-environment regression (606 tests expected with optional dependencies). B4.4 multiscale population evaluation and reporting is next. B4.5 restriction and SGS/SR consistency remain separate. No changes to B1–B3, previous filters/EOS, dnstoles, GraphAttention, native transport assumptions or artifact data. Pinned upstream filter parity, B2 report integrity and maximum individual Favre closure, native solver qualification, reference parity and production resource checks remain open.

V0.1 requires B0 and B1, including real-artifact regression. V0.2 adds B2–B3; V0.3 adds B4–B5. V1.0 requires validated B6 support, not merely a mesh-agnostic interface.

Open qualification for B0.5: run examples/verify_adapters.py on representative frozen GraphAttention generation artifacts with matching split manifest, mesh/configuration/reference metadata, and native AVBP snapshots. The example now supports all three endpoint policies, requiring explicit source shape and periodic lengths for reduced artifacts. Compare several reference realizations before qualifying a real campaign. For B2 repeat native thermodynamic qualification on additional cases and independently validate sound speed/entropy where available; for B4 audit physical filters in dnstoles. For B5 determine snapshot frequency and decorrelation.
