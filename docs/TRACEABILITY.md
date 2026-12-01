# Traceability

Extraction baseline: [GraphAttention aa818432](https://github.com/Suamoxi/GraphAttention/commit/aa818432a17cd0db01d94f03bf716d75233d3015). These are audited extraction candidates, not claims of copied or validated implementations.

| Upstream path | Candidate | Destination / status |
| --- | --- | --- |
| src/graph_attention/data/contracts.py | Mesh, Sample, ReferenceScales | B0 conceptual reuse; NumPy contracts independently implemented |
| src/graph_attention/data/nondimensionalization.py | ConvectiveNondimensionalizer.field_scale | B0.5 SI conversion; NumPy reimplementation for five conservative fields |
| src/graph_attention/data/avbp.py | AVBP_FIELD_CATALOG, _read_coordinates, _normalize_hex_connectivity | B0.5 native AVBP reader, preserving invalid fields deliberately |
| src/graph_attention/data/case_definition.py | load_case_definition | B0.5 explicit known SI reference and regime records; no inferred EOS |
| scripts/generate_generative.py | _generate_test_population, _manifest_reference_ids | B0.5 packed nondimensional tensors and independent IDs, strict manifest checks |
| src/graph_attention/data/periodic_endpoints.py | reduce_cartesian_endpoints, lift_periodic_endpoints | B1.1 independent NumPy implementation; retains exporter order, exact duplicate checks, same open/quotient topology; explicit rectangular box metadata and complete native tiling checks |
| src/graph_attention/evaluation/spectra_3d.py | CartesianGrid3D, infer_cartesian_grid_3d, scatter_to_grid_3d | B1.1 qualified shape/spacing and C-order maps; unlike upstream, require declared shape and physical box lengths; spectra themselves remain B1.4 |
| scripts/audit_m49_global_integrals.py | native_quadrature, snapshot_record | B1.1 quadrature; B1.2 independent SI integral implementation, compatible common finite-state outputs, different explicitly reported channel-wise availability for nonfinite states |
| scripts/m47_10_metrics.py | admissibility, diagnose | B1.2 conservative subset; M47 count-based definitions retained under legacy_m47_stored, additional physical-weighted diagnostics and FP64 scaled kinetic fallback |
| scripts/m47_generation_metrics.py | wasserstein_1d, population_wasserstein | B1.3 candidates |
| scripts/m49_one_point_pdfs.py | histogram | B1.3 candidate |
| scripts/m50_population_audit.py | snapshot_pdf, summarize_variable, temporal_acf | B1.3/B1.6 candidates |
| src/graph_attention/evaluation/spatial_statistics_3d.py | sample_velocity_spatial_statistics_3d | B1.4 candidate |
| scripts/m47_6_spatial_metrics.py | interior_divcurl, helmholtz_spectrum | B1.5 candidates |
| scripts/m47_7_covariance_metrics.py | spectral_tensor_audit | B1.5 candidate |
| scripts/m49_solenoidal_diagnostic.py | decompose | B1.5 candidate; different Nyquist policy |
| src/graph_attention/evaluation/nearest_reference.py | nearest_reference_diagnostics | B1.6 candidate |
| src/graph_attention/tasks/sr0_evaluation.py | ensemble_point_proxy_metrics | Track C candidate only; point sampling is not an LES filter |

B0 averaging routines are new elementary kernels implementing the agreed physical measure conventions; no upstream metric code has been extracted. Tests in tests/test_foundation.py cover the new contracts and averaging. Future migrations must record source commit/path/function, definition, changes, regression tolerances and executed verification evidence.

## B0 verification record

- Source commit: `8b77e232e1ff820de400faeb2ec70ef159c5c763`.
- Executed `python -m pytest -q` against local copies of the three package modules, test module and pyproject.toml; all five Git blob hashes matched the committed tree.
- Result: 17 passed. Python 3.13.5, NumPy 2.3.5, pytest 9.0.2.
- This was a source-tree test, not a package-installation test, and Python 3.13 is outside the declared initial support range. Re-run after installing in a Python 3.11 or 3.12 environment. No cluster artifacts, AVBP adapter, legacy regression or physical discrimination tests were exercised.

## B0.5 verification record

- Audited GraphAttention baseline remains aa818432. Current reader supports the fixed-mesh, unpaired, five-channel generation format (no legacy shared IDs or conditional pairing).
- Executed `python -m pytest -q` against the source tree including both optional readers. Result: 33 passed, 0 skipped (17 foundation + 16 adapter cases), including real HDF5 and torch.save synthetic fixtures and the qualification CLI subprocess.
- Environment: Python 3.13.5, NumPy 2.3.5, PyTorch 2.10.0+cpu, h5py 3.15.1, PyYAML 6.0.3, pytest 9.0.2. All ten source/test/example/pyproject Git blob hashes matched the staged repository tree. Python 3.13 is outside the declared initial support range; no supported-version installation test was performed.
- Real cluster files were not accessed. Exact native node order, source case file identity, mesh policy and archive identity must be established for each real campaign. Reduced periodic meshes require B1.1 mapping before native-reference alignment. No native quadrature or scientific metric parity has been claimed.

## B1.1 verification record

- Source baseline: GraphAttention aa818432; inspected periodic_endpoints.py, spectra_3d.py, audit_m49_global_integrals.py and existing M49 endpoint/quadrature test definitions. The standalone kernels are independent NumPy implementations, not verbatim copies.
- Executed `python -m pytest -q`: 49 passed, no skips. Python 3.13.5, NumPy 2.3.5, pytest 9.0.2; optional IO dependencies present. The 16 new cases verify complete and permuted cubic/rectangular lattices, native/retained/lift and C-order maps, malformed geometry/topology/weights rejection, duplicate and nonfinite endpoints, preservation of invalid interior values, incidence-weight equality and physical volume conservation, and both reduced policy CLI paths with actual synthetic HDF5 and torch.save files.
- Native-to-unique quadrature agrees with the incidence-weight formula of the pinned M49 audit in manufactured tests. No direct execution of the full upstream kernels or cluster data was performed in this step. Real-artifact qualification and scalability at production mesh sizes remain open. Python support range is unchanged (3.11/3.12); the user reported passing the previous suite, without specifying the environment.

## B1.2 verification record

- Source baseline: GraphAttention `aa818432a17cd0db01d94f03bf716d75233d3015`; reviewed [M47 admissibility](https://github.com/Suamoxi/GraphAttention/blob/aa818432a17cd0db01d94f03bf716d75233d3015/scripts/m47_10_metrics.py#L52-L67), [M49 snapshot_record](https://github.com/Suamoxi/GraphAttention/blob/aa818432a17cd0db01d94f03bf716d75233d3015/scripts/audit_m49_global_integrals.py#L54-L84), and `tests/unit/test_m49_global_integrals.py`.
- Executed `python -m pytest -q`: 65 passed, no skips. Python 3.13.5, NumPy 2.3.5, pytest 9.0.2; optional IO dependencies present. All 16 source/test/example/pyproject Git blob hashes match the staged tree. The 16 new tests include analytical SI totals and energy closure, invalidity denominators, missing metadata/weights, cell support, 2D area restrictions, raw-vs-derived availability, extreme-state reconstruction and endpoint defects. The declared Python range is unchanged (3.11/3.12); the user reports the preceding test suite passed.
- Additional isolated regression: executed the retrieved M47 `admissibility` and M49 `snapshot_record` function bodies in a temporary NumPy-only script (not the full upstream package), using `default_rng(42)` with 100 independently manufactured arrays of shape (64,5), normal variates with density offset +1 and energy offset +4, and cyclic injected NaN momentum, zero density, infinite density, or negative energy. Scales = [1.5,6,6,6,24], volume = 2, uniform quadrature. M47 count fractions agreed exactly on 100/100 states. M49 raw SI integral vector and bulk velocity agreed at rtol=atol=1e-12 and invalid fraction at atol=1e-15 on all 50 finite states. M49's original nonfinite-state gate is not reproduced as a global gate in B1.2: finite raw channel integrals remain separately available. Extreme arithmetic and energy conventions are explicitly documented. Nondimensional moments and population-level comparisons are B1.3.
- Real cluster artifacts were not accessed; no full upstream environment execution or production-scale memory test. Do not interpret manufactured agreement as scientific validation of a generated population.
