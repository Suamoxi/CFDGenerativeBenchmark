# CFDGenerativeBenchmark

Architecture-independent physical evaluation of generated compressible CFD fields. The first qualified configuration will be periodic three-dimensional homogeneous isotropic turbulence (HIT); conditional generation, LES and unstructured meshes are subsequent extensions.

The benchmark consumes saved physical samples; it does not train models or require neural-network checkpoints.

**Status:** B0–B1, both B2.1 EOS backends and standalone B2.2a–c Favre statistics/spectra and joint statistics are implemented. The user reports all B2.2b tests passed on the cluster (235 expected). The B2.2d spectral-layout preparation adds automatic mesh-resolution-dependent radial bins as the integrated default, with explicit overrides and complete zero-mode accounting. The 28 focused numerical tests passed in an isolated source check; one additional integrated regression is added but not yet run. Run the full suite in the supported environment (296 tests expected with all optional dependencies). B2.2d full thermodynamic/Favre/joint population integration remains next. Native AVBP sound speed, entropy and wider-range alignment remain unqualified. Independent native-reference alignment, historical parity and production-scale qualification remain V0.1 release gates.

## Development setup

Python 3.11 or 3.12.

~~~bash
python -m pip install -e '.[dev]'
python -m pytest -q
~~~

The core depends only on NumPy. For both input adapters and their tests, install:

~~~bash
python -m pip install -e '.[dev,avbp,graphattention]'
python -m pytest -q
~~~

Tests needing optional dependencies are skipped if those dependencies are not installed.

## Run the integrated benchmark

Install plotting support if needed: `python -m pip install -e '.[dev,avbp,graphattention,plots]'`.
For the documented default M49 periodic DiNAT epoch-1000 Heun-50 validation campaign, a [preconfigured preset](configs/m49_periodic_e1000.json) is provided. Confirm the saved artifact exists and qualify the native reference alignment using the run guide. The preset is derived from the source launcher and case metadata, not a direct inspection of cluster files.

~~~bash
python -m cfdbenchmark --config configs/m49_periodic_e1000.json --output results/m49_periodic_e1000 --plots --hash-artifact
~~~

For other campaigns, copy `examples/hit_benchmark_config.json`, replace source-dependent values with audited run metadata, and run:

~~~bash
python -m cfdbenchmark --config hit_benchmark.json --output results/hit_run --plots
~~~

Use a new output directory. The CLI consumes existing saved fields only; it does not restore a model or generate samples. To add B1.7 diagnostics to an existing B1.6 report without rereading the fields:

~~~bash
python -m cfdbenchmark --from-report results/m49_periodic_e1000/summary.json --output results/m49_periodic_e1000_b17 --plots
~~~

The replay preserves earlier physical observables and input provenance and records the input-report hash and current source digest. It does not revalidate the original field inputs. See the [run and qualification guide](docs/INTEGRATED_BENCHMARK.md).

## Documentation

- [Scientific specification](docs/SCIENTIFIC_SPEC.md)
- [Numerical conventions](docs/NUMERICAL_CONVENTIONS.md)
- [Implementation plan](docs/IMPLEMENTATION_PLAN.md)
- [Traceability](docs/TRACEABILITY.md)
- [Input adapters and real-data verification](docs/INPUT_ADAPTERS.md)
- [Cartesian periodic numerical operators](docs/CARTESIAN_OPERATORS.md)
- [Conservative admissibility and global integrals](docs/CONSERVATIVE_DIAGNOSTICS.md)
- [Weighted statistics and population comparisons](docs/STATISTICAL_DIAGNOSTICS.md)
- [Spectra and spatial statistics](docs/MULTISCALE_DIAGNOSTICS.md)
- [Compressibility, Helmholtz decomposition and Fourier covariance](docs/COMPRESSIBILITY_DIAGNOSTICS.md)
- [Integrated HIT benchmark and cluster usage](docs/INTEGRATED_BENCHMARK.md)
- [B1.7 grouped diagnostics and report refinement](docs/BENCHMARK_REFINEMENT.md)
- [B2.1 EOS reconstruction and native qualification](docs/THERMODYNAMIC_RECONSTRUCTION.md)
- [B2.2a Favre velocity statistics and kinetic-energy decomposition](docs/FAVRE_STATISTICS.md)
- [B2.2b density-weighted Favre energy spectra](docs/FAVRE_SPECTRA.md)
- [B2.2c joint thermodynamic statistics](docs/JOINT_STATISTICS.md)

GraphAttention remains a separate project. Its audited extraction baseline is [commit aa818432](https://github.com/Suamoxi/GraphAttention/commit/aa818432a17cd0db01d94f03bf716d75233d3015).
