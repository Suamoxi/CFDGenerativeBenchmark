# CFDGenerativeBenchmark

Architecture-independent physical evaluation of generated compressible CFD fields. The first qualified configuration will be periodic three-dimensional homogeneous isotropic turbulence (HIT); conditional generation, LES and unstructured meshes are subsequent extensions.

The benchmark consumes saved physical samples; it does not train models or require neural-network checkpoints.

**Status:** B0 and B1.1–B1.7 implemented; the user reports the full 152-test B1 suite passed on the cluster. B2.1 implements explicit constant-caloric and tabulated ideal-gas EOS backends, thermodynamic admissibility and native pressure/temperature alignment. The tabulated AIR configuration is pinned to the HIT_LES_FORCED species database and the user-reported one-snapshot native p/T verification. All 41 focused thermodynamic tests (23 existing, 18 new) passed in an isolated source check. Run the full suite in the supported environment (193 tests expected with all optional dependencies). B2.1 is standalone; B2.2 will integrate these observables and Favre statistics into the benchmark. Native sound speed, entropy and wider-range AVBP alignment remain open. Native-reference alignment, historical parity and production-scale qualification remain separate V0.1 release gates.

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

GraphAttention remains a separate project. Its audited extraction baseline is [commit aa818432](https://github.com/Suamoxi/GraphAttention/commit/aa818432a17cd0db01d94f03bf716d75233d3015).
