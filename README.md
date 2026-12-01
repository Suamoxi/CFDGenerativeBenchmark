# CFDGenerativeBenchmark

Architecture-independent physical evaluation of generated compressible CFD fields. The first qualified configuration will be periodic three-dimensional homogeneous isotropic turbulence (HIT); conditional generation, LES and unstructured meshes are subsequent extensions.

The benchmark consumes saved physical samples; it does not train models or require neural-network checkpoints.

**Status:** B0 and B1.1–B1.6 implemented, including an integrated offline periodic HIT evaluator, reference-standardized coverage diagnostics and JSON/CSV/optional plot reporting. All 136 tests passed in a Python 3.13.5 source-tree check. Real M49/M50 artifact parity, supported-version installation and production-scale qualification remain open; V0.1 is not yet a qualified release.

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

Use a new output directory. The CLI consumes existing saved fields only; it does not restore a model or generate samples. See the [run and qualification guide](docs/INTEGRATED_BENCHMARK.md).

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

GraphAttention remains a separate project. Its audited extraction baseline is [commit aa818432](https://github.com/Suamoxi/GraphAttention/commit/aa818432a17cd0db01d94f03bf716d75233d3015).
