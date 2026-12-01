# CFDGenerativeBenchmark

Architecture-independent physical evaluation of generated compressible CFD fields. The first qualified configuration will be periodic three-dimensional homogeneous isotropic turbulence (HIT); conditional generation, LES and unstructured meshes are subsequent extensions.

The benchmark consumes saved physical samples; it does not train models or require neural-network checkpoints.

**Status:** B0 foundation and B1.1–B1.4 implemented: Cartesian operators, conservative diagnostics, statistical comparisons, spectra and periodic velocity spatial statistics. All 104 tests passed in a Python 3.13.5 source-tree check. Manufactured comparisons of the overlapping M47–M50 and legacy spectral/spatial conventions passed. Real-artifact and supported-version qualification remain open.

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

GraphAttention remains a separate project. Its audited extraction baseline is [commit aa818432](https://github.com/Suamoxi/GraphAttention/commit/aa818432a17cd0db01d94f03bf716d75233d3015).
