# CFDGenerativeBenchmark

Architecture-independent physical evaluation of generated compressible CFD fields. The first qualified configuration will be periodic three-dimensional homogeneous isotropic turbulence (HIT); conditional generation, LES and unstructured meshes are subsequent extensions.

The benchmark consumes saved physical samples; it does not train models or require neural-network checkpoints.

**Status:** B0 foundation implemented; 17 foundation tests passed in a Python 3.13.5 source-tree check. Supported Python 3.11/3.12 installation and test qualification, and input adapters, remain open. No standalone scientific benchmark result or GraphAttention parity is claimed yet.

## Development setup

Python 3.11 or 3.12.

~~~bash
python -m pip install -e '.[dev]'
python -m pytest -q
~~~

The core depends only on NumPy. Model- and solver-specific readers will be optional.

## Documentation

- [Scientific specification](docs/SCIENTIFIC_SPEC.md)
- [Numerical conventions](docs/NUMERICAL_CONVENTIONS.md)
- [Implementation plan](docs/IMPLEMENTATION_PLAN.md)
- [Traceability](docs/TRACEABILITY.md)

GraphAttention remains a separate project. Its audited extraction baseline is [commit aa818432](https://github.com/Suamoxi/GraphAttention/commit/aa818432a17cd0db01d94f03bf716d75233d3015).
