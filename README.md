# CFDGenerativeBenchmark

Architecture-independent physical evaluation of generated compressible CFD fields. The first target is periodic three-dimensional homogeneous isotropic turbulence (HIT), with later extensions to conditional generation, LES and unstructured meshes.

The benchmark consumes saved physical samples; it does not train models or require neural-network checkpoints. Development is organized into scientific milestones and verification gates. See the [implementation plan](docs/IMPLEMENTATION_PLAN.md), [scientific specification](docs/SCIENTIFIC_SPEC.md), [numerical conventions](docs/NUMERICAL_CONVENTIONS.md) and [traceability matrix](docs/TRACEABILITY.md).

**Status:** B0 foundation in development. No numerical metric has yet been validated in this standalone package.

## Development setup

Python 3.11 or later (initial qualification target: 3.11/3.12).

```bash
python -m pip install -e '.[dev]'
python -m pytest -q
```

The core will use NumPy; model-specific and solver-specific readers will be optional. GraphAttention remains a separate project. Its audited extraction baseline is [commit aa818432](https://github.com/Suamoxi/GraphAttention/commit/aa818432a17cd0db01d94f03bf716d75233d3015).
