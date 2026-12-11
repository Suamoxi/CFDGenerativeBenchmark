# CFDGenerativeBenchmark

Architecture-independent physical evaluation of generated compressible CFD fields. The first qualified configuration will be periodic three-dimensional homogeneous isotropic turbulence (HIT); conditional generation, LES and unstructured meshes are subsequent extensions.

The benchmark consumes saved physical samples; it does not train models or require neural-network checkpoints.

**Status:** B0–B4.5 implemented; user reports the B4.5c.3b cluster regression passed (887 expected with optional dependencies; exact count not supplied). B5.1a adds four source-derived periodic velocity controls: shared/independent Fourier phases, explicit Hermitian-safe Helmholtz repartition and positive top-hat smoothing, with density/internal-energy-preserving conservative reconstruction, separate EOS/endpoint audits and lazy deterministic populations. 47 focused numerical cases passed in an isolated tree with exact pinned filtering module and reproduced Fourier/differential/conservative helper bodies; 32 qualified snapshot/population cases added but not executed locally. Full supported regression expected 966 tests. B5.1b additional negative controls and discrimination campaign, B5.2 reference uncertainty, B5.3 coverage/conditional calibration, then B6 remain. No actual M49 campaign results, native solver qualification, upstream runtime parity, production resource measurement or calibrated acceptance criterion. Earlier independent gates remain open.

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
- [B2.2d integrated thermodynamic and Favre evaluation](docs/INTEGRATED_B2.md)
- [B3.1 velocity-gradient tensor and strain](docs/VELOCITY_GRADIENT.md)
- [B3.2 pressure–dilatation](docs/PRESSURE_DILATATION.md)
- [B3.3 molecular transport and viscous dissipation](docs/VISCOUS_DISSIPATION.md)
- [B3.4 integrated gradient and conversion statistics](docs/INTEGRATED_B3.md)
- [B4.1 filter operators and dnstoles audit](docs/FILTER_OPERATORS.md)
- [B4.2 filtered Favre moments and SGS stress](docs/FILTERED_FAVRE_MOMENTS.md)

GraphAttention remains a separate project. Its audited extraction baseline is [commit aa818432](https://github.com/Suamoxi/GraphAttention/commit/aa818432a17cd0db01d94f03bf716d75233d3015).

## Integrated B2 evaluation

After the full test suite and native EOS qualification, run the separate B2 preset against the existing frozen M49 artifact:

~~~bash
python -m cfdbenchmark --config configs/m49_periodic_e1000_b2.json --output results/m49_periodic_e1000_b2 --plots --hash-artifact
~~~

The B1-only preset remains available. The B2 preset enables `options.enable_b2`, uses the qualified `eos_file` and shared automatic spectral bins, and writes an additive `b2` section plus dedicated CSVs/plots. It does not retrain the generator or regenerate snapshots. See [integrated B2](docs/INTEGRATED_B2.md) for all settings, outputs, and qualification limitations.

## Integrated B3 evaluation

After the complete regression, use `configs/m49_periodic_e1000_b3.json` to evaluate the same frozen M49 artifact with B3 enabled. The preset does not infer a transport law; configure an explicit `transport_file` after native qualification to include molecular dissipation. See [integrated B3](docs/INTEGRATED_B3.md).

- [B4.3 interscale transfer and filtered pressure conversion](docs/SGS_TRANSFER.md)
- [B4.4 integrated multiscale population diagnostics](docs/INTEGRATED_B4.md)
- [B4.5a nested restriction and Euler-flux correction](docs/NESTED_EULER_FLUX.md)

- [B4.5b direct target-matched dual-volume restriction](docs/DIRECT_DUAL_VOLUME.md)

- [B4.5c.1 operator-matched population evaluation](docs/RESTRICTED_POPULATIONS.md)

- [B4.5c.2a three-level hierarchical SGS and flux diagnostics](docs/HIERARCHICAL_SGS.md)

- [B4.5c.3a explicit conditional SR consistency](docs/CONDITIONAL_SR.md)

- [B4.5c.3b signed projection controls and integrated campaign](docs/INTEGRATED_B45.md)

- [B5.1a controlled velocity defects](docs/VELOCITY_CONTROLS.md)
