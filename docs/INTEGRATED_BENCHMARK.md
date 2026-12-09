# B1.6–B1.7 — Integrated periodic HIT benchmark

## Scope

Current protocol integrated_periodic_hit_si_v2 (B1.7); B1.6 saved reports use integrated_periodic_hit_si_v1 and can be replayed. Evaluate independent reference and generated populations for one case and one qualified cubic periodic unique grid with equal physical spacing. The engine is NumPy-based and independent of generator architecture. The initial command-line adapter reads existing GraphAttention packed nondimensional artifacts and the original AVBP mesh, case and split metadata. It does not run a neural network, restore a checkpoint, or assume a generated/reference pairing. The CLI accepts the audited current fixed-mesh, unpaired format; use the Python API for separately supplied compatible Population objects, including native AVBP references.

## Cluster setup

Use Python 3.11 or 3.12 and the existing compatible PyTorch environment.

~~~bash
python -m pip install -e '.[dev,avbp,graphattention,plots]'
python -m pytest -q
~~~

### Preconfigured M49 periodic campaign

`configs/m49_periodic_e1000.json` is ready to use for the documented default M49 periodic relative-only DiNAT campaign, epoch 1000, Heun 50 steps, seed 5678, validation split. It uses the training directory's frozen dataset_split_manifest.json and the original AVBP mesh, source shape 33^3, periodic_quotient (32^3 retained nodes), and box lengths 0.0005668079275737893 m on each axis. These values come from the inspected GraphAttention commit `3a54efb1d707e5a4b885ecc9ef325639ff12642b`:

- [Periodic evaluation launcher](https://github.com/Suamoxi/GraphAttention/blob/3a54efb1d707e5a4b885ecc9ef325639ff12642b/scripts/slurm/m49_dinat_periodic_eval.slurm#L12-L29): default run directory, epoch list and step count.
- [Training launcher](https://github.com/Suamoxi/GraphAttention/blob/3a54efb1d707e5a4b885ecc9ef325639ff12642b/scripts/slurm/m49_full_dit_train.slurm#L13-L54): endpoint policy and source data config.
- [Generation evaluator](https://github.com/Suamoxi/GraphAttention/blob/3a54efb1d707e5a4b885ecc9ef325639ff12642b/scripts/evaluate_m49_generation.py#L178-L231): artifact naming and training manifest location; [mesh qualification](https://github.com/Suamoxi/GraphAttention/blob/3a54efb1d707e5a4b885ecc9ef325639ff12642b/scripts/evaluate_m49_generation.py#L257-L288).
- [HIT case](https://github.com/Suamoxi/GraphAttention/blob/3a54efb1d707e5a4b885ecc9ef325639ff12642b/cases/HIT_LES_FORCED.yaml) and [AVBP data config](https://github.com/Suamoxi/GraphAttention/blob/3a54efb1d707e5a4b885ecc9ef325639ff12642b/configs/data/hit_3d_avbp.yaml): L_ref is explicitly the periodic box side; the case and data config blobs match the earlier audited extraction baseline aa818432.

The default paths and metadata are source-derived, not verified cluster-file identities. Confirm that the selected generation exists, its run's resolved_config.yaml matches the preset, and several native reference alignment checks pass. No fallback to a different epoch or model is implicit.

~~~bash
python -m cfdbenchmark --config configs/m49_periodic_e1000.json --output results/m49_periodic_e1000 --plots --hash-artifact
~~~

### Other campaigns

Copy `examples/hit_benchmark_config.json` to your own `hit_benchmark.json` and edit the actual source values. The generic example uses a 33^3 stored / 32^3 unique mesh and the periodic_quotient policy only as an example; its physical lengths are deliberately null. Paths can be absolute or relative to the JSON file.

| Input | Meaning |
| --- | --- |
| artifact | generated_validation.pt or generated_test.pt from the frozen campaign |
| manifest | Matching dataset_split_manifest.json |
| case_file | Exact physical reference YAML used by the source run |
| mesh_file | Original endpoint-inclusive AVBP mesh archive |
| split | validation or test matching the manifest and artifact |
| endpoint_policy | Actual keep, drop_max or periodic_quotient policy |
| source_shape | Three stored lattice dimensions, including maximum endpoint planes |
| periodic_lengths_m | Three explicitly audited physical box lengths in metres |
| mesh_order_provenance | Evidence linking native node order, source mesh and saved tensor order |
| connectivity_indexing | auto (default), zero or one; explicit if ambiguous |
| options | Optional BenchmarkOptions overrides |

Do not infer case scales, box length, endpoint policy or ordering from artifact size, a case name or a folder name. First use examples/verify_adapters.py on several original native reference snapshots, with the corresponding case/mesh/manifest and endpoint policy. A shape-compatible artifact alone does not establish correct physical alignment.

~~~bash
python -m cfdbenchmark --config hit_benchmark.json --output results/m49_first --plots --hash-artifact
~~~

The --plots option requires matplotlib; omit it for CSV/JSON-only execution. --hash-artifact streams the entire artifact for SHA-256 identity. Without it, artifact provenance is path, size and mtime only. The config, case, mesh and manifest are hashed; the report also records the package source digest, Python and NumPy versions, resolved paths and all settings. Input file size/mtime is checked before and after the evaluation; supply immutable files. The package source digest covers Python source modules, not every dependency or environment file.

## Settings and common physical support

BenchmarkOptions defaults: five conservative fields plus u/v/w; automatic radial bins (num_k_bins="auto"); max_lag=8; trims=(0,); core_trim=None; 200 histogram bins spanning reference mixture mean +/- 10 reference mixture standard deviations; 2048 midpoint empirical quantile representatives per realization for approximate spatial W1; covariance=True; spectral_band_edges=(0,0.25,0.5,1); descriptor_relative_floor=0.05.

The automatic bin count is floor(n/2), where n is the unique cubic grid size, not the endpoint-inclusive size. Shell boundaries remain uniformly spaced from zero to pi/h, with only nonzero modes assigned to shells. Thus a 32^3 unique grid resolves to 16 bins, a 64^3 grid to 32 bins, and so forth. Even grids have shell width equal to the fundamental angular wavenumber 2*pi/L; odd grids have a slightly larger width. The report's spectral_binning object stores the requested policy/count, effective count, fundamental wavenumbers, cutoff and nominal width. Its options.num_k_bins records the effective integer. Both populations use the same resolved count for scalar/Reynolds spectra and Fourier covariance, and B2.2b Favre spectra accept the same policy for future population integration. Set options.num_k_bins to 32 explicitly to reproduce the previous bin layout or use another positive integer for a sensitivity study. The existing M49 and example presets now request auto. The old B1 report protocol and replay behavior are preserved; replay cannot recover a different shell partition or new field diagnostics from a saved report. No spectral-curve smoothing is introduced.

Select max_lag and trims that fit the actual unique grid. The example config requests max_lag=16 and trims 0/2/4/8 for a 32^3 unique grid. These are starting settings, not universal scientific tolerances. The integrated engine always runs B1.2–B1.5; settings select scalar fields, bins, lags, trims, optional covariance and W1 approximation. The individual metric APIs remain available for targeted diagnostics. No general metric registry or multi-case campaign manager is introduced.

All primary comparisons use the retained unique view with qualified periodic nodal weights. For native keep fields the stored view, endpoint audit and native-minus-unique integral differences remain in the per-sample report. Selecting a unique analysis view does not repair the original field. Compare stored scalar and integral diagnostics only for identical endpoint policies; with different policies only common unique comparisons are emitted. Independently observed duplicate endpoints do not exist on reduced artifacts.

Histogram calibration is an extra reference-only pass. It uses the equal-realization mixture mean and standard deviation, then fixes common SI bin edges. No generated-data refitting or in-range renormalization occurs. A constant/unavailable reference mixture or unrepresentable edges produce an explicit skipped reason. Set histogram_bins=0 to skip calibration; the engine then loads each reference and generated realization once. During the main pass, only one realization is processed at a time; per-sample summaries, quantile representatives and small curve descriptors are retained. The integrated engine reuses the existing B1.3/B1.4 summary functions without reloading fields. Individual kernels may allocate multiple one-snapshot arrays. At large grid sizes production memory and runtime must be measured, including duplicate FFT work and direct lag shifts.

## B1.7 diagnostic groups and saved-report replay

The current report separates conservation, fluctuation and compressibility descriptor groups. Each group reports generated-to-reference, reference-to-generated and reference leave-one-out distances, with explicit scales, omitted features and unavailable IDs. There is no combined distance or score across the groups. Physical zero modes and integrated spectral-band quantities have their own unpaired scalar comparisons. Definitions, support conventions and the configurable normalization floor are documented in [benchmark refinement](BENCHMARK_REFINEMENT.md).

For an already completed B1.6 run, derive B1.7 results without rereading CFD fields or executing their numerical kernels:

~~~bash
python -m cfdbenchmark \
    --from-report results/m49_periodic_e1000/summary.json \
    --output results/m49_periodic_e1000_b17 \
    --plots
~~~

Replay preserves the existing physical comparisons and field-run provenance, replaces the historical combined nearest-reference section, and adds zero_modes and spectral_bands. It records a SHA-256 digest of the input summary and the new package source. It uses saved refinement options if present, otherwise the B1.7 defaults. The output protocol is integrated_periodic_hit_si_v2. Replay reads a complete JSON report into memory; it is not a streaming report reader. Do not pass --hash-artifact with --from-report, as the field inputs are not accessed. Existing output directories remain protected.

## Outputs

A new output directory is required. Existing results are never overwritten. The strict JSON summary is written last via a temporary file and serves as the completion marker; a failed execution can leave an incomplete directory without summary.json. Use a new directory when retrying.

| Output | Contents |
| --- | --- |
| summary.json | Complete configuration/provenance, per-sample B1.2–B1.5 reports, reference/generated summaries, all comparisons, nearest descriptor values and availability |
| scalar_comparisons.csv | Per-observable means, biases, exact W1 and reference-std-normalized W1 where defined; counts and scope |
| curve_comparisons.csv | Reference/generated means and unpaired per-coordinate W1 for spectra, correlations, increments, Fourier covariance and angular sectors; units and counts |
| histograms.csv | Common edges, density, probabilities and explicit tails; available/total counts |
| nearest_reference.csv | Group, direction, source/nearest IDs and scaled descriptor distance |
| zero_mode_comparisons.csv | Dimensional domain means, Reynolds mean/fluctuation energies, density-weighted bulk/fluctuation totals; bias/W1 and physical-scale normalization |
| spectral_band_comparisons.csv | Integrated scalar/Reynolds energy and Fourier coupling by band; support, shell membership, mode counts, bias/W1 |
| plots/ | Optional PDFs, spectral/spatial means with empirical 5–95% bands, selected Fourier covariance curves, separate group nearest-distance CDFs |

Undefined results are JSON null / empty CSV cells, not artificial zero. No universal scalar benchmark score. Population histogram and spatial W1 comparisons, covariance bias, detailed admissibility, Fourier budgets, and source provenance are retained in the JSON even where the CSV is a reduced view. A quantile band describes empirical realization variability, not a confidence interval. If both populations lack all usable Fourier covariance reports, the corresponding comparison mapping can be empty; reasons remain in per-sample reports.

## Python API

~~~python
from cfdbenchmark.evaluation import BenchmarkOptions, evaluate_periodic_hit
from cfdbenchmark.reporting import write_report

options = BenchmarkOptions(max_lag=16, trims=(0, 2, 4, 8), core_trim=4)
report = evaluate_periodic_hit(
    reference, generated, grid,
    reference_policy=reference_policy,
    generated_policy=generated_policy,
    options=options,
)
write_report(report, "results/first_run", plots=True)
~~~

Supply the B0 Population objects and B1.1 qualified grid explicitly. The engine checks matching case identifiers, EOS/scales/regime/boundary dictionaries, split and mesh coordinates/order/physical weights. These structural checks are not independent proof of source metadata correctness.

## Qualification gate for V0.1

1. Run the full tests in the supported working environment.
2. Use the existing native-reference alignment script on several reference IDs from a frozen M49 or M50 campaign.
3. Execute this benchmark on that exact campaign and save JSON/CSV outputs and resource measurements.
4. Compare with historical GraphAttention outputs on identical reference and generated IDs, units, support and normalization. Compare common definitions; report intentionally different scalar spectra, weighted ECDF, reference-bin, descriptor and Nyquist conventions separately.
5. Record numerical tolerances per metric, observed discrepancies and provenance before tagging a qualified V0.1 release.

B1.6 manufactured integration tests and isolated mathematical regression passed previously. B1.7 focused tests and saved-report replay verification passed; the updated full-suite and raw-field integration tests still need to run in the supported environment. Native alignment, same-artifact historical parity, and production memory/runtime remain open. No comparison between model architectures is required for this qualification. See TRACEABILITY.md. The next physics milestone is B2, with explicit EOS parameters, thermodynamic fields, Favre energy and joint statistics.

## Opt-in B2 extension

The existing B1 campaign still runs without `enable_b2`. To include the new B2 diagnostics, add `options.enable_b2=true`, optionally `options.joint_histogram_bins` (default 64), and the explicitly qualified `eos_file`. The `configs/m49_periodic_e1000_b2.json` preset selects the same frozen M49 artifact and the existing AIR EOS JSON. B1 and B2 share the resolved spectral layout and one reference-only calibration pass. Results remain top-level `integrated_periodic_hit_si_v2` with a separate versioned `b2` extension and dedicated output files. B1.7 replay preserves this extension; it cannot synthesize B2 from B1-only saved results. See [integrated B2](INTEGRATED_B2.md) for the numerical and report contract. Run the full suite before using the new preset.

## Opt-in B3 extension

Set `options.enable_b3=true` together with `options.enable_b2=true` to evaluate compressible velocity-gradient statistics, pressure–dilatation and molecular dissipation. The separate M49 B3 preset intentionally has no transport declaration. A case-qualified `transport_file` can be supplied explicitly; its input hash is preserved. The same field-loading passes and B1/B2 comparisons remain. See [integrated B3](INTEGRATED_B3.md).

## Opt-in B4 multiscale extension

Set `options.enable_b4=true`, `options.enable_b2=true` and an explicit `options.b4_filters` list of `[kernel, width_m]` pairs. B3 is independent and can also be enabled. The M49 B4 preset is based on the frozen B3 configuration with top-hat widths 2h, 4h and 8h; those are exploratory additional filter scales, not the native LES filter. B4 shares the reference calibration and main field passes, reuses B2 fine EOS reconstruction, and preserves earlier comparison definitions. See [integrated B4](INTEGRATED_B4.md).
