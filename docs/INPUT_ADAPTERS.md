# B0.5 — Input adapters and qualification

## Scope

Read the audited GraphAttention generation format and native three-dimensional AVBP HDF5 files into the same Snapshot/Population contract. The initial core supports five node-based conservative fields. No training, model restoration, resampling, automatic periodic endpoint removal or physical correction is performed.

Install the optional readers in the supported Python 3.11/3.12 environment:

~~~bash
python -m pip install -e '.[dev,avbp,graphattention]'
python -m pytest -q
~~~

## GraphAttention

Source schema: [generate_generative.py](https://github.com/Suamoxi/GraphAttention/blob/aa818432a17cd0db01d94f03bf716d75233d3015/scripts/generate_generative.py#L265-L380). Required inputs:

- The frozen generated_validation.pt or generated_test.pt artifact containing generated_nondimensional and target_nondimensional, independent IDs, per-sample node counts, exact semantic channel labels, reference_population and generated_reference_pairing=False.
- The corresponding dataset_split_manifest.json. Reference IDs and their order must match the declared held-out split; overlap with the training or other held-out split is rejected. This checks identifiers, not temporal independence.
- The exact physical mesh in saved tensor row order and endpoint policy. Supply a descriptive mesh_order_provenance string and independently verify it against a native reference.
- The exact case YAML used by the source run, or an explicitly qualified Case containing SI rho_ref and U_ref. The case reader validates known units, numerical literals, definitions, provenance and case-level scope. It retains original records and a SHA-256 digest; unrecognized reference names are preserved in metadata but not converted into numeric SI scales. No EOS is inferred.

The reader uses weights_only=True, mmap=True and map_location='cpu' with the ZIP format emitted by torch.save. Only trusted, immutable artifacts should be supplied. The selected realization is converted to float64 and multiplied by rho_ref, rho_ref U_ref, rho_ref U_ref, rho_ref U_ref, rho_ref U_ref^2, respectively. Generated standardized data are never used. The mmap may map the whole archive virtually; actual working arrays are one realization at a time, and OS file-page caching is not a guaranteed process RSS bound. Provenance records the artifact path, size and mtime (not a full content hash), the split-manifest hash, scales and channel names. The caller must establish the exact case/mesh/artifact identity from the frozen source configuration.

~~~python
from cfdbenchmark.io import (
    graphattention_populations, load_graphattention_case, read_avbp_mesh,
)

case = load_graphattention_case("case.yaml")
mesh = read_avbp_mesh("mesh.mesh.h5", mesh_id="native_mesh")
reference, generated = graphattention_populations(
    "generated_validation.pt",
    mesh=mesh,
    case=case,
    manifest_path="dataset_split_manifest.json",
    population_id="run",
    split="validation",
    mesh_order_provenance="verified against the run configuration and native references",
)
first = next(iter(generated))
rho = first.fields["rho"].values  # kg/m^3
~~~

Only use the example once the provenance assertion is true. The reader accepts a supplied already-qualified reduced mesh in exact native retained order. B1.1 reconstructs this mesh explicitly from the original endpoint-inclusive AVBP archive: see [Cartesian operators](CARTESIAN_OPERATORS.md). The real-data example accepts keep, drop_max and periodic_quotient; reduced policies require explicit source shape and periodic lengths. Legacy shared-ID, variable-mesh, paired or standardized-only artifacts are not supported.

## Native AVBP

Source schema: [avbp.py](https://github.com/Suamoxi/GraphAttention/blob/aa818432a17cd0db01d94f03bf716d75233d3015/src/graph_attention/data/avbp.py).

The reader preserves native SI values at GaseousPhase/{rho,rhou,rhov,rhow,rhoE}, optionally reads explicitly requested Additionals/pressure and Additionals/temperature, and accepts scalar arrays [N] or [N,1]. It supports the existing homogeneous hexahedral mesh layout Coordinates/{x,y,z} and Connectivity/hex->node, with flat, [C,8] or [8,C] connectivity. In the 8x8 ambiguous shape the audited upstream convention treats rows as cells. Index base is only auto-detected if unique; otherwise specify zero or one explicitly. Node order is never changed. Unlike the training reader, nonfinite physical field values remain representable for admissibility evaluation. Nonfinite coordinates and inconsistent field lengths are rejected. No integration weights or periodicity are inferred.

~~~python
from cfdbenchmark.io import avbp_population

native = avbp_population(
    {"snapshot_id": "solution.h5"},
    mesh=mesh,
    case=case,
    population_id="native_reference",
    split="validation",
    mesh_order_provenance="verified native mesh and snapshot order",
)
~~~

This mapping is explicit; it does not automatically pair with generated IDs or verify reference independence. The caller provides qualified physical measures when using integration/averaging.

## Real-data check (native or reduced order)

Use the generation directory from an M49 run; inspect its resolved_config.yaml and frozen manifest for the actual source mesh, case file and validation IDs. Supply the native AVBP snapshot that corresponds to a chosen reference ID. The script compares the five dimensional fields pointwise, with tolerance relative to the native value plus a scale-dependent absolute tolerance. Defaults are starting regression tolerances for FP32 artifacts, not universally qualified tolerances.

~~~bash
python examples/verify_adapters.py \
  --artifact "$GEN_DIR/generated_validation.pt" \
  --manifest "$GEN_DIR/dataset_split_manifest.json" \
  --case-file "$CASE_FILE" \
  --mesh-file "$MESH_FILE" \
  --reference-id "$REFERENCE_ID" \
  --reference-file "$REFERENCE_FILE" \
  --split validation \
  --mesh-order-provenance "M49 keep policy, checked frozen run config"
~~~

The example prints a JSON report, including each channel's maximum absolute SI and nondimensional error, and exits nonzero on mismatch. Run it for multiple reference IDs before qualifying a real campaign. By default it tests pointwise SI/ordering agreement without quadrature qualification. For an explicitly qualified periodic box, also pass `--endpoint-policy keep` (or `drop_max` / `periodic_quotient` matching the actual run), `--source-shape NX NY NZ`, and `--periodic-lengths LX LY LZ` in metres. The report additionally records the qualified volume and native reference duplicate-endpoint audit. Reduced comparisons require exact matching finite duplicates before restriction. These checks do not qualify EOS or statistical fidelity. Unknown physical metadata must remain unknown until qualified.

## Verification status

Synthetic actual HDF5 and torch.save files passed the adapter equivalence checks, permuted node/channel ordering, invalid state preservation, ambiguous indexing, manifest and schema failures, and the CLI check. The real archive qualification remains open, as does package installation and execution with a supported Python version.
