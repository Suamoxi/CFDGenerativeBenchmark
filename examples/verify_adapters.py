"""Check one GraphAttention reference against its native AVBP file."""

import argparse
import json
from pathlib import Path

import numpy as np

from cfdbenchmark.operators import qualify_periodic_cartesian
from cfdbenchmark.io import (
    graphattention_populations, load_graphattention_case, read_avbp_mesh, read_avbp_snapshot,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("artifact", "manifest", "case-file", "mesh-file", "reference-file"):
        parser.add_argument(f"--{key}", required=True, type=Path)
    parser.add_argument("--reference-id", required=True)
    parser.add_argument("--split", required=True, choices=("validation", "test"))
    parser.add_argument("--mesh-order-provenance", required=True)
    parser.add_argument("--connectivity-indexing", choices=("auto", "zero", "one"), default="auto")
    parser.add_argument("--endpoint-policy", choices=("keep", "drop_max", "periodic_quotient"),
                        default="keep")
    parser.add_argument("--source-shape", nargs=3, type=int)
    parser.add_argument("--periodic-lengths", nargs=3, type=float, metavar=("LX", "LY", "LZ"))
    parser.add_argument("--rtol", type=float, default=5e-6)
    parser.add_argument("--atol-star", type=float, default=5e-7)
    args = parser.parse_args()
    if not all(np.isfinite(v) and v >= 0 for v in (args.rtol, args.atol_star)):
        parser.error("tolerances must be finite and nonnegative")

    if (args.source_shape is None) != (args.periodic_lengths is None):
        parser.error("source shape and periodic lengths must be supplied together")
    if args.endpoint_policy != "keep" and args.source_shape is None:
        parser.error("reduced endpoint policy requires source shape and periodic lengths")

    case = load_graphattention_case(args.case_file)
    native_mesh = read_avbp_mesh(args.mesh_file, mesh_id=str(args.mesh_file.resolve()),
                                 connectivity_indexing=args.connectivity_indexing,
                                 periodic_lengths=args.periodic_lengths)
    grid = (qualify_periodic_cartesian(native_mesh, tuple(args.source_shape))
            if args.source_shape is not None else None)
    if grid is not None:
        native_mesh = grid.native_mesh
    mesh = grid.mesh_for(args.endpoint_policy) if grid is not None else native_mesh
    reference, generated = graphattention_populations(
        args.artifact, mesh=mesh, case=case, manifest_path=args.manifest,
        population_id=args.artifact.stem, split=args.split,
        mesh_order_provenance=args.mesh_order_provenance,
    )
    if args.reference_id not in reference.sample_ids:
        parser.error("reference ID is not in the artifact's frozen reference population")
    saved = reference.loader(args.reference_id)
    native = read_avbp_snapshot(args.reference_file, sample_id=args.reference_id,
                                mesh=native_mesh, case=case,
                                mesh_order_provenance=args.mesh_order_provenance)
    report = {"case_id": case.case_id, "reference_id": saved.sample_id,
              "reference_count": len(reference), "generated_count": len(generated),
              "mesh_nodes": mesh.count("node"), "native_mesh_nodes": native_mesh.count("node"),
              "endpoint_policy": args.endpoint_policy, "rtol": args.rtol,
              "atol_star": args.atol_star, "channels": {}}
    passed = True
    for name, scale in saved.provenance["dimensional_scales"].items():
        a, b = saved.fields[name].values, native.fields[name].values
        if grid is not None and args.endpoint_policy != "keep":
            b = grid.unique_values(b)
        finite = bool(np.isfinite(a).all() and np.isfinite(b).all())
        difference = float(np.max(np.abs(a-b))) if finite else None
        ok = finite and bool(np.allclose(a, b, rtol=args.rtol, atol=scale*args.atol_star))
        report["channels"][name] = {"pass": ok, "max_abs_error_si": difference,
                                     "max_abs_error_nondimensional": (
                                         difference/scale if finite else None)}
        passed &= ok
    report["pass"] = passed
    report["scope"] = "one reference snapshot, pointwise SI and stored order check"
    if grid is not None:
        report["cartesian_volume_m3"] = grid.volume
        report["source_shape"] = grid.source_shape
        report["unique_shape"] = grid.shape
        report["native_reference_endpoint_audit"] = {
            name: grid.endpoint_audit(field.values) for name, field in native.fields.items()
        }
    print(json.dumps(report, indent=2, allow_nan=False))
    if not passed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
