"""Check a declared EOS against native AVBP pressure and temperature on one snapshot."""

import argparse
import hashlib
import json
from pathlib import Path

from cfdbenchmark.io import load_graphattention_case, read_avbp_mesh, read_avbp_snapshot
from cfdbenchmark.metrics.thermodynamics import (
    compare_native_thermodynamics, configure_case_thermodynamics, thermodynamic_report,
)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("case-file", "eos-file", "mesh-file", "reference-file"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--reference-id", required=True)
    parser.add_argument("--mesh-order-provenance", required=True)
    parser.add_argument("--connectivity-indexing", choices=("auto", "zero", "one"), default="auto")
    parser.add_argument("--rtol", type=float, required=True)
    parser.add_argument("--pressure-atol-pa", type=float, required=True)
    parser.add_argument("--temperature-atol-k", type=float, required=True)
    args = parser.parse_args(argv)
    raw = args.eos_file.read_bytes()
    case = configure_case_thermodynamics(load_graphattention_case(args.case_file), json.loads(raw))
    mesh = read_avbp_mesh(args.mesh_file, mesh_id=str(args.mesh_file.resolve()),
                          connectivity_indexing=args.connectivity_indexing)
    snapshot = read_avbp_snapshot(args.reference_file, sample_id=args.reference_id, mesh=mesh,
        case=case, mesh_order_provenance=args.mesh_order_provenance,
        auxiliary_fields=("pressure", "temperature"))
    alignment = compare_native_thermodynamics(snapshot, rtol=args.rtol,
        pressure_atol_pa=args.pressure_atol_pa, temperature_atol_K=args.temperature_atol_k)
    audit = thermodynamic_report(snapshot)
    passed = alignment["pass"] and audit.get("thermodynamic_admissible", False)
    files = {}
    for name, path in (("mesh", args.mesh_file), ("reference", args.reference_file)):
        stat = path.stat()
        files[name] = dict(path=str(path.resolve()), size_bytes=stat.st_size, mtime_ns=stat.st_mtime_ns)
    report = dict(pass_=bool(passed), alignment=alignment, admissibility=audit,
        provenance=dict(case_yaml_path=case.metadata.get("case_yaml_path"),
            case_yaml_sha256=case.metadata.get("case_yaml_sha256"),
            eos_file=str(args.eos_file.resolve()), eos_file_sha256=hashlib.sha256(raw).hexdigest(),
            native_fields=dict(snapshot.provenance), files=files,
            qualification="pointwise native EOS check; physical quadrature not required; no generated fields"))
    report["pass"] = report.pop("pass_")
    print(json.dumps(report, indent=2, allow_nan=False))
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
