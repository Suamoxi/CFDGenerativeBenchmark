"""Run the B1 benchmark on an existing, frozen GraphAttention generation artifact."""

import argparse
import hashlib
import json
import platform
from pathlib import Path

import numpy as np

from .evaluation import BenchmarkOptions, evaluate_periodic_hit
from .io import graphattention_populations, load_graphattention_case, read_avbp_mesh
from .operators import qualify_periodic_cartesian
from .reporting import write_report


def _sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8*1024*1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--plots", action="store_true")
    parser.add_argument("--hash-artifact", action="store_true", help="stream full artifact SHA-256")
    args = parser.parse_args(argv)
    if args.output.exists():
        parser.error("output directory already exists; choose a new directory")
    config_path = args.config.resolve()
    raw = config_path.read_bytes()
    config = json.loads(raw)
    required = {"artifact", "manifest", "case_file", "mesh_file", "split", "endpoint_policy",
                "source_shape", "periodic_lengths_m", "mesh_order_provenance"}
    if not isinstance(config, dict) or required-set(config) or set(config)-required-{
            "options", "connectivity_indexing"}:
        parser.error("config must contain exactly the required inputs and optional options/connectivity_indexing")
    paths = {key: (config_path.parent/Path(config[key]).expanduser()).resolve()
             for key in ("artifact", "manifest", "case_file", "mesh_file")}
    initial = {key: (path.stat().st_size, path.stat().st_mtime_ns) for key, path in paths.items()}
    options = BenchmarkOptions(**config.get("options", {}))
    policy = config["endpoint_policy"]
    case = load_graphattention_case(paths["case_file"])
    native = read_avbp_mesh(paths["mesh_file"], mesh_id=str(paths["mesh_file"]),
        periodic_lengths=config["periodic_lengths_m"],
        connectivity_indexing=config.get("connectivity_indexing", "auto"))
    grid = qualify_periodic_cartesian(native, tuple(config["source_shape"]))
    reference, generated = graphattention_populations(paths["artifact"], mesh=grid.mesh_for(policy),
        case=case, manifest_path=paths["manifest"], population_id=paths["artifact"].stem,
        split=config["split"], mesh_order_provenance=config["mesh_order_provenance"])
    report = evaluate_periodic_hit(reference, generated, grid, reference_policy=policy,
                                   generated_policy=policy, options=options)
    files = {}
    for key, path in paths.items():
        stat = path.stat()
        if (stat.st_size, stat.st_mtime_ns) != initial[key]:
            raise ValueError(f"input changed during evaluation: {path}")
        files[key] = dict(path=str(path), size_bytes=stat.st_size, mtime_ns=stat.st_mtime_ns,
                          sha256=_sha256(path) if key != "artifact" or args.hash_artifact else None)
    code = Path(__file__).parent
    digest = hashlib.sha256()
    for path in sorted(code.rglob("*.py")):
        digest.update(str(path.relative_to(code)).encode()+b"\0"+path.read_bytes()+b"\0")
    report["run_provenance"] = dict(config=config, config_path=str(config_path),
        config_sha256=hashlib.sha256(raw).hexdigest(), files=files,
        python=platform.python_version(), numpy=np.__version__, package_source_sha256=digest.hexdigest(),
        qualification="caller-supplied mesh/case/order; native-reference alignment and real-artifact parity are separate gates")
    output = write_report(report, args.output, plots=args.plots)
    print(f"Completed {report['reference']['count']} reference and {report['generated']['count']} generated snapshots: {output}")


if __name__ == "__main__":
    main()
