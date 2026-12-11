"""Evaluate frozen GraphAttention fields or refine an existing B1 report."""

import argparse
import hashlib
import json
import platform
from pathlib import Path

import numpy as np

from .reporting import write_report
from .metrics.refinement import DEFAULT_BANDS, DEFAULT_FLOOR, refine_report


def _sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8*1024*1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _source_digest():
    code = Path(__file__).parent
    digest = hashlib.sha256()
    for path in sorted(code.rglob("*.py")):
        digest.update(str(path.relative_to(code)).encode()+b"\0"+path.read_bytes()+b"\0")
    return digest.hexdigest()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--config", type=Path)
    source.add_argument("--from-report", type=Path, help="derive B1.7 diagnostics from an existing summary.json")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--plots", action="store_true")
    parser.add_argument("--hash-artifact", action="store_true", help="stream full artifact SHA-256")
    args = parser.parse_args(argv)
    if args.output.exists():
        parser.error("output directory already exists; choose a new directory")
    if args.from_report is not None:
        if args.hash_artifact:
            parser.error("--hash-artifact applies only to --config evaluation")
        path = args.from_report.resolve()
        raw = path.read_bytes()
        digest = hashlib.sha256(raw).hexdigest()
        previous = json.loads(raw)
        del raw
        options = previous["options"]
        report = refine_report(previous, band_edges=options.get("spectral_band_edges", DEFAULT_BANDS),
                               relative_floor=options.get("descriptor_relative_floor", DEFAULT_FLOOR))
        report["refinement_provenance"] = dict(input_report_path=str(path), input_report_sha256=digest,
            input_protocol=previous["protocol"], package_source_sha256=_source_digest(),
            python=platform.python_version(), numpy=np.__version__,
            qualification="report-only postprocessing; original field inputs were not reread or revalidated")
        output = write_report(report, args.output, plots=args.plots)
        print(f"Refined saved report: {output}")
        return
    from .evaluation import BenchmarkOptions, evaluate_periodic_hit
    from .io import graphattention_populations, load_graphattention_case, read_avbp_mesh
    from .operators import qualify_periodic_cartesian

    config_path = args.config.resolve()
    raw = config_path.read_bytes()
    config = json.loads(raw)
    required = {"artifact", "manifest", "case_file", "mesh_file", "split", "endpoint_policy",
                "source_shape", "periodic_lengths_m", "mesh_order_provenance"}
    if not isinstance(config, dict) or required-set(config) or set(config)-required-{
            "options", "connectivity_indexing", "eos_file", "transport_file", "b45_campaign"}:
        parser.error("config must contain required inputs and optional options/connectivity_indexing/eos_file/transport_file/b45_campaign")
    paths = {key: (config_path.parent/Path(config[key]).expanduser()).resolve()
             for key in ("artifact", "manifest", "case_file", "mesh_file")}
    initial = {key: (path.stat().st_size, path.stat().st_mtime_ns) for key, path in paths.items()}
    options = BenchmarkOptions(**config.get("options", {}))
    campaign = None
    if "b45_campaign" in config:
        from .b45_campaign import nested_campaign_config
        if not options.enable_b2:
            parser.error("b45_campaign requires options.enable_b2=true")
        try:
            campaign = nested_campaign_config(config["b45_campaign"])
        except ValueError as exc:
            parser.error(str(exc))
    policy = config["endpoint_policy"]
    case = load_graphattention_case(paths["case_file"])
    expected_configuration_hashes = {}
    if "eos_file" in config:
        if not options.enable_b2:
            parser.error("eos_file requires options.enable_b2=true")
        from .io.avbp_thermodynamics import configure_eos

        path = (config_path.parent/Path(config["eos_file"]).expanduser()).resolve()
        paths["eos_file"] = path
        initial["eos_file"] = (path.stat().st_size, path.stat().st_mtime_ns)
        eos_raw = path.read_bytes()
        expected_configuration_hashes["eos_file"] = hashlib.sha256(eos_raw).hexdigest()
        case = configure_eos(case, json.loads(eos_raw), base_dir=path.parent)
        if "eos_source" in case.metadata:
            source = case.metadata["eos_source"]
            db = Path(source["path"])
            paths["eos_species_database"] = db
            initial["eos_species_database"] = (db.stat().st_size, db.stat().st_mtime_ns)
            expected_configuration_hashes["eos_species_database"] = source["sha256"]
    if "transport_file" in config:
        if not options.enable_b3:
            parser.error("transport_file requires options.enable_b3=true")
        from .metrics.transport import configure_case_transport

        path = (config_path.parent/Path(config["transport_file"]).expanduser()).resolve()
        paths["transport_file"] = path
        initial["transport_file"] = (path.stat().st_size, path.stat().st_mtime_ns)
        transport_raw = path.read_bytes()
        expected_configuration_hashes["transport_file"] = hashlib.sha256(transport_raw).hexdigest()
        case = configure_case_transport(case, json.loads(transport_raw))
    native = read_avbp_mesh(paths["mesh_file"], mesh_id=str(paths["mesh_file"]),
        periodic_lengths=config["periodic_lengths_m"],
        connectivity_indexing=config.get("connectivity_indexing", "auto"))
    grid = qualify_periodic_cartesian(native, tuple(config["source_shape"]))
    reference, generated = graphattention_populations(paths["artifact"], mesh=grid.mesh_for(policy),
        case=case, manifest_path=paths["manifest"], population_id=paths["artifact"].stem,
        split=config["split"], mesh_order_provenance=config["mesh_order_provenance"])
    report = evaluate_periodic_hit(reference, generated, grid, reference_policy=policy,
                                   generated_policy=policy, options=options)
    if campaign is not None:
        from .b45_campaign import evaluate_b45_campaign
        report["b45"] = evaluate_b45_campaign(reference, generated, grid,
            reference_policy=policy, generated_policy=policy, **campaign)
    files = {}
    for key, path in paths.items():
        stat = path.stat()
        if (stat.st_size, stat.st_mtime_ns) != initial[key]:
            raise ValueError(f"input changed during evaluation: {path}")
        files[key] = dict(path=str(path), size_bytes=stat.st_size, mtime_ns=stat.st_mtime_ns,
                          sha256=_sha256(path) if key != "artifact" or args.hash_artifact else None)
        if key in expected_configuration_hashes and files[key]["sha256"] != expected_configuration_hashes[key]:
            raise ValueError(f"physical configuration input content changed during evaluation: {path}")
    report["run_provenance"] = dict(config=config, config_path=str(config_path),
        config_sha256=hashlib.sha256(raw).hexdigest(), files=files,
        python=platform.python_version(), numpy=np.__version__, package_source_sha256=_source_digest(),
        qualification="caller-supplied mesh/case/order; native-reference alignment and real-artifact parity are separate gates")
    output = write_report(report, args.output, plots=args.plots)
    print(f"Completed {report['reference']['count']} reference and {report['generated']['count']} generated snapshots: {output}")


if __name__ == "__main__":
    main()
