import argparse
import importlib.util
import json
import math
import os
from pathlib import Path
import sys
import tempfile
import time
import zipfile

import numpy as np

from .artifacts import PROJECT_ROOT, environment_snapshot, read_json, seed_everything, source_fingerprint, write_json
from .bm25 import BM25Index
from .data import load_dataset, sha256_file
from .metrics import evaluate_retrieval
from .predictions import read_predictions, validate_prediction_file, write_predictions
from .split import make_split
from .text import TOKENIZER_VERSION, combine_metadata, combine_reviews


DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "bm25.json"


def load_config(path):
    config = read_json(path)
    required = {"method", "seed", "validation_fraction", "top_k", "batch_size", "k1", "b", "preprocessing"}
    if not isinstance(config, dict) or set(config) != required or config["method"] != "bm25":
        raise ValueError("Unsupported or incomplete BM25 config")
    for key in ("seed", "top_k", "batch_size"):
        if not isinstance(config[key], int) or isinstance(config[key], bool):
            raise ValueError(f"Config {key} must be an integer")
    if not 0 <= config["seed"] < 2 ** 32 or config["top_k"] != 10 or not 1 <= config["batch_size"] <= 256:
        raise ValueError("Invalid seed, top_k (must be 10), or batch_size (1..256)")
    fraction = config["validation_fraction"]
    if not isinstance(fraction, (int, float)) or isinstance(fraction, bool) or not math.isfinite(fraction) or not 0 < fraction < 1:
        raise ValueError("Invalid validation fraction")
    BM25Index(k1=config["k1"], b=config["b"])
    preprocessing = config["preprocessing"]
    expected = {
        "version": TOKENIZER_VERSION,
        "catalog_fields": ["title", "store", "features", "description"],
        "review_aggregation": "concatenate_all_five",
        "query_term_weighting": "raw_count",
        "stopwords": False,
        "stemming": False,
    }
    if preprocessing != expected:
        raise ValueError("Config preprocessing does not match the implemented baseline")
    return config


def _ordered_validation(dataset, split):
    expected = {row["query_id"] for row in dataset.train}
    training = split["train_query_ids"]
    validation = split["validation_query_ids"]
    if len(set(training)) != len(training) or len(set(validation)) != len(validation):
        raise ValueError("Duplicate query ID within saved split")
    if set(training) & set(validation) or set(training) | set(validation) != expected:
        raise ValueError("Saved split does not partition training queries")
    by_id = {row["query_id"]: row for row in dataset.train}
    training_items = {by_id[query_id]["item_id"] for query_id in training}
    validation_items = {by_id[query_id]["item_id"] for query_id in validation}
    if training_items & validation_items or not training or not validation:
        raise ValueError("Saved split must be nonempty and item-disjoint")
    return [by_id[query_id] for query_id in validation]


def _predict(index, instances, path, config, label):
    query_ids = []
    rows = []
    batch_size = config["batch_size"]
    for start in range(0, len(instances), batch_size):
        batch = instances[start:start + batch_size]
        indices, _ = index.search([combine_reviews(record) for record in batch], top_k=10, batch_size=batch_size)
        rows.extend([[index.item_ids[position] for position in row] for row in indices])
        query_ids.extend(record["query_id"] for record in batch)
        if start == 0 or (start // batch_size + 1) % 100 == 0:
            print(f"{label}: {len(query_ids)}/{len(instances)} queries", flush=True)
    write_predictions(path, query_ids, rows, index.item_ids)
    return rows


def _snapshot_code(path, fingerprint):
    with zipfile.ZipFile(path, "x", compression=zipfile.ZIP_DEFLATED) as archive:
        for relative in fingerprint["files"]:
            archive.write(PROJECT_ROOT / relative, relative)
        for relative in ("README.md", "docs/AWS_HANDOFF.md", "docs/PROTOCOL.md", ".gitignore"):
            archive.write(PROJECT_ROOT / relative, relative)


def run_baseline(args):
    start = time.perf_counter()
    config = load_config(args.config)
    dataset = load_dataset(args.data_dir, expected_counts=not args.allow_small_data)
    if len(dataset.catalog) < 10:
        raise ValueError("At least ten catalog products are required")
    run_dir = Path(args.run_dir).resolve()
    run_dir.mkdir(parents=True, exist_ok=False)
    environment = environment_snapshot()
    source = source_fingerprint()
    manifest = {
        "schema_version": 1,
        "config": config,
        "dataset": dataset.manifest(),
        "source": source,
        "environment": environment,
        "official_counts_enforced": not args.allow_small_data,
        "seeding": seed_everything(config["seed"]),
        "method_requires_training": False,
        "runtime_llm_api_calls": 0,
        "execution_device": "cpu",
    }
    status = {"state": "running", "stage": "prepare"}
    write_json(run_dir / "status.json", status)
    try:
        write_json(run_dir / "manifest.json", manifest)
        write_json(run_dir / "config.json", config)
        _snapshot_code(run_dir / "source_snapshot.zip", source)
        split = make_split(dataset.train, config["seed"], config["validation_fraction"])
        split["source_train_sha256"] = manifest["dataset"]["files"]["train_gold.json"]["sha256"]
        write_json(run_dir / "split.json", split)
        validation = _ordered_validation(dataset, split)
        print(f"Data validated: catalog={len(dataset.catalog)}, train_split={len(split['train_query_ids'])}, validation={len(validation)}, test={len(dataset.test)}", flush=True)
        status["stage"] = "build_index"
        write_json(run_dir / "status.json", status)
        index = BM25Index(config["k1"], config["b"]).fit(
            [combine_metadata(item) for item in dataset.catalog], [item["item_id"] for item in dataset.catalog]
        )
        index.save(run_dir / "index")
        print(f"Index saved: {len(index.item_ids)} products, {len(index.vocabulary)} terms", flush=True)
        status["stage"] = "validation"
        write_json(run_dir / "status.json", status)
        predictions = _predict(index, validation, run_dir / "validation_predictions.csv", config, "validation")
        metrics = evaluate_retrieval(predictions, [row["item_id"] for row in validation])
        write_json(run_dir / "validation_metrics.json", metrics)
        print(f"Local validation Recall@10={metrics['recall_at_10']:.6f}", flush=True)
        status["stage"] = "test_predictions"
        write_json(run_dir / "status.json", status)
        _predict(index, dataset.test, run_dir / "test_predictions.csv", config, "test")
        if dataset.manifest() != manifest["dataset"] or source_fingerprint() != source:
            raise ValueError("Source data or implementation changed during the run")
        files = ["manifest.json", "config.json", "split.json", "validation_predictions.csv", "validation_metrics.json", "test_predictions.csv", "index/metadata.json", "index/weights.npz", "source_snapshot.zip"]
        summary = {
            "state": "complete",
            "method": "bm25",
            "validation_metrics": metrics,
            "catalog_size": len(index.item_ids),
            "test_query_count": len(dataset.test),
            "elapsed_seconds": round(time.perf_counter() - start, 3),
            "artifact_sha256": {name: sha256_file(run_dir / name) for name in files},
            "kaggle_score": None,
            "kaggle_submitted": False,
            "gpu_stage_executed": False,
            "runtime_llm_api_calls": 0,
        }
        write_json(run_dir / "summary.json", summary)
        write_json(run_dir / "status.json", {"state": "complete", "stage": "complete"})
        print(json.dumps({"state": "complete", "local_validation": metrics, "test_rows": len(dataset.test)}, sort_keys=True), flush=True)
    except Exception as error:
        write_json(run_dir / "status.json", {"state": "failed", "stage": status["stage"], "error_type": type(error).__name__})
        raise


def verify_run(args):
    run_dir = Path(args.run_dir).resolve()
    if not run_dir.is_dir():
        raise ValueError("Run directory does not exist")
    write_json(run_dir / "verification.json", {"valid": False, "state": "checking"})
    manifest = read_json(run_dir / "manifest.json")
    config = load_config(run_dir / "config.json")
    summary = read_json(run_dir / "summary.json")
    if read_json(run_dir / "status.json").get("state") != "complete" or summary.get("state") != "complete":
        raise ValueError("Only completed runs can be verified")
    if config != manifest["config"] or source_fingerprint() != manifest["source"]:
        raise ValueError("Config or implementation fingerprint does not match the saved run")
    dataset = load_dataset(args.data_dir, expected_counts=manifest["official_counts_enforced"])
    if dataset.manifest() != manifest["dataset"]:
        raise ValueError("Data fingerprint does not match the saved run")
    for name, digest in summary["artifact_sha256"].items():
        if sha256_file(run_dir / name) != digest:
            raise ValueError("A run artifact checksum does not match")
    split = read_json(run_dir / "split.json")
    if split["source_train_sha256"] != manifest["dataset"]["files"]["train_gold.json"]["sha256"]:
        raise ValueError("Split is not bound to the training source")
    expected_split = make_split(dataset.train, config["seed"], config["validation_fraction"])
    if any(split[key] != value for key, value in expected_split.items()):
        raise ValueError("Saved split differs from the reproducible split")
    validation = _ordered_validation(dataset, split)
    catalog_ids = [item["item_id"] for item in dataset.catalog]
    for label, instances in (("validation", validation), ("test", dataset.test)):
        validate_prediction_file(run_dir / f"{label}_predictions.csv", [row["query_id"] for row in instances], catalog_ids)
    _, _, validation_predictions = read_predictions(run_dir / "validation_predictions.csv")
    recomputed_metrics = evaluate_retrieval(validation_predictions, [row["item_id"] for row in validation])
    if recomputed_metrics != read_json(run_dir / "validation_metrics.json") or recomputed_metrics != summary["validation_metrics"]:
        raise ValueError("Saved metrics do not match validation predictions")
    index = BM25Index.load(run_dir / "index")
    if index.item_ids != catalog_ids or index.k1 != config["k1"] or index.b != config["b"]:
        raise ValueError("Saved index does not match the full catalog/config")
    reproduced = []
    if args.recompute:
        with tempfile.TemporaryDirectory(prefix="reviewmatch-verify-", dir=run_dir.parent) as directory:
            for label, instances in (("validation", validation), ("test", dataset.test)):
                path = Path(directory) / f"{label}.csv"
                _predict(index, instances, path, config, f"recompute-{label}")
                if sha256_file(path) != sha256_file(run_dir / f"{label}_predictions.csv"):
                    raise ValueError("Reloaded index does not reproduce saved predictions")
                reproduced.append(label)
    result = {
        "valid": True,
        "artifact_checksums_verified": len(summary["artifact_sha256"]),
        "full_catalog_size": len(catalog_ids),
        "validation_queries": len(validation),
        "test_queries": len(dataset.test),
        "recomputed_prediction_files": reproduced,
        "environment": environment_snapshot(),
    }
    write_json(run_dir / "verification.json", result)
    print(json.dumps({key: value for key, value in result.items() if key != "environment"}, sort_keys=True), flush=True)


def preflight(args):
    result = {"environment": environment_snapshot(), "cuda_available": False, "cuda_device_count": 0, "seed": 42}
    if importlib.util.find_spec("torch") is not None:
        import torch
        result["cuda_available"] = bool(torch.cuda.is_available())
        result["cuda_device_count"] = torch.cuda.device_count()
        if result["cuda_available"]:
            result["cuda_devices"] = [{"name": torch.cuda.get_device_properties(i).name, "total_memory_bytes": torch.cuda.get_device_properties(i).total_memory} for i in range(torch.cuda.device_count())]
        result["seeding"] = seed_everything(42)
    if args.output:
        path = Path(args.output)
        if path.exists():
            raise FileExistsError("Preflight output exists")
        write_json(path, result)
    print(json.dumps(result, sort_keys=True), flush=True)
    if args.require_cuda and not result["cuda_available"]:
        raise RuntimeError("CUDA is not available in the current runtime")


def main(argv=None):
    parser = argparse.ArgumentParser(prog="reviewmatch")
    commands = parser.add_subparsers(dest="command", required=True)
    for name, function in (("run", run_baseline), ("verify", verify_run)):
        command = commands.add_parser(name)
        command.add_argument("--data-dir", type=Path, default=Path(os.environ.get("REVIEWMATCH_DATA_DIR", PROJECT_ROOT.parent / "project_release")))
        command.add_argument("--run-dir", type=Path, required=True)
        if name == "run":
            command.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
            command.add_argument("--allow-small-data", action="store_true")
        else:
            command.add_argument("--recompute", action="store_true")
        command.set_defaults(function=function)
    command = commands.add_parser("preflight")
    command.add_argument("--require-cuda", action="store_true")
    command.add_argument("--output", type=Path)
    command.set_defaults(function=preflight)
    args = parser.parse_args(argv)
    try:
        args.function(args)
    except (ValueError, TypeError, OSError, RuntimeError, KeyError) as error:
        if args.command == "verify" and Path(args.run_dir).is_dir():
            write_json(Path(args.run_dir) / "verification.json", {"valid": False, "state": "failed", "error_type": type(error).__name__})
        print(f"Error ({type(error).__name__}): {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
