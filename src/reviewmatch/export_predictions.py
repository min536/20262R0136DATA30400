import argparse
from pathlib import Path

import numpy as np

from .artifacts import read_json, write_json
from .aws_queue import preparation_binding
from .batching import block_topk, reciprocal_rank_fusion
from .data import sha256_file
from .predictions import write_predictions


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--queue-dir", type=Path, required=True)
    parser.add_argument("--prepared", type=Path, required=True)
    parser.add_argument("--method", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--bm25-weight", type=float)
    args = parser.parse_args()
    preparation_binding(args.prepared)
    folder = args.queue_dir / "results" / args.method
    complete = read_json(folder / "complete.json")
    for name, digest in complete["artifact_sha256"].items():
        if sha256_file(folder / name) != digest:
            raise ValueError("Selected method artifact changed")
    config = complete["config"]
    if "variant" in config:
        feature_root = args.queue_dir / "features" / config["variant"]["id"]
        pool = config["pool"]
        query_path, product_path = feature_root / "queries" / f"{pool}.npy", feature_root / "catalog" / f"{pool}.npy"
        for group in ("queries", "catalog"):
            manifest = read_json(feature_root / group / "manifest.json")
            if sha256_file(feature_root / group / f"{pool}.npy") != manifest["artifact_sha256"][f"{pool}.npy"]:
                raise ValueError("Frozen embedding checksum mismatch")
    elif (folder / "queries.npy").exists():
        query_path, product_path = folder / "queries.npy", folder / "catalog.npy"
    else:
        query_path, product_path = folder / "features/queries/mean.npy", folder / "features/catalog/mean.npy"
    queries = np.load(query_path, mmap_mode="r", allow_pickle=False)
    products = np.load(product_path, mmap_mode="r", allow_pickle=False)
    query_ids = read_json(args.prepared / "query_ids.json")
    catalog_ids = read_json(args.prepared / "catalog_ids.json")
    positions = np.asarray([i for i, qid in enumerate(query_ids) if qid.startswith("TE")])
    if len(positions) != 19858:
        raise ValueError("Official test query IDs/count do not match")
    subset_ids = folder / "features/queries/query_ids.json"
    feature_ids = read_json(subset_ids) if subset_ids.exists() else query_ids
    feature_positions = {qid: i for i, qid in enumerate(feature_ids)}
    feature_test_positions = np.asarray([feature_positions[query_ids[i]] for i in positions])
    indices = block_topk(queries[feature_test_positions], products, k=100, query_batch=64)
    if args.bm25_weight is not None:
        bm25 = np.load(args.prepared / "bm25_top100.npy", mmap_mode="r", allow_pickle=False)
        indices = reciprocal_rank_fusion(bm25[positions], indices, args.bm25_weight)
    else:
        indices = indices[:, :10]
    rows = [[catalog_ids[i] for i in row] for row in indices]
    write_predictions(args.output, [query_ids[i] for i in positions], rows, catalog_ids)
    write_json(args.output.with_suffix(".receipt.json"), {"method": args.method, "source_method_sha256": sha256_file(folder / "complete.json"), "csv_sha256": sha256_file(args.output), "test_queries": len(rows), "bm25_weight": args.bm25_weight, "kaggle_submitted": False})
    print("Validated test CSV rows:", len(rows))


if __name__ == "__main__":
    main()
