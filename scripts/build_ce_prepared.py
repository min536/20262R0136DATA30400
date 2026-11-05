"""Build private cross-encoder inputs (index arrays only) in token-cache row order.

Training: each training-partition query, its gold product and a Stage 1 BM25F negative pool (top-100 minus gold).
DEV/test: the top-k candidates of the S5-dense z-score order, rebuilt from the saved v2 scores and the AWS bi-encoder.
"""

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from reviewmatch.artifacts import read_json, source_fingerprint, write_json  # noqa: E402
from reviewmatch.data import sha256_file  # noqa: E402
from reviewmatch.dense_fusion import dense_cosines, load_dense, load_plan, zlinear_scores  # noqa: E402
from reviewmatch.lexical_rerank import rerank  # noqa: E402
from reviewmatch.preparation import load_frozen  # noqa: E402
from reviewmatch.token_cache import verify_tokens  # noqa: E402


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--baseline", required=True)
    parser.add_argument("--tokens", type=Path, required=True)
    parser.add_argument("--stage1", type=Path, required=True)
    parser.add_argument("--fusion-run", type=Path, required=True)
    parser.add_argument("--plan", type=Path, default=Path("configs/aws_cross_encoder.json"))
    parser.add_argument("--negative-pool", type=int, default=100)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    plan = read_json(args.plan)
    depth = plan["candidates"]["depth"]
    args.output.mkdir(parents=True, exist_ok=False)

    dataset, split, training, validation = load_frozen(args.data_dir, args.baseline)
    token_manifest = verify_tokens(args.tokens)
    if token_manifest["dataset"] != dataset.manifest():
        raise ValueError("Token cache was built from different data")
    token_query_row = {qid: i for i, qid in enumerate(token_manifest["query_ids"])}
    token_catalog_row = {cid: i for i, cid in enumerate(token_manifest["catalog_ids"])}
    item_ids = [item["item_id"] for item in dataset.catalog]
    to_token = np.asarray([token_catalog_row[cid] for cid in item_ids], dtype=np.int64)  # Stage 5 catalog position -> token row
    positions = {cid: i for i, cid in enumerate(item_ids)}

    # Training groups from label-free Stage 1 BM25F candidates.
    if read_json(args.stage1 / "candidates_train_query_ids.json") != [row["query_id"] for row in training]:
        raise ValueError("Stage 1 train candidates use a different query order")
    stage1 = np.load(args.stage1 / "candidates_top200_train.npy", allow_pickle=False)[:, : args.negative_pool].astype(np.int64)
    train_gold = np.asarray([positions[row["item_id"]] for row in training])
    pool = np.full((len(training), args.negative_pool - 1), -1, dtype=np.int64)
    for i, (row, gold) in enumerate(zip(stage1, train_gold)):
        kept = row[row != gold][: args.negative_pool - 1]
        pool[i, : len(kept)] = to_token[kept]
    arrays = {
        "train_query_rows": np.asarray([token_query_row[row["query_id"]] for row in training], dtype=np.int32),
        "train_gold_rows": to_token[train_gold].astype(np.int32),
        "train_negative_pool": pool.astype(np.int32),
    }

    # DEV/test candidates: the S5-dense order with the weight used for its test predictions.
    summary = read_json(args.fusion_run / "summary.json")
    inputs = read_json(args.fusion_run / "inputs.json")
    if summary["state"] != "complete" or summary["selected"] != "F2_zlinear":
        raise ValueError("Expected a complete fusion run that selected the z-score fusion")
    weight = summary["selected_test_parameter"]["dense_weight"]
    fusion_plan = inputs["plan"]
    saved = np.load(Path(fusion_plan["inputs"]["rerank_run"]) / "candidate_scores.npz", allow_pickle=False)
    if sha256_file(Path(fusion_plan["inputs"]["rerank_run"]) / "candidate_scores.npz") != inputs["candidate_scores_sha256"]:
        raise ValueError("Candidate scores differ from those the fusion run used")
    sets = {"dev": ("validation", validation), "test": ("test", dataset.test)}
    query_ids = {key: [row["query_id"] for row in rows] for key, (_, rows) in sets.items()}
    catalog_vectors, query_vectors, dense_record = load_dense(fusion_plan, item_ids, query_ids)
    if dense_record["feature_sha256"] != inputs["dense"]["feature_sha256"]:
        raise ValueError("Dense features differ from those the fusion run used")
    checks = {}
    for key, (name, rows) in sets.items():
        if list(saved[f"{name}_query_ids"]) != query_ids[key]:
            raise ValueError(f"Saved {name} query order differs")
        candidates = saved[f"{name}_candidates"].astype(np.int64)
        fused = zlinear_scores(saved[f"{name}_scores"].astype(np.float64), dense_cosines(query_vectors[key], catalog_vectors, candidates), weight)
        ordered = rerank(fused, candidates)[:, :depth]
        arrays[f"{key}_query_rows"] = np.asarray([token_query_row[q] for q in query_ids[key]], dtype=np.int32)
        arrays[f"{key}_candidate_rows"] = to_token[ordered].astype(np.int32)
        if key == "dev":
            gold = np.asarray([positions[row["item_id"]] for row in rows])
            arrays["dev_gold_rows"] = to_token[gold].astype(np.int32)
            hits = (ordered == gold[:, None])
            checks = {"pool_order_hits_at_10": int(hits[:, :10].any(axis=1).sum()), f"pool_recall_at_{depth}": float(hits.any(axis=1).mean())}
    grid = {entry["parameter"]["dense_weight"]: entry["hits_at_10"] for entry in read_json(args.fusion_run / "dev_evaluation.json")["methods"]["F2_zlinear"]["in_sample_grid"]}
    if checks["pool_order_hits_at_10"] != grid[weight]:
        raise ValueError("Rebuilt S5-dense order does not reproduce the recorded DEV hits")

    for name, value in arrays.items():
        np.save(args.output / f"{name}.npy", value, allow_pickle=False)
    files = {f"{name}.npy": sha256_file(args.output / f"{name}.npy") for name in arrays}
    write_json(args.output / "preparation_manifest.json", {
        "complete": True, "kind": "cross_encoder_inputs", "data": dataset.manifest(), "token_cache_identity": token_manifest["cache_identity"],
        "candidate_depth": depth, "negative_pool": args.negative_pool - 1, "dense_weight": weight,
        "sources": {"stage1_train_candidates_sha256": sha256_file(args.stage1 / "candidates_top200_train.npy"), "fusion_summary_sha256": sha256_file(args.fusion_run / "summary.json"),
                    "candidate_scores_sha256": inputs["candidate_scores_sha256"], "dense_feature_sha256": dense_record["feature_sha256"], "source_fingerprint": source_fingerprint()["sha256"]},
        "counts": {name: list(value.shape) for name, value in arrays.items()}, "dev_checks": checks,
        "privacy": "Index arrays derived from the course data and DEV labels; keep private, never commit or send to an LLM",
        "artifact_sha256": files,
    })
    print({"output": str(args.output), **checks, "negative_pool_min_valid": int((pool >= 0).sum(axis=1).min())})


if __name__ == "__main__":
    main()
