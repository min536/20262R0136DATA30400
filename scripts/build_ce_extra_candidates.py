"""Extra cross-encoder candidates from the BERT bi-encoder, as a private index folder the cross-encoder queue can score.

The cross-encoder scored the top 100 of the S5-dense order, which lies inside the Stage 1 BM25F top-200 pool; 530 DEV gold
products are outside those 100 and 491 outside the pool, so no reranking can reach them. For every DEV and test query this
script takes the first K catalog items of the full-catalog bi-encoder order (bert_top2 mean vectors, dot product, ties by
lower catalog position) that are not already in the scored top-100. The rule uses no labels and is the same for DEV and
test; DEV labels are read only for the recorded check. Train arrays are copied unchanged from the base folder because the
queue loads them (a score-only trial does not train).

  .venv-rerank/bin/python scripts/build_ce_extra_candidates.py --data-dir ../project_release --baseline runs/bm25_baseline_20261028 \
    --tokens prepared/tokens_20261102_clean --base prepared/ce_20261106_d100 --fusion-run runs/stage5_dense_fusion_20261105 \
    --extra 100 --output prepared/ce_20261107_bert_extra100
"""

import argparse
from pathlib import Path
import shutil
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from reviewmatch.artifacts import read_json, source_fingerprint, write_json  # noqa: E402
from reviewmatch.ce_fusion import bi_encoder_extras, top_candidates, verified_preparation  # noqa: E402
from reviewmatch.data import sha256_file  # noqa: E402
from reviewmatch.dense_fusion import dense_cosines, load_dense  # noqa: E402
from reviewmatch.preparation import load_frozen  # noqa: E402
from reviewmatch.token_cache import verify_tokens  # noqa: E402

COPIED = ("train_query_rows.npy", "train_gold_rows.npy", "train_negative_pool.npy", "dev_query_rows.npy", "dev_gold_rows.npy", "test_query_rows.npy")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--baseline", required=True)
    parser.add_argument("--tokens", type=Path, required=True)
    parser.add_argument("--base", type=Path, required=True, help="cross-encoder inputs whose top-100 candidates were scored")
    parser.add_argument("--fusion-run", type=Path, required=True)
    parser.add_argument("--extra", type=int, default=100)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    base = verified_preparation(args.base)
    if base.get("kind") != "cross_encoder_inputs":
        raise ValueError("The base folder must be the scored cross-encoder inputs")
    dataset, split, training, validation = load_frozen(args.data_dir, args.baseline)
    token_manifest = verify_tokens(args.tokens)
    if token_manifest["cache_identity"] != base["token_cache_identity"] or token_manifest["dataset"] != dataset.manifest():
        raise ValueError("Token cache differs from the one the base inputs use")
    token_row = {cid: i for i, cid in enumerate(token_manifest["catalog_ids"])}
    item_ids = [item["item_id"] for item in dataset.catalog]
    to_token = np.asarray([token_row[cid] for cid in item_ids], dtype=np.int64)

    summary, inputs = read_json(args.fusion_run / "summary.json"), read_json(args.fusion_run / "inputs.json")
    weight = summary["selected_test_parameter"]["dense_weight"]
    if weight != base["dense_weight"]:
        raise ValueError("The fusion run's weight differs from the one the base candidates used")
    rerank_run = Path(inputs["plan"]["inputs"]["rerank_run"])
    if sha256_file(rerank_run / "candidate_scores.npz") != inputs["candidate_scores_sha256"]:
        raise ValueError("Candidate scores differ from those the S5-dense run used")
    saved = np.load(rerank_run / "candidate_scores.npz", allow_pickle=False)
    sets = {"dev": ("validation", validation), "test": ("test", dataset.test)}
    query_ids = {key: [row["query_id"] for row in rows] for key, (_, rows) in sets.items()}
    catalog_vectors, query_vectors, dense_record = load_dense(inputs["plan"], item_ids, query_ids)

    args.output.mkdir(parents=True, exist_ok=False)
    arrays, checks = {}, {}
    positions = {cid: i for i, cid in enumerate(item_ids)}
    for key, (name, rows) in sets.items():
        pool = saved[f"{name}_candidates"].astype(np.int64)
        scored, _, _ = top_candidates(saved[f"{name}_scores"].astype(np.float64), dense_cosines(query_vectors[key], catalog_vectors, pool), pool, weight, base["candidate_depth"])
        if not np.array_equal(to_token[scored], np.load(args.base / f"{key}_candidate_rows.npy")):
            raise ValueError(f"Rebuilt {key} top-{base['candidate_depth']} differs from the base candidates")
        extras = bi_encoder_extras(query_vectors[key], catalog_vectors, scored, args.extra)
        if any(len(set(row.tolist())) != args.extra for row in extras):
            raise ValueError("Extra candidates repeat within a query")
        arrays[f"{key}_candidate_rows"] = to_token[extras].astype(np.int32)
        in_pool = np.asarray([np.isin(extras[i], pool[i]).mean() for i in range(len(extras))])
        checks[key] = {"extras_in_stage1_pool_share": float(in_pool.mean())}
        if key == "dev":
            gold = np.asarray([positions[row["item_id"]] for row in rows])
            in_scored = (scored == gold[:, None]).any(axis=1)
            added = {k: int(((extras[:, :k] == gold[:, None]).any(axis=1) & ~in_scored).sum()) for k in sorted({25, 50, args.extra // 2, args.extra})}
            checks[key].update({"gold_in_scored_top": int(in_scored.sum()), "gold_added_by_first_k_extras": added,
                                "gold_in_union": int(in_scored.sum()) + added[args.extra], "queries": len(gold)})

    for name, value in arrays.items():
        np.save(args.output / f"{name}.npy", value, allow_pickle=False)
    for name in COPIED:
        shutil.copyfile(args.base / name, args.output / name)
    files = {name: sha256_file(args.output / name) for name in sorted([f"{n}.npy" for n in arrays] + list(COPIED))}
    if any(files[name] != base["artifact_sha256"][name] for name in COPIED):
        raise ValueError("Copied arrays differ from the base folder")
    write_json(args.output / "preparation_manifest.json", {
        "complete": True, "kind": "cross_encoder_extra_candidates", "data": dataset.manifest(), "token_cache_identity": token_manifest["cache_identity"],
        "candidate_depth": args.extra, "negative_pool": base["negative_pool"], "dense_weight": weight,
        "rule": f"first {args.extra} items of the full-catalog bi-encoder order (bert_top2 mean, dot product, ties by lower catalog position) not in the scored S5-dense top-{base['candidate_depth']}",
        "sources": {"base_preparation_manifest_sha256": sha256_file(args.base / "preparation_manifest.json"), "dense_feature_sha256": dense_record["feature_sha256"],
                    "fusion_summary_sha256": sha256_file(args.fusion_run / "summary.json"), "candidate_scores_sha256": inputs["candidate_scores_sha256"],
                    "source_fingerprint": source_fingerprint()["sha256"]},
        "counts": {name.removesuffix(".npy"): list(np.load(args.output / name, mmap_mode="r").shape) for name in files}, "dev_checks": checks["dev"], "test_checks": checks["test"],
        "train_arrays": "copied unchanged from the base folder; a score-only trial does not read them",
        "privacy": "Index arrays derived from the course data and DEV labels; keep private, never commit or send to an LLM",
        "artifact_sha256": files,
    })
    print({"output": str(args.output), **checks})


if __name__ == "__main__":
    main()
