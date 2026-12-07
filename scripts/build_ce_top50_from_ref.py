"""Build a depth-50 cross-encoder preparation folder for a new token cache using fixed ref 59331000 pre-CSLS top-50.

Pre-registered §8.3 / §8.9 rule:
  - DEV top-50 = ref 59331000 pre-CSLS OOF top-50 from 200-candidate matrix (stable argsort)
  - Test top-50 = ref 59331000 pre-CSLS 5-fold mean top-50 from 200-candidate matrix (stable argsort)
  - Train queries / gold / BM25F top-99 negatives = exact unchanged prepared/ce_20261106_d100 remapped by ID.
"""

import argparse
import csv
import hashlib
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from reviewmatch.artifacts import read_json, source_fingerprint, write_json  # noqa: E402
from reviewmatch.data import sha256_file  # noqa: E402
from reviewmatch.token_cache import verify_tokens  # noqa: E402


def verify_prep_folder(folder):
    folder = Path(folder)
    manifest = read_json(folder / "preparation_manifest.json")
    for name, digest in manifest["artifact_sha256"].items():
        if sha256_file(folder / name) != digest:
            raise ValueError(f"Prepared artifact checksum mismatch: {folder / name}")
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--source-tokens", type=Path, default=Path("prepared/tokens_20261102_clean"))
    parser.add_argument("--base-d100", type=Path, default=Path("prepared/ce_20261106_d100"))
    parser.add_argument("--extra-d100", type=Path, default=Path("prepared/ce_20261107_bert_extra100"))
    parser.add_argument("--p3c-extra-dir", type=Path, default=Path("runs/p3c_extra_diag_20261202"))
    parser.add_argument("--ref-scores-npz", type=Path, default=Path("runs/eval_p3b_k100_plus_a2_20261204/scores.npz"))
    parser.add_argument("--ref-csv", type=Path, default=Path("submissions/candidates_20261204/p3b_k100_plus_a2/2024320196_final.csv"))
    parser.add_argument("--depth", type=int, default=50)
    parser.add_argument("--target-tokens", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    src_tok = verify_tokens(args.source_tokens)
    dst_tok = verify_tokens(args.target_tokens)
    base_manifest = verify_prep_folder(args.base_d100)
    extra_manifest = verify_prep_folder(args.extra_d100)
    if src_tok["dataset"] != dst_tok["dataset"]:
        raise ValueError("Source and target token caches differ in release dataset")
    if base_manifest["token_cache_identity"] != src_tok["cache_identity"] or extra_manifest["token_cache_identity"] != src_tok["cache_identity"]:
        raise ValueError("Source CE preparation folders do not match source token cache")

    dst_q_map = {qid: i for i, qid in enumerate(dst_tok["query_ids"])}
    dst_c_map = {cid: i for i, cid in enumerate(dst_tok["catalog_ids"])}
    q_remap = np.asarray([dst_q_map[qid] for qid in src_tok["query_ids"]], dtype=np.int32)
    c_remap = np.asarray([dst_c_map[cid] for cid in src_tok["catalog_ids"]], dtype=np.int32)

    def remap_catalog(arr):
        out = np.full(arr.shape, -1, dtype=np.int32)
        valid = arr >= 0
        out[valid] = c_remap[arr[valid]]
        return out

    base_arrays = {name: np.load(args.base_d100 / f"{name}.npy", allow_pickle=False) for name in (
        "train_query_rows", "train_gold_rows", "train_negative_pool",
        "dev_query_rows", "dev_candidate_rows", "dev_gold_rows",
        "test_query_rows", "test_candidate_rows",
    )}
    extra50_dev_u50 = np.load(args.extra_d100 / "dev_candidate_rows.npy", allow_pickle=False)[:, :50]
    extra50_test_u50 = np.load(args.extra_d100 / "test_candidate_rows.npy", allow_pickle=False)[:, :50]
    p3c_dev_50 = np.load(args.p3c_extra_dir / "dev_extra50_rows.npy", allow_pickle=False).astype(np.int32)
    p3c_test_50 = np.load(args.p3c_extra_dir / "test_extra50_rows.npy", allow_pickle=False).astype(np.int32)

    # 200-candidate matrices in source catalog index space (identical to build_p3_final_submission.py)
    dev_cand200 = np.concatenate([base_arrays["dev_candidate_rows"], extra50_dev_u50, p3c_dev_50], axis=1)
    test_cand200 = np.concatenate([base_arrays["test_candidate_rows"], extra50_test_u50, p3c_test_50], axis=1)
    for label, mat in (("dev_200", dev_cand200), ("test_200", test_cand200)):
        if (mat < 0).any() or (np.diff(np.sort(mat, axis=1), axis=1) <= 0).any():
            raise ValueError(f"{label}: invalid or duplicate catalog IDs")

    # Cross-check test_cand200 against ref 59331000 submitted CSV (19,858/19,858)
    src_cat_ids = src_tok["catalog_ids"]
    src_q_ids = src_tok["query_ids"]
    with open(args.ref_csv, newline="", encoding="utf-8") as f:
        ref_rows = list(csv.reader(f))[1:]
    assert len(ref_rows) == 19858
    test_q_expected = [src_q_ids[i] for i in base_arrays["test_query_rows"]]
    assert [r[0] for r in ref_rows] == test_q_expected, "Test query order mismatch vs ref CSV"
    src_c_map = {cid: i for i, cid in enumerate(src_cat_ids)}
    for qi, r in enumerate(ref_rows):
        row_set = set(int(x) for x in test_cand200[qi])
        for item_id in r[1:]:
            if src_c_map[item_id] not in row_set:
                raise ValueError(f"Ref CSV item not in test_cand200 at query {qi}")

    # Select exact fixed pre-CSLS top-K columns from ref 59331000
    ref_npz = np.load(args.ref_scores_npz, allow_pickle=False)
    dev_ref_scores = ref_npz["dev_scores"].astype(np.float64)
    test_ref_scores = ref_npz["test_scores"].mean(axis=0).astype(np.float64)
    assert dev_ref_scores.shape == (4000, 200) and test_ref_scores.shape == (19858, 200)

    k = int(args.depth)
    dev_top_cols = np.argsort(-dev_ref_scores, axis=1, kind="stable")[:, :k].astype(np.int32)
    test_top_cols = np.argsort(-test_ref_scores, axis=1, kind="stable")[:, :k].astype(np.int32)

    dev_cands = remap_catalog(np.take_along_axis(dev_cand200, dev_top_cols, axis=1))
    test_cands = remap_catalog(np.take_along_axis(test_cand200, test_top_cols, axis=1))
    for label, mat in (("dev_top", dev_cands), ("test_top", test_cands)):
        if (mat < 0).any() or (np.diff(np.sort(mat, axis=1), axis=1) <= 0).any():
            raise ValueError(f"{label}: invalid or duplicate catalog IDs")

    train_gold = remap_catalog(base_arrays["train_gold_rows"])
    train_neg = remap_catalog(base_arrays["train_negative_pool"])
    if (train_neg == train_gold[:, None]).any():
        raise ValueError("Train negative pool contains gold product")
    dev_gold = remap_catalog(base_arrays["dev_gold_rows"])
    dev_in_top = int((dev_cands == dev_gold[:, None]).any(axis=1).sum())

    out_arrays = {
        "train_query_rows": q_remap[base_arrays["train_query_rows"]],
        "train_gold_rows": train_gold,
        "train_negative_pool": train_neg,
        "dev_query_rows": q_remap[base_arrays["dev_query_rows"]],
        "dev_candidate_rows": dev_cands,
        "dev_gold_rows": dev_gold,
        "test_query_rows": q_remap[base_arrays["test_query_rows"]],
        "test_candidate_rows": test_cands,
        "dev_top50_cols": dev_top_cols,
        "test_top50_cols": test_top_cols,
    }
    args.output.mkdir(parents=True, exist_ok=False)
    for name, value in out_arrays.items():
        np.save(args.output / f"{name}.npy", value.astype(np.int32), allow_pickle=False)
    files = {f"{name}.npy": sha256_file(args.output / f"{name}.npy") for name in out_arrays}
    manifest = {
        "complete": True,
        "kind": f"cross_encoder_inputs_ref59331000_top{k}",
        "data": dst_tok["dataset"],
        "token_cache_identity": dst_tok["cache_identity"],
        "candidate_depth": k,
        "negative_pool": int(train_neg.shape[1]),
        "sources": {
            "source_token_cache_identity": src_tok["cache_identity"],
            "base_d100_manifest_sha256": sha256_file(args.base_d100 / "preparation_manifest.json"),
            "extra_d100_manifest_sha256": sha256_file(args.extra_d100 / "preparation_manifest.json"),
            "ref_scores_npz_sha256": sha256_file(args.ref_scores_npz),
            "ref_csv_sha256": sha256_file(args.ref_csv),
            "source_fingerprint": source_fingerprint()["sha256"],
        },
        "counts": {name: list(value.shape) for name, value in out_arrays.items()},
        "dev_checks": {
            f"pool_gold_hits_at_{k}": dev_in_top,
            f"pool_recall_at_{k}": dev_in_top / len(dev_gold),
            "dev_extra50_share": round(float((dev_top_cols >= 150).mean()), 4),
            "test_extra50_share": round(float((test_top_cols >= 150).mean()), 4),
        },
        "privacy": "Index arrays derived from course data and DEV labels; keep private, never commit or send to an LLM",
        "artifact_sha256": files,
    }
    write_json(args.output / "preparation_manifest.json", manifest)
    print(manifest["dev_checks"])
    print("Wrote:", args.output)


if __name__ == "__main__":
    main()
