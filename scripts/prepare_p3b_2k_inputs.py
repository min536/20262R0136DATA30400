"""Prepare private DeBERTa-v3-large P3-B 2k split-validation inputs (CPU only, no AWS/API).

Pre-registered design (docs/P4_DIRECTION_CLAUDE_20261204.md §25, §28, §30):
  - Split DEV (4,000) into H1 (2,000 train) and H2 (2,000 eval):
      400/400 per frozen fold, per-fold permutation via numpy.random.default_rng(20261206).
  - H1 negatives (2,000 x 99):
      Exact same Stage 1 BM25F top-100 minus gold mining used for P3-B training,
      applied to runs/stage1_lexical_v3_20261104/candidates_top200_validation.npy.
  - H2 scoring inputs (2,000 x 100):
      Exact same M3+CSLS(3, 0.35, median) top-100 mask columns used by P3-B DEV block.
  - Test placeholder arrays (19,858 x 100):
      Exact P3-B Test top-100 columns (unused under --dev-only, matches candidate_depth=100).
"""

import argparse
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "operations"))
sys.path.insert(0, str(ROOT / "src"))

from build_p3_final_submission import M3_SCORES_NPZ  # noqa: E402
from eval_p4_ranker_precheck import P3B_ORIG_COLS  # noqa: E402
from hubness_rerank_probe import Bank  # noqa: E402
from reviewmatch.artifacts import read_json, source_fingerprint, write_json  # noqa: E402
from reviewmatch.data import sha256_file  # noqa: E402
from reviewmatch.token_cache import verify_tokens  # noqa: E402
import u50_feature_eval as evaluation  # noqa: E402


SPLIT_SEED = 20261206
NEGATIVE_POOL_DEPTH = 100  # top-100 minus gold -> 99 negatives (identical to P3-B train)
H2_MASK_DEPTH = 100        # exact P3-B DEV top-100 mask


def verify_prep_folder(folder: Path):
    manifest = read_json(folder / "preparation_manifest.json")
    for name, digest in manifest["artifact_sha256"].items():
        if sha256_file(folder / name) != digest:
            raise ValueError(f"Prepared artifact checksum mismatch: {folder / name}")
    return manifest


def build_h1_h2_split(fold_of: np.ndarray, seed: int = SPLIT_SEED):
    """400/400 per frozen fold using a single numpy.random.default_rng(seed).permutation stream."""
    rng = np.random.default_rng(seed)
    h1_parts, h2_parts = [], []
    per_fold = {}
    for fold in sorted(np.unique(fold_of).tolist()):
        rows = np.flatnonzero(fold_of == fold)
        if len(rows) != 800:
            raise ValueError(f"Expected 800 queries in fold {fold}, got {len(rows)}")
        perm = rng.permutation(rows)
        h1_f = np.sort(perm[:400]).astype(np.int32)
        h2_f = np.sort(perm[400:]).astype(np.int32)
        h1_parts.append(h1_f)
        h2_parts.append(h2_f)
        per_fold[str(fold)] = {"h1": int(len(h1_f)), "h2": int(len(h2_f))}
    h1 = np.sort(np.concatenate(h1_parts)).astype(np.int32)
    h2 = np.sort(np.concatenate(h2_parts)).astype(np.int32)
    if len(h1) != 2000 or len(h2) != 2000:
        raise ValueError(f"Unexpected H1/H2 lengths: {len(h1)}, {len(h2)}")
    if len(set(h1.tolist()) & set(h2.tolist())) != 0:
        raise ValueError("H1 and H2 overlap")
    if not np.array_equal(np.sort(np.concatenate([h1, h2])), np.arange(len(fold_of), dtype=np.int32)):
        raise ValueError("H1 union H2 does not cover DEV 0..3999")
    return h1, h2, per_fold


def compute_p3b_dev_top100_cols(fold_of: np.ndarray, dev_cand_150: np.ndarray):
    """Exact M3+CSLS(k=3, lam=0.35, pad='median') top-100 mask columns used by P3-B DEV block."""
    m3_cache = np.load(M3_SCORES_NPZ, allow_pickle=False)
    m3_dev_s = m3_cache["dev_scores"].astype(np.float64)
    m3_scaled = np.empty_like(m3_dev_s)
    for f in np.unique(fold_of):
        rows = np.flatnonzero(fold_of == f)
        m3_scaled[rows] = m3_dev_s[rows] / m3_dev_s[rows].std()
    m3_csls_dev = Bank(m3_scaled, dev_cand_150).csls(k=3, lam=0.35, pad="median")
    topk_cols = np.argsort(-m3_csls_dev, axis=1, kind="stable")[:, :H2_MASK_DEPTH].astype(np.int32)
    return topk_cols


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data-dir", default="../project_release")
    parser.add_argument("--baseline", default="runs/bm25_baseline_20261028")
    parser.add_argument("--u50-plan", default="experiments/u50_feature_eval.json")
    parser.add_argument("--stage1", type=Path, default=Path("runs/stage1_lexical_v3_20261104"))
    parser.add_argument("--deberta-tokens", type=Path, default=Path("prepared/tokens_deberta_v3_large_20261201"))
    parser.add_argument("--deberta-d150", type=Path, default=Path("prepared/ce_deberta_20261201_d150"))
    parser.add_argument("--output", type=Path, default=Path("prepared/ce_20261206_p3b_2k"))
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    if args.output.exists() and not args.overwrite:
        raise FileExistsError(f"Output directory already exists: {args.output} (pass --overwrite to rebuild)")

    # 1. Load frozen DEV context & verify DeBERTa token cache and d150 inputs
    context = evaluation.load_u50(args.data_dir, args.baseline, args.u50_plan)
    dataset = context["dataset"]
    dev_qids = context["query_ids"]
    dev_cand_150 = context["candidates"].astype(np.int64)
    dev_gold_cat = context["gold"].astype(np.int64)
    fold_of = context["fold_of"].astype(np.int64)

    tok_manifest = verify_tokens(args.deberta_tokens)
    d150_manifest = verify_prep_folder(args.deberta_d150)
    if tok_manifest["dataset"] != dataset.manifest():
        raise ValueError("DeBERTa token cache dataset manifest mismatch")
    if d150_manifest["token_cache_identity"] != tok_manifest["cache_identity"]:
        raise ValueError("DeBERTa d150 preparation does not match DeBERTa token cache")

    tok_q_map = {qid: i for i, qid in enumerate(tok_manifest["query_ids"])}
    tok_c_map = {cid: i for i, cid in enumerate(tok_manifest["catalog_ids"])}
    item_ids = [item["item_id"] for item in dataset.catalog]
    to_token = np.asarray([tok_c_map[cid] for cid in item_ids], dtype=np.int32)

    orig_dev_q = np.load(args.deberta_d150 / "dev_query_rows.npy", allow_pickle=False)
    orig_dev_g = np.load(args.deberta_d150 / "dev_gold_rows.npy", allow_pickle=False)
    orig_dev_c150 = np.load(args.deberta_d150 / "dev_candidate_rows.npy", allow_pickle=False)
    orig_test_q = np.load(args.deberta_d150 / "test_query_rows.npy", allow_pickle=False)
    orig_test_c150 = np.load(args.deberta_d150 / "test_candidate_rows.npy", allow_pickle=False)

    # Assert exact identity between context DEV ordering and DeBERTa d150 arrays
    expected_dev_q = np.asarray([tok_q_map[qid] for qid in dev_qids], dtype=np.int32)
    expected_dev_g = to_token[dev_gold_cat]
    expected_dev_c150 = to_token[dev_cand_150]
    if not np.array_equal(orig_dev_q, expected_dev_q):
        raise ValueError("DeBERTa d150 dev_query_rows mismatch with frozen DEV")
    if not np.array_equal(orig_dev_g, expected_dev_g):
        raise ValueError("DeBERTa d150 dev_gold_rows mismatch with frozen DEV")
    if not np.array_equal(orig_dev_c150, expected_dev_c150):
        raise ValueError("DeBERTa d150 dev_candidate_rows mismatch with U50 dev_cand_150")

    # 2. Build H1 / H2 split (400/400 per fold, seed 20261206)
    h1_idx, h2_idx, per_fold = build_h1_h2_split(fold_of, seed=SPLIT_SEED)

    # 3. H1 training negatives: exact P3-B Stage 1 BM25F top-100 minus gold -> 99
    stage1_val_qids = read_json(args.stage1 / "candidates_validation_query_ids.json")
    if stage1_val_qids != dev_qids:
        raise ValueError("Stage 1 validation query IDs differ from frozen DEV order")
    stage1_val_path = args.stage1 / "candidates_top200_validation.npy"
    stage1_val_top100 = np.load(stage1_val_path, allow_pickle=False)[:, :NEGATIVE_POOL_DEPTH].astype(np.int64)
    if stage1_val_top100.shape != (4000, NEGATIVE_POOL_DEPTH):
        raise ValueError(f"Unexpected stage1 validation candidates shape: {stage1_val_top100.shape}")

    h1_pool = np.full((len(h1_idx), NEGATIVE_POOL_DEPTH - 1), -1, dtype=np.int32)
    for pos, dev_row in enumerate(h1_idx.tolist()):
        cand_row = stage1_val_top100[dev_row]
        gold_cat = int(dev_gold_cat[dev_row])
        kept = cand_row[cand_row != gold_cat][: NEGATIVE_POOL_DEPTH - 1]
        if len(kept) != NEGATIVE_POOL_DEPTH - 1:
            raise ValueError(f"H1 row {pos} (DEV {dev_row}) has only {len(kept)} negatives")
        h1_pool[pos] = to_token[kept]

    train_query_rows = orig_dev_q[h1_idx].astype(np.int32)
    train_gold_rows = orig_dev_g[h1_idx].astype(np.int32)
    if (h1_pool < 0).any():
        raise ValueError("H1 negative pool has invalid negative entries")
    if (h1_pool == train_gold_rows[:, None]).any():
        raise ValueError("H1 negative pool contains gold product")
    if (np.diff(np.sort(h1_pool, axis=1), axis=1) <= 0).any():
        raise ValueError("H1 negative pool contains duplicate items within a query")

    # 4. H2 scoring inputs: exact M3+CSLS(3, 0.35, median) top-100 mask columns
    all_top100_cols = compute_p3b_dev_top100_cols(fold_of, dev_cand_150)
    h2_top100_cols = all_top100_cols[h2_idx].astype(np.int32)
    dev_query_rows = orig_dev_q[h2_idx].astype(np.int32)
    dev_gold_rows = orig_dev_g[h2_idx].astype(np.int32)
    dev_candidate_rows = orig_dev_c150[h2_idx[:, None], h2_top100_cols].astype(np.int32)
    if (dev_candidate_rows < 0).any():
        raise ValueError("H2 dev_candidate_rows contains negative index")
    if (np.diff(np.sort(dev_candidate_rows, axis=1), axis=1) <= 0).any():
        raise ValueError("H2 dev_candidate_rows contains duplicate items within a query")

    h2_gold_in_top100 = int((dev_candidate_rows == dev_gold_rows[:, None]).any(axis=1).sum())
    h2_cand_order_hits10 = int((dev_candidate_rows[:, :10] == dev_gold_rows[:, None]).any(axis=1).sum())

    # 5. Test arrays (depth 100 = exact P3-B Test top-100; unused under --dev-only)
    test_orig_cols = np.load(P3B_ORIG_COLS, allow_pickle=False)[:, :H2_MASK_DEPTH].astype(np.int64)
    if test_orig_cols.shape != (len(orig_test_q), H2_MASK_DEPTH):
        raise ValueError(f"Unexpected P3-B test col order shape: {test_orig_cols.shape}")
    test_query_rows = orig_test_q.astype(np.int32)
    test_candidate_rows = orig_test_c150[np.arange(len(orig_test_q))[:, None], test_orig_cols].astype(np.int32)
    if (np.diff(np.sort(test_candidate_rows, axis=1), axis=1) <= 0).any():
        raise ValueError("test_candidate_rows contains duplicate items within a query")

    # 6. Write split file + index arrays + manifest
    args.output.mkdir(parents=True, exist_ok=True)
    split_record = {
        "schema_version": 1,
        "kind": "p3b_2k_dev_h1_h2_split",
        "rule": "5 frozen folds x (400 H1 train / 400 H2 eval) using single numpy.random.default_rng(20261206).permutation in fold order 0..4",
        "seed": SPLIT_SEED,
        "n_dev": int(len(fold_of)),
        "n_h1": int(len(h1_idx)),
        "n_h2": int(len(h2_idx)),
        "per_fold_counts": per_fold,
        "h1_dev_indices": h1_idx.tolist(),
        "h2_dev_indices": h2_idx.tolist(),
        "h1_query_ids": [dev_qids[i] for i in h1_idx.tolist()],
        "h2_query_ids": [dev_qids[i] for i in h2_idx.tolist()],
        "privacy": "Derived from DEV query IDs; keep private, never commit or send to an LLM",
    }
    split_path = args.output / "split_h1_h2_seed20261206.json"
    write_json(split_path, split_record)
    split_sha = sha256_file(split_path)

    arrays = {
        "train_query_rows": train_query_rows,
        "train_gold_rows": train_gold_rows,
        "train_negative_pool": h1_pool,
        "dev_query_rows": dev_query_rows,
        "dev_gold_rows": dev_gold_rows,
        "dev_candidate_rows": dev_candidate_rows,
        "test_query_rows": test_query_rows,
        "test_candidate_rows": test_candidate_rows,
        "h1_dev_indices": h1_idx,
        "h2_dev_indices": h2_idx,
        "h2_p3b_top100_cols": h2_top100_cols,
    }
    for name, value in arrays.items():
        np.save(args.output / f"{name}.npy", value.astype(np.int32), allow_pickle=False)

    artifact_sha = {f"{name}.npy": sha256_file(args.output / f"{name}.npy") for name in arrays}
    artifact_sha["split_h1_h2_seed20261206.json"] = split_sha

    manifest = {
        "complete": True,
        "kind": "cross_encoder_inputs_p3b_2k_h1_h2",
        "data": tok_manifest["dataset"],
        "token_cache_identity": tok_manifest["cache_identity"],
        "candidate_depth": H2_MASK_DEPTH,
        "negative_pool": NEGATIVE_POOL_DEPTH - 1,
        "split": {
            "file": "split_h1_h2_seed20261206.json",
            "sha256": split_sha,
            "seed": SPLIT_SEED,
            "n_h1": int(len(h1_idx)),
            "n_h2": int(len(h2_idx)),
            "per_fold_counts": per_fold,
        },
        "sources": {
            "split_sha256": split_sha,
            "deberta_d150_manifest_sha256": sha256_file(args.deberta_d150 / "preparation_manifest.json"),
            "stage1_validation_candidates_sha256": sha256_file(stage1_val_path),
            "m3_scores_npz_sha256": sha256_file(M3_SCORES_NPZ),
            "p3b_test_col_order_sha256": sha256_file(P3B_ORIG_COLS),
            "script_sha256": sha256_file(__file__),
            "source_fingerprint": source_fingerprint()["sha256"],
        },
        "counts": {name: list(value.shape) for name, value in arrays.items()},
        "dev_checks": {
            "h2_queries": int(len(h2_idx)),
            "h2_gold_hits_at_100": h2_gold_in_top100,
            "h2_recall_at_100": round(h2_gold_in_top100 / len(h2_idx), 6),
            "h2_m3_csls_order_hits_at_10": h2_cand_order_hits10,
            "h1_negative_pool_min_valid": int((h1_pool >= 0).sum(axis=1).min()),
        },
        "privacy": "Index arrays derived from course data and DEV labels; keep private, never commit or send to an LLM",
        "artifact_sha256": artifact_sha,
    }
    manifest_path = args.output / "preparation_manifest.json"
    write_json(manifest_path, manifest)
    manifest_sha = sha256_file(manifest_path)

    print(
        f"Prepared {args.output}:\n"
        f"  split_sha256:    {split_sha}\n"
        f"  manifest_sha256: {manifest_sha}\n"
        f"  H1 train:        {list(train_query_rows.shape)} | neg_pool: {list(h1_pool.shape)} (min_valid={manifest['dev_checks']['h1_negative_pool_min_valid']})\n"
        f"  H2 eval:         {list(dev_candidate_rows.shape)} | gold@100: {h2_gold_in_top100}/2000 ({manifest['dev_checks']['h2_recall_at_100']:.4f}) | M3+CSLS@10: {h2_cand_order_hits10}/2000",
        flush=True,
    )


if __name__ == "__main__":
    main()
