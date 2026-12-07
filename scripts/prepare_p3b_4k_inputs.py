"""Prepare private DeBERTa-v3-large P3-B 4k full-DEV continuation inputs (CPU only, no AWS/API).

Pre-registered design (docs/P4_DIRECTION_CLAUDE_20261204.md §33):
  - Train on ALL 4,000 frozen DEV queries (1 epoch x 4,000 / 16 = 250 updates).
  - Negatives (4,000 x 99):
      Exact same Stage 1 BM25F top-100 minus gold mining used for P3-B and P3-B 2k H1,
      applied to runs/stage1_lexical_v3_20261104/candidates_top200_validation.npy.
  - Small DEV probe (64 x 100 = 6,400 pairs, ~3.7 min on L4 bf16):
      First 64 queries of frozen H2 split (prepared/ce_20261206_p3b_2k/split_h1_h2_seed20261206.json)
      x exact M3+CSLS(3, 0.35, median) top-100 mask columns, providing an AWS-vs-Kaggle parity probe.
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
from prepare_p3b_2k_inputs import (  # noqa: E402
    H2_MASK_DEPTH,
    NEGATIVE_POOL_DEPTH,
    SPLIT_SEED,
    build_h1_h2_split,
    compute_p3b_dev_top100_cols,
    verify_prep_folder,
)
from reviewmatch.artifacts import read_json, source_fingerprint, write_json  # noqa: E402
from reviewmatch.data import sha256_file  # noqa: E402
from reviewmatch.token_cache import verify_tokens  # noqa: E402
import u50_feature_eval as evaluation  # noqa: E402

PROBE_QUERIES = 64


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data-dir", default="../project_release")
    parser.add_argument("--baseline", default="runs/bm25_baseline_20261028")
    parser.add_argument("--u50-plan", default="experiments/u50_feature_eval.json")
    parser.add_argument("--stage1", type=Path, default=Path("runs/stage1_lexical_v3_20261104"))
    parser.add_argument("--deberta-tokens", type=Path, default=Path("prepared/tokens_deberta_v3_large_20261201"))
    parser.add_argument("--deberta-d150", type=Path, default=Path("prepared/ce_deberta_20261201_d150"))
    parser.add_argument("--prep-2k", type=Path, default=Path("prepared/ce_20261206_p3b_2k"))
    parser.add_argument("--output", type=Path, default=Path("prepared/ce_20261206_p3b_4k"))
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    if args.output.exists() and not args.overwrite:
        raise FileExistsError(f"Output directory already exists: {args.output} (pass --overwrite to rebuild)")

    # 1. Load frozen DEV context & verify DeBERTa token cache, d150, and 2k split
    context = evaluation.load_u50(args.data_dir, args.baseline, args.u50_plan)
    dataset = context["dataset"]
    dev_qids = context["query_ids"]
    dev_cand_150 = context["candidates"].astype(np.int64)
    dev_gold_cat = context["gold"].astype(np.int64)
    fold_of = context["fold_of"].astype(np.int64)

    tok_manifest = verify_tokens(args.deberta_tokens)
    d150_manifest = verify_prep_folder(args.deberta_d150)
    prep2k_manifest = verify_prep_folder(args.prep_2k)
    if tok_manifest["dataset"] != dataset.manifest():
        raise ValueError("DeBERTa token cache dataset manifest mismatch")
    if d150_manifest["token_cache_identity"] != tok_manifest["cache_identity"]:
        raise ValueError("DeBERTa d150 preparation does not match DeBERTa token cache")
    if prep2k_manifest["token_cache_identity"] != tok_manifest["cache_identity"]:
        raise ValueError("2k preparation does not match DeBERTa token cache")

    tok_q_map = {qid: i for i, qid in enumerate(tok_manifest["query_ids"])}
    tok_c_map = {cid: i for i, cid in enumerate(tok_manifest["catalog_ids"])}
    item_ids = [item["item_id"] for item in dataset.catalog]
    to_token = np.asarray([tok_c_map[cid] for cid in item_ids], dtype=np.int32)

    orig_dev_q = np.load(args.deberta_d150 / "dev_query_rows.npy", allow_pickle=False)
    orig_dev_g = np.load(args.deberta_d150 / "dev_gold_rows.npy", allow_pickle=False)
    orig_dev_c150 = np.load(args.deberta_d150 / "dev_candidate_rows.npy", allow_pickle=False)
    orig_test_q = np.load(args.deberta_d150 / "test_query_rows.npy", allow_pickle=False)
    orig_test_c150 = np.load(args.deberta_d150 / "test_candidate_rows.npy", allow_pickle=False)

    expected_dev_q = np.asarray([tok_q_map[qid] for qid in dev_qids], dtype=np.int32)
    expected_dev_g = to_token[dev_gold_cat]
    expected_dev_c150 = to_token[dev_cand_150]
    if not np.array_equal(orig_dev_q, expected_dev_q):
        raise ValueError("DeBERTa d150 dev_query_rows mismatch with frozen DEV")
    if not np.array_equal(orig_dev_g, expected_dev_g):
        raise ValueError("DeBERTa d150 dev_gold_rows mismatch with frozen DEV")
    if not np.array_equal(orig_dev_c150, expected_dev_c150):
        raise ValueError("DeBERTa d150 dev_candidate_rows mismatch with U50 dev_cand_150")

    # 2. All 4,000 DEV training negatives: exact P3-B / 2k Stage 1 BM25F top-100 minus gold -> 99
    stage1_val_qids = read_json(args.stage1 / "candidates_validation_query_ids.json")
    if stage1_val_qids != dev_qids:
        raise ValueError("Stage 1 validation query IDs differ from frozen DEV order")
    stage1_val_path = args.stage1 / "candidates_top200_validation.npy"
    stage1_val_top100 = np.load(stage1_val_path, allow_pickle=False)[:, :NEGATIVE_POOL_DEPTH].astype(np.int64)
    if stage1_val_top100.shape != (4000, NEGATIVE_POOL_DEPTH):
        raise ValueError(f"Unexpected stage1 validation candidates shape: {stage1_val_top100.shape}")

    full_pool = np.full((len(dev_qids), NEGATIVE_POOL_DEPTH - 1), -1, dtype=np.int32)
    for dev_row in range(len(dev_qids)):
        cand_row = stage1_val_top100[dev_row]
        gold_cat = int(dev_gold_cat[dev_row])
        kept = cand_row[cand_row != gold_cat][: NEGATIVE_POOL_DEPTH - 1]
        if len(kept) != NEGATIVE_POOL_DEPTH - 1:
            raise ValueError(f"DEV row {dev_row} has only {len(kept)} negatives")
        full_pool[dev_row] = to_token[kept]

    train_query_rows = orig_dev_q.astype(np.int32)
    train_gold_rows = orig_dev_g.astype(np.int32)
    if (full_pool < 0).any():
        raise ValueError("4k negative pool has invalid negative entries")
    if (full_pool == train_gold_rows[:, None]).any():
        raise ValueError("4k negative pool contains gold product")
    if (np.diff(np.sort(full_pool, axis=1), axis=1) <= 0).any():
        raise ValueError("4k negative pool contains duplicate items within a query")

    # Cross-check exact equality on H1 subset against prepared 2k inputs
    h1_idx, h2_idx, _ = build_h1_h2_split(fold_of, seed=SPLIT_SEED)
    h1_pool_2k = np.load(args.prep_2k / "train_negative_pool.npy", allow_pickle=False)
    if not np.array_equal(full_pool[h1_idx], h1_pool_2k):
        raise ValueError("4k negative pool H1 slice differs from 2k H1 negative pool")

    # 3. Small DEV probe: first 64 queries of H2 x exact M3+CSLS(3, 0.35, median) top-100 mask (6,400 pairs)
    all_top100_cols = compute_p3b_dev_top100_cols(fold_of, dev_cand_150)
    probe_idx = h2_idx[:PROBE_QUERIES].astype(np.int32)
    probe_top100_cols = all_top100_cols[probe_idx].astype(np.int32)
    dev_query_rows = orig_dev_q[probe_idx].astype(np.int32)
    dev_gold_rows = orig_dev_g[probe_idx].astype(np.int32)
    dev_candidate_rows = orig_dev_c150[probe_idx[:, None], probe_top100_cols].astype(np.int32)
    if (dev_candidate_rows < 0).any():
        raise ValueError("Probe dev_candidate_rows contains negative index")
    if (np.diff(np.sort(dev_candidate_rows, axis=1), axis=1) <= 0).any():
        raise ValueError("Probe dev_candidate_rows contains duplicate items within a query")

    # Cross-check exact equality with 2k H2 [:64]
    if not np.array_equal(dev_query_rows, np.load(args.prep_2k / "dev_query_rows.npy", allow_pickle=False)[:PROBE_QUERIES]):
        raise ValueError("Probe dev_query_rows differs from 2k H2[:64]")
    if not np.array_equal(dev_candidate_rows, np.load(args.prep_2k / "dev_candidate_rows.npy", allow_pickle=False)[:PROBE_QUERIES]):
        raise ValueError("Probe dev_candidate_rows differs from 2k H2[:64]")
    if not np.array_equal(probe_top100_cols, np.load(args.prep_2k / "h2_p3b_top100_cols.npy", allow_pickle=False)[:PROBE_QUERIES]):
        raise ValueError("Probe top100 cols differs from 2k H2[:64]")

    probe_gold_in_top100 = int((dev_candidate_rows == dev_gold_rows[:, None]).any(axis=1).sum())

    # 4. Test arrays (depth 100 = exact P3-B Test top-100; unused under --dev-only)
    test_orig_cols = np.load(P3B_ORIG_COLS, allow_pickle=False)[:, :H2_MASK_DEPTH].astype(np.int64)
    if test_orig_cols.shape != (len(orig_test_q), H2_MASK_DEPTH):
        raise ValueError(f"Unexpected P3-B test col order shape: {test_orig_cols.shape}")
    test_query_rows = orig_test_q.astype(np.int32)
    test_candidate_rows = orig_test_c150[np.arange(len(orig_test_q))[:, None], test_orig_cols].astype(np.int32)
    if not np.array_equal(test_candidate_rows, np.load(args.prep_2k / "test_candidate_rows.npy", allow_pickle=False)):
        raise ValueError("4k test_candidate_rows differs from 2k test_candidate_rows")

    # 5. Write index arrays + manifest
    args.output.mkdir(parents=True, exist_ok=True)
    arrays = {
        "train_query_rows": train_query_rows,
        "train_gold_rows": train_gold_rows,
        "train_negative_pool": full_pool,
        "dev_query_rows": dev_query_rows,
        "dev_gold_rows": dev_gold_rows,
        "dev_candidate_rows": dev_candidate_rows,
        "test_query_rows": test_query_rows,
        "test_candidate_rows": test_candidate_rows,
        "probe_dev_indices": probe_idx,
        "probe_p3b_top100_cols": probe_top100_cols,
    }
    for name, value in arrays.items():
        np.save(args.output / f"{name}.npy", value.astype(np.int32), allow_pickle=False)

    artifact_sha = {f"{name}.npy": sha256_file(args.output / f"{name}.npy") for name in arrays}
    split_sha = sha256_file(args.prep_2k / "split_h1_h2_seed20261206.json")

    manifest = {
        "complete": True,
        "kind": "cross_encoder_inputs_p3b_4k_full_dev_probe64",
        "data": tok_manifest["dataset"],
        "token_cache_identity": tok_manifest["cache_identity"],
        "candidate_depth": H2_MASK_DEPTH,
        "negative_pool": NEGATIVE_POOL_DEPTH - 1,
        "probe": {
            "source_split_sha256": split_sha,
            "rule": "First 64 queries of frozen H2 split (seed 20261206) x exact M3+CSLS(3, 0.35, median) top-100 mask columns (6,400 pairs)",
            "n_queries": PROBE_QUERIES,
            "n_cols": H2_MASK_DEPTH,
            "n_pairs": PROBE_QUERIES * H2_MASK_DEPTH,
            "gold_hits_at_100": probe_gold_in_top100,
        },
        "sources": {
            "deberta_d150_manifest_sha256": sha256_file(args.deberta_d150 / "preparation_manifest.json"),
            "prep_2k_manifest_sha256": sha256_file(args.prep_2k / "preparation_manifest.json"),
            "probe_source_split_sha256": split_sha,
            "stage1_validation_candidates_sha256": sha256_file(stage1_val_path),
            "m3_scores_npz_sha256": sha256_file(M3_SCORES_NPZ),
            "p3b_test_col_order_sha256": sha256_file(P3B_ORIG_COLS),
            "script_sha256": sha256_file(__file__),
            "source_fingerprint": source_fingerprint()["sha256"],
        },
        "counts": {name: list(value.shape) for name, value in arrays.items()},
        "checks": {
            "train_queries": int(len(train_query_rows)),
            "train_negative_pool_min_valid": int((full_pool >= 0).sum(axis=1).min()),
            "h1_negatives_match_2k": True,
            "probe_matches_2k_h2_first64": True,
            "probe_gold_hits_at_100": probe_gold_in_top100,
        },
        "privacy": "Index arrays derived from course data and DEV labels; keep private, never commit or send to an LLM",
        "artifact_sha256": artifact_sha,
    }
    manifest_path = args.output / "preparation_manifest.json"
    write_json(manifest_path, manifest)
    manifest_sha = sha256_file(manifest_path)

    print(
        f"Prepared {args.output}:\n"
        f"  manifest_sha256: {manifest_sha}\n"
        f"  4k train:        {list(train_query_rows.shape)} | neg_pool: {list(full_pool.shape)} (min_valid={manifest['checks']['train_negative_pool_min_valid']})\n"
        f"  DEV probe:       {list(dev_candidate_rows.shape)} ({PROBE_QUERIES * H2_MASK_DEPTH} pairs, H2[:64] bit-equal, gold@100={probe_gold_in_top100}/{PROBE_QUERIES})",
        flush=True,
    )


if __name__ == "__main__":
    main()
