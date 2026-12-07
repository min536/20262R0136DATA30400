"""DEV-only P4 gate evaluator (CPU only; matches build_p3_final_submission.py bit-for-bit on DEV).

Supports:
  1) K=150+A2 DEV diagnostic archival (--p3b-mask-top-k 150)
  2) Baseline K=100+A2 exact verification (--p3b-mask-top-k 100 -> 3,152 pre-CSLS / 3,181 DEV-only nested)
  3) Gate ①: P3-B DEV extra-50 (--p3b-mask-top-k 100 --p3b-extra50-dev <4000x50.npy>)
     P3-B finite on cols 0..100 (M3+CSLS top-100) and cols 150..200; cols 100..150 masked NaN identically to Test.
  4) Gate ②: P3-B DEV window-2 (--p3b-mask-top-k 100 --p3b-w2-scores <4000x30.npy> --p3b-w2-cols <4000x30.npy>)
     Adds (p3b_w2_score, p3b_w2_rank, p3b_w2_gap) via finite_triple (NaN outside scored top-30 or empty w2 queries).
  5) Combined ①+② diagnostic (--p3b-extra50-dev + --p3b-w2-scores + --p3b-w2-cols).

Pre-registered DEV-only gate (docs/P3_EXECUTION_LOG_20261202.md §8.2):
  - Stage 1 (pre-CSLS): vs baseline 3,152 / 4,000 (10,000 paired bootstrap, seed 42, 95% lower bound > 0)
  - Stage 2 (DEV-only aux nested CSLS, 31-point grid, same 5 folds): vs baseline 3,181 / 4,000 (95% lower bound > 0)
  - Primary nested (3,189) requires Test scores and is evaluated separately in R4 after Test scoring.
"""

import argparse
import gc
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "operations"))
sys.path.insert(0, str(ROOT / "src"))

from build_p3_final_submission import (  # noqa: E402
    BOOT_SEED,
    CSLS_GRID,
    EXPECTED_P3A_DEV_SHA,
    M3_SCORES_NPZ,
    P3A_DEV,
    RESAMPLES,
    batched_gather_dots,
    build_base8_200,
    sha,
)
from ce_ensemble_check import triple  # noqa: E402
from eval_p3_gate import finite_triple  # noqa: E402
from hubness_rerank_probe import Bank, gold_ranks  # noqa: E402
from reviewmatch.artifacts import write_json  # noqa: E402
from reviewmatch.ce_fusion import STACK_FEATURES, ordered_ranks  # noqa: E402
from reviewmatch.lexical_rerank import labels_for  # noqa: E402
from reviewmatch.lexical_trials import paired_bootstrap  # noqa: E402
import u50_feature_eval as evaluation  # noqa: E402
import u50_score_upgrade as base  # noqa: E402


P3B_DEV = ROOT / "runs/aws_p3b_deberta_20261202_retrieved/final_project/runs/aws_p3b_deberta_20261202/results/p3b_deberta_v3_large_q256/dev/scores.npy"
EXPECTED_P3B_DEV_SHA = "d5a9d599b5b648d86b0fdebb2873424f6cfaa00f6fa89c120bed6ccaa3de5164"
A2_P3A_DEV = ROOT / "runs/kaggle_p3a_extra50_20261202_retrieved/dev_extra50_scores_4000x50.npy"
EXPECTED_A2_P3A_DEV_SHA = "e399d3ed803df7d69fae2846427fa82ecff51cc6606f5c7baa44e17a8659d58e"
BASELINE_NPZ = ROOT / "runs/eval_p3b_k100_plus_a2_20261204/scores.npz"


def compute_dev_nested_csls(dev_scores, dev_c, gold, fold_of):
    folds = np.unique(fold_of)
    n_dev = len(gold)
    aux_scaled = np.empty_like(dev_scores, dtype=np.float64)
    for f in folds:
        rows = np.flatnonzero(fold_of == f)
        aux_scaled[rows] = dev_scores[rows] / dev_scores[rows].std()
    aux_bank = Bank(aux_scaled, dev_c)
    rank_a = np.stack([gold_ranks(aux_bank.apply(m, p), dev_c, gold) for m, p in CSLS_GRID])
    del aux_bank, aux_scaled
    gc.collect()

    hit_a = rank_a <= 10
    fh_a = np.stack([hit_a[:, fold_of == f].sum(axis=1) for f in folds], axis=1)
    sel_a, nested_a = [], np.zeros(n_dev, dtype=bool)
    for f in folds:
        ba = int(np.argmax(fh_a[:, folds != f].sum(axis=1)))
        mask = fold_of == f
        nested_a[mask] = hit_a[ba, mask]
        sel_a.append({
            "outer_fold": int(f),
            "method": CSLS_GRID[ba][0],
            "params": CSLS_GRID[ba][1],
            "outer_hits": int(hit_a[ba, mask].sum()),
        })
    best_all = int(np.argmax(fh_a.sum(axis=1)))
    return {
        "nested_a_hits": nested_a,
        "sel_a": sel_a,
        "full_dev_aux_method": CSLS_GRID[best_all][0],
        "full_dev_aux_params": CSLS_GRID[best_all][1],
        "full_dev_aux_hits": int(fh_a[best_all].sum()),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--p3b-mask-top-k", type=int, default=100, choices=(40, 60, 80, 100, 150))
    parser.add_argument("--p3b-extra50-dev", type=Path, default=None, help="Gate ①: P3-B DEV extra-50 scores [4000, 50]")
    parser.add_argument("--p3b-w2-scores", type=Path, default=None, help="Gate ②: P3-B DEV window-2 scores [4000, M] (NaN for empty w2)")
    parser.add_argument("--p3b-w2-cols", type=Path, default=None, help="Gate ②: Column indices [4000, M] into 200-candidate matrix")
    parser.add_argument("--a2-extra-dir", type=Path, default=ROOT / "runs/p3c_extra_diag_20261202")
    parser.add_argument("--baseline-npz", type=Path, default=BASELINE_NPZ)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    if (args.p3b_w2_scores is None) != (args.p3b_w2_cols is None):
        raise ValueError("Provide both --p3b-w2-scores and --p3b-w2-cols together")

    started = time.time()
    args.output.mkdir(parents=True, exist_ok=True)
    assert sha(P3A_DEV) == EXPECTED_P3A_DEV_SHA
    assert sha(P3B_DEV) == EXPECTED_P3B_DEV_SHA
    assert sha(A2_P3A_DEV) == EXPECTED_A2_P3A_DEV_SHA

    context = evaluation.load_u50("../project_release", "runs/bm25_baseline_20261028", "experiments/u50_feature_eval.json")
    large_dev_feat, large_names = evaluation.read_features("runs/ce_large_ensemble_s7_20261125/add_large_s7.npz", context)
    large_dev_raw = large_dev_feat[:, :, 0].astype(np.float64)

    bound = base.bind_inputs(context["plan"], context["dataset"])
    bound["plan_screen"] = context["plan"]["screen"]
    gold = context["gold"]
    fold_of = context["fold_of"]
    method = context["method"]
    dev_cand_150 = context["candidates"]
    dev_signals = base.load_split(bound, "dev", context["dev"])
    del context
    gc.collect()

    dev_extra50 = np.load(args.a2_extra_dir / "dev_extra50_rows.npy", allow_pickle=False)
    dev_c, base8_dev = build_base8_200(dev_signals, bound, "dev", dev_extra50)
    del dev_signals, bound
    gc.collect()

    # Large_s7 (NaN on cols 150..199), P3-A (all 200), P3-C dense (all 200)
    large_dev_mat = np.concatenate([large_dev_raw, np.full((4000, 50), np.nan, dtype=np.float64)], axis=1)
    p3a_dev_150 = np.load(P3A_DEV, allow_pickle=False).astype(np.float64)
    a2_dev_sc = np.load(A2_P3A_DEV, allow_pickle=False).astype(np.float64)
    p3a_dev_mat = np.concatenate([p3a_dev_150, a2_dev_sc], axis=1)

    cat_m = np.load(args.a2_extra_dir / "catalog_mean.npy", allow_pickle=False)
    dev_m = np.load(args.a2_extra_dir / "dev_mean.npy", allow_pickle=False)
    p3c_dev_mat = batched_gather_dots(dev_m, cat_m, dev_c)
    del cat_m, dev_m

    # P3-B base 150 with exact M3+CSLS top-K masking + optional extra-50
    p3b_dev_150 = np.load(P3B_DEV, allow_pickle=False).astype(np.float64)
    if args.p3b_mask_top_k < 150:
        m3_cache = np.load(M3_SCORES_NPZ, allow_pickle=False)
        m3_dev_s = m3_cache["dev_scores"].astype(np.float64)
        folds = np.unique(fold_of)
        m3_scaled = np.empty_like(m3_dev_s)
        for f in folds:
            rows = np.flatnonzero(fold_of == f)
            m3_scaled[rows] = m3_dev_s[rows] / m3_dev_s[rows].std()
        m3_csls_dev = Bank(m3_scaled, dev_cand_150).csls(k=3, lam=0.35, pad="median")
        topk_cols = np.argsort(-m3_csls_dev, axis=1, kind="stable")[:, : args.p3b_mask_top_k]
        mask = np.zeros_like(m3_dev_s, dtype=bool)
        mask[np.arange(len(m3_dev_s))[:, None], topk_cols] = True
        p3b_dev_150 = np.where(mask, p3b_dev_150, np.nan)

    p3b_extra50_sha = None
    if args.p3b_extra50_dev is not None:
        p3b_e50 = np.load(args.p3b_extra50_dev, allow_pickle=False).astype(np.float64)
        if p3b_e50.shape != (4000, 50) or not np.isfinite(p3b_e50).all():
            raise ValueError(f"Invalid --p3b-extra50-dev: shape={p3b_e50.shape}, finite={np.isfinite(p3b_e50).all()}")
        p3b_extra50_sha = sha(args.p3b_extra50_dev)
        p3b_dev_mat = np.concatenate([p3b_dev_150, p3b_e50], axis=1)
    else:
        p3b_dev_mat = np.concatenate([p3b_dev_150, np.full((4000, 50), np.nan, dtype=np.float64)], axis=1)

    dev_blocks = [
        base8_dev,
        np.stack(finite_triple(large_dev_mat), axis=2).astype(np.float32),
        np.stack(triple(p3a_dev_mat), axis=2).astype(np.float32),
        np.stack(finite_triple(p3b_dev_mat), axis=2).astype(np.float32),
        np.stack(triple(p3c_dev_mat), axis=2).astype(np.float32),
    ]
    names_list = (
        list(STACK_FEATURES)
        + list(large_names)
        + ["p3a_score", "p3a_rank", "p3a_gap"]
        + ["p3b_score", "p3b_rank", "p3b_gap"]
        + ["p3c_dense_score", "p3c_dense_rank", "p3c_dense_gap"]
    )

    p3b_w2_info = None
    if args.p3b_w2_scores is not None:
        w2_scores = np.load(args.p3b_w2_scores, allow_pickle=False).astype(np.float64)
        w2_cols = np.load(args.p3b_w2_cols, allow_pickle=False).astype(np.int64)
        if w2_scores.shape != w2_cols.shape or w2_scores.ndim != 2 or w2_scores.shape[0] != 4000:
            raise ValueError(f"Mismatched w2 arrays: {w2_scores.shape} vs {w2_cols.shape}")
        if (w2_cols < 0).any() or (w2_cols >= 200).any():
            raise ValueError("w2 column indices out of [0, 200)")
        if (np.diff(np.sort(w2_cols, axis=1), axis=1) <= 0).any():
            raise ValueError("Duplicate w2 column index within a query")
        w2_mat = np.full((4000, 200), np.nan, dtype=np.float64)
        w2_mat[np.arange(4000)[:, None], w2_cols] = w2_scores
        if np.isinf(w2_mat).any():
            raise ValueError("Inf detected in w2 scores")
        dev_blocks.append(np.stack(finite_triple(w2_mat), axis=2).astype(np.float32))
        names_list.extend(["p3b_w2_score", "p3b_w2_rank", "p3b_w2_gap"])
        active_rows = int(np.isfinite(w2_scores).any(axis=1).sum())
        p3b_w2_info = {
            "scores_path": str(args.p3b_w2_scores),
            "scores_sha256": sha(args.p3b_w2_scores),
            "cols_path": str(args.p3b_w2_cols),
            "cols_sha256": sha(args.p3b_w2_cols),
            "width": int(w2_scores.shape[1]),
            "active_queries": active_rows,
            "finite_cells": int(np.isfinite(w2_scores).sum()),
        }

    dev_feats = np.concatenate(dev_blocks, axis=2)
    fnames = tuple(names_list)
    labels = labels_for(dev_c, gold)
    dev_scores, models = base.fit_folds(method, dev_feats, labels, fold_of, fnames)
    dev_ranks, _ = ordered_ranks(dev_scores, dev_c, gold, 201)
    pre_hits = dev_ranks <= 10
    csls = compute_dev_nested_csls(dev_scores, dev_c, gold, fold_of)

    # Compare vs pre-registered K=100+A2 baseline (3,152 pre-CSLS, 3,181 DEV-only nested)
    base_npz = np.load(args.baseline_npz, allow_pickle=False)
    base_pre_hits = (base_npz["dev_ranks"] <= 10).astype(bool)
    base_aux_hits = base_npz["aux_nested_hits"].astype(bool)
    assert int(base_pre_hits.sum()) == 3152, int(base_pre_hits.sum())
    assert int(base_aux_hits.sum()) == 3181, int(base_aux_hits.sum())

    boot_s1 = paired_bootstrap(pre_hits, base_pre_hits, RESAMPLES, BOOT_SEED)
    boot_s2 = paired_bootstrap(csls["nested_a_hits"], base_aux_hits, RESAMPLES, BOOT_SEED)

    # Extra-50 vs base-150 hit decomposition (pre-CSLS & aux nested)
    gold_col = np.full(4000, -1, dtype=np.int64)
    matches = dev_c == gold[:, None]
    has_gold = matches.any(axis=1)
    gold_col[has_gold] = np.argmax(matches[has_gold], axis=1)
    in_base150 = (gold_col >= 0) & (gold_col < 150)
    in_extra50 = gold_col >= 150

    folds = np.unique(fold_of)
    fold_pre = [int(pre_hits[fold_of == f].sum()) for f in folds]
    fold_aux = [int(csls["nested_a_hits"][fold_of == f].sum()) for f in folds]
    fold_aux_diff = [int(csls["nested_a_hits"][fold_of == f].sum() - base_aux_hits[fold_of == f].sum()) for f in folds]

    np.savez(
        args.output / "scores.npz",
        dev_scores=dev_scores,
        dev_ranks=dev_ranks,
        pre_hits=pre_hits,
        aux_nested_hits=csls["nested_a_hits"],
        candidates_200=dev_c,
    )

    summary = {
        "dev_only_diagnostic": True,
        "config": {
            "p3b_mask_top_k": args.p3b_mask_top_k,
            "p3b_extra50_dev": str(args.p3b_extra50_dev) if args.p3b_extra50_dev else None,
            "p3b_extra50_sha256": p3b_extra50_sha,
            "p3b_w2": p3b_w2_info,
            "candidates_width": 200,
            "n_features": len(fnames),
            "feature_names": list(fnames),
        },
        "best_iterations": [int(m.best_iteration) for m in models],
        "stage1_pre_csls_vs_3152": {
            "hits_at_10": int(pre_hits.sum()),
            "recall_at_10": int(pre_hits.sum()) / 4000.0,
            "diff_vs_3152": int(pre_hits.sum() - 3152),
            "pass": bool(boot_s1["ci95"][0] > 0),
            "fold_hits": fold_pre,
            "base150_hits": int((pre_hits & in_base150).sum()),
            "extra50_hits": int((pre_hits & in_extra50).sum()),
            **boot_s1,
        },
        "stage2_dev_only_nested_vs_3181": {
            "hits_at_10": int(csls["nested_a_hits"].sum()),
            "recall_at_10": int(csls["nested_a_hits"].sum()) / 4000.0,
            "diff_vs_3181": int(csls["nested_a_hits"].sum() - 3181),
            "pass": bool(boot_s2["ci95"][0] > 0),
            "fold_hits": fold_aux,
            "fold_diffs_vs_3181": fold_aux_diff,
            "base150_hits": int((csls["nested_a_hits"] & in_base150).sum()),
            "extra50_hits": int((csls["nested_a_hits"] & in_extra50).sum()),
            "selections": csls["sel_a"],
            "full_dev_aux_method": csls["full_dev_aux_method"],
            "full_dev_aux_params": csls["full_dev_aux_params"],
            "full_dev_aux_hits": csls["full_dev_aux_hits"],
            **boot_s2,
        },
        "two_stage_dev_pass": bool(boot_s1["ci95"][0] > 0 and boot_s2["ci95"][0] > 0),
        "elapsed_seconds": round(time.time() - started, 1),
    }
    write_json(args.output / "summary.json", summary)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
