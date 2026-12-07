"""Unified final P3 submission builder & R4/R7 evaluator (S0-6, CPU only, NO Kaggle submission).

Supports all pre-registered P3 configurations (docs/P3_COMPLETION_RUNBOOK_20261202.md §4 R1-R7 & P3_EXECUTION_LOG §6.2):
  1) Baseline P3-A only (no --p3b-dev, no --a2-p3a-dev): 14 features, 150 candidates -> reproduces P3-A CSV (8f17fb44...).
  2) P3-B only (--p3b-dev + --p3b-test/--p3b-test-topk): Variant A (17 feat) or B (11 feat), R3 masking K in {40,60,80,100,150}.
  3) P3-C A2 only (--a2-p3a-dev + --a2-p3a-test): 200 candidates, A2_base (14 feat) or A2_plus_p3c (17 feat), union_features NaN rules.
  4) Combined P3-B + A2 (R6 + R7): 200 candidates, P3-B NaN on cols 150..199 (DEV and Test identical).

Evaluates primary (DEV fold f + 19,858 Test) & auxiliary (DEV-only) 5-fold nested CSLS over the fixed 31-point grid,
runs paired bootstrap (10,000 resamples, seed 42) against M3+P3-A+CSLS (2,976 primary nested; 2,957 DEV-only nested)
and optional --compare-primary-hits-npz (for R7), and writes & validates 2024320196_final.csv.
"""

import argparse
import csv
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

from build_p3b_test_topk import restore_150_from_topk  # noqa: E402
from ce_ensemble_check import triple  # noqa: E402
from eval_p3_gate import finite_triple, nan_aligned_mean_z  # noqa: E402
from hubness_rerank_probe import Bank, gold_ranks, hub_stats  # noqa: E402
from kaggle_large_test_session import array_sha, read  # noqa: E402
from reviewmatch.artifacts import write_json  # noqa: E402
from reviewmatch.ce_fusion import STACK_FEATURES, finite_ranks, ordered_ranks, pool_lookup, union_features  # noqa: E402
from reviewmatch.dense_fusion import dense_cosines, load_dense, pool_ranks  # noqa: E402
from reviewmatch.lexical_rerank import labels_for, predict  # noqa: E402
from reviewmatch.lexical_trials import paired_bootstrap  # noqa: E402
from reviewmatch.predictions import validate_prediction_file, write_predictions  # noqa: E402
import u50_feature_eval as evaluation  # noqa: E402
import u50_score_upgrade as base  # noqa: E402


P3A_DEV = ROOT / "runs/aws_p3a_roberta_20261201_retrieved/final_project/runs/aws_p3a_roberta_20261201/results/p3a_roberta_large_q256/dev/scores.npy"
P3A_TEST = ROOT / "runs/kaggle_p3a_roberta_test_20261202_retrieved/test_scores_19858x150.npy"
DIST_LARGE = ROOT / "dist/kaggle_large_seed7_test_20261125"
RETRIEVED_LARGE = ROOT / "runs/kaggle_large_seed7_test_20261125_retrieved"
P3A_CSV = ROOT / "runs/p3a_csls_candidate_20261202/2024320196_final.csv"
P3A_SCORES_NPZ = ROOT / "runs/p3a_csls_candidate_20261202/scores.npz"
M3_SCORES_NPZ = ROOT / "runs/hubness_rerank_20261129/scores.npz"

EXPECTED_P3A_DEV_SHA = "1bf9093de7cb4f22498ac9de26544b1ad90594b80e309822c4f147d23b6297ec"
EXPECTED_P3A_TEST_SHA = "0bc1e54b60a3b75546e220a19d24f94885edd2fb8809ced257e93c1d293af0c9"
EXPECTED_P3A_CSV_SHA = "8f17fb445f49d860b24aa0d6aedea8a9c6730c3352e885bc4e8e0cba29ec19c5"

CSLS_GRID = [("identity", {})] + [
    ("csls", {"k": k, "lam": lam, "pad": pad})
    for k in (1, 3, 10)
    for lam in (0.1, 0.2, 0.35, 0.5, 0.75)
    for pad in ("median", "p10")
]
RESAMPLES, BOOT_SEED = 10000, 42


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def batched_gather_dots(q_vecs, c_vecs, idx, batch=1024):
    """Memory-safe row-batched dot products (avoids materializing 12 GB [19858, 200, 768] tensor)."""
    out = np.empty(idx.shape, dtype=np.float64)
    for s in range(0, len(idx), batch):
        e = min(len(idx), s + batch)
        out[s:e] = np.einsum("ij,ikj->ik", q_vecs[s:e], c_vecs[idx[s:e]])
    return out


def build_base8_200(signals_split, bound, split, extra50_rows, prebuilt=None):
    """Build the 8 U50/Stage-6 features across 200 candidates using exact union_features + pool_lookup rules."""
    if prebuilt is None:
        base_cand, ce, rr, dense, position = base.build_candidates(signals_split, bound["plan_screen"])
    else:
        base_cand, ce, rr, dense, position = prebuilt
    nq = len(base_cand)
    assert extra50_rows.shape == (nq, 50)
    cand200 = np.concatenate([base_cand, extra50_rows.astype(np.int64)], axis=1)

    # Verify zero overlap & zero duplicates per row
    if (np.diff(np.sort(cand200, axis=1), axis=1) <= 0).any():
        raise ValueError(f"{split}: duplicate catalog ID inside a 200-candidate row")

    ce200 = np.concatenate([ce.astype(np.float64), np.full((nq, 50), np.nan, dtype=np.float64)], axis=1)
    rr_extra = pool_lookup(signals_split["pool"], signals_split["pool_scores"], extra50_rows)
    rr200 = np.concatenate([rr.astype(np.float64), rr_extra], axis=1)
    pos_extra = pool_lookup(signals_split["pool"], signals_split["pool_position"], extra50_rows)
    pos200 = np.concatenate([position.astype(np.float64), pos_extra], axis=1)

    # Full 50k BERT dense cosines for extra-50 (zero NaN, row-batched to keep RAM tiny)
    catalog_vectors, query_vectors, record = load_dense(bound["fusion"]["plan"], bound["item_ids"], {split: signals_split["query_ids"]})
    if record["feature_sha256"] != bound["fusion"]["dense"]["feature_sha256"]:
        raise ValueError("Dense score provenance differs")
    dense_extra = batched_gather_dots(query_vectors[split], catalog_vectors, extra50_rows)
    del catalog_vectors, query_vectors
    dense200 = np.concatenate([dense.astype(np.float64), dense_extra], axis=1)

    ce_cols = finite_triple(ce200)
    cols = (
        ce_cols[0], ce_cols[1], ce_cols[2],
        rr200, finite_ranks(rr200),
        dense200, pool_ranks(dense200).astype(np.float64),
        pos200,
    )
    feats8 = np.stack([np.asarray(c, dtype=np.float64) for c in cols], axis=2).astype(np.float32)
    return cand200, feats8


def compute_nested_csls(dev_scores, per_fold_test, dev_c, test_c, gold, fold_of):
    folds = np.unique(fold_of)
    n_dev = len(gold)
    aux_scaled = np.empty_like(dev_scores, dtype=np.float64)
    rank_p = np.empty((len(CSLS_GRID), n_dev), dtype=np.int64)
    for f in folds:
        rows = np.flatnonzero(fold_of == f)
        s = np.concatenate([dev_scores[rows], per_fold_test[f]])
        bank = Bank(s / s.std(), np.concatenate([dev_c[rows], test_c]))
        for gi, (m, p) in enumerate(CSLS_GRID):
            rank_p[gi, rows] = gold_ranks(bank.apply(m, p)[: len(rows)], dev_c[rows], gold[rows])
        del bank, s
        gc.collect()
        aux_scaled[rows] = dev_scores[rows] / dev_scores[rows].std()
    aux_bank = Bank(aux_scaled, dev_c)
    rank_a = np.stack([gold_ranks(aux_bank.apply(m, p), dev_c, gold) for m, p in CSLS_GRID])
    del aux_bank, aux_scaled
    gc.collect()

    hit_p, hit_a = rank_p <= 10, rank_a <= 10
    fh_p = np.stack([hit_p[:, fold_of == f].sum(axis=1) for f in folds], axis=1)
    fh_a = np.stack([hit_a[:, fold_of == f].sum(axis=1) for f in folds], axis=1)

    sel_p, nested_p = [], np.zeros(n_dev, dtype=bool)
    sel_a, nested_a = [], np.zeros(n_dev, dtype=bool)
    for f in folds:
        bp = int(np.argmax(fh_p[:, folds != f].sum(axis=1)))
        ba = int(np.argmax(fh_a[:, folds != f].sum(axis=1)))
        mask = fold_of == f
        nested_p[mask] = hit_p[bp, mask]
        nested_a[mask] = hit_a[ba, mask]
        sel_p.append({"outer_fold": int(f), "method": CSLS_GRID[bp][0], "params": CSLS_GRID[bp][1], "outer_hits": int(hit_p[bp, mask].sum())})
        sel_a.append({"outer_fold": int(f), "method": CSLS_GRID[ba][0], "params": CSLS_GRID[ba][1], "outer_hits": int(hit_a[ba, mask].sum())})

    final_idx = int(np.argmax(fh_p.sum(axis=1)))
    final_method, final_params = CSLS_GRID[final_idx]
    deploy_idx = CSLS_GRID.index(("csls", {"k": 10, "lam": 0.35, "pad": "median"}))
    return {
        "nested_p_hits": nested_p,
        "nested_a_hits": nested_a,
        "fixed_deploy_p_hits": hit_p[deploy_idx],
        "fixed_deploy_a_hits": hit_a[deploy_idx],
        "primary_grid_hits": [int(fh_p[i].sum()) for i in range(len(CSLS_GRID))],
        "aux_grid_hits": [int(fh_a[i].sum()) for i in range(len(CSLS_GRID))],
        "sel_p": sel_p,
        "sel_a": sel_a,
        "final_method": final_method,
        "final_params": final_params,
        "full_dev_primary_hits": int(fh_p[final_idx].sum()),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--p3b-dev", type=Path, default=None, help="Optional P3-B DEV scores.npy [4000, 150]")
    parser.add_argument("--p3b-test", type=Path, default=None, help="Optional P3-B Test scores [19858, 150] (NaN outside top-K if K<150)")
    parser.add_argument("--p3b-test-topk", type=Path, default=None, help="Optional raw P3-B Test top-K scores [19858, K] to restore via --p3b-orig-cols")
    parser.add_argument("--p3b-orig-cols", type=Path, default=None, help="Column index map [19858, 150] or [19858, K] from build_p3b_test_topk.py")
    parser.add_argument("--p3b-variant", choices=("A", "B"), default="A")
    parser.add_argument("--p3b-mask-top-k", type=int, default=150, help="R3 masking depth applied identically to DEV (40/60/80/100/150)")
    parser.add_argument("--a2-extra-dir", type=Path, default=Path("runs/p3c_extra_diag_20261202"))
    parser.add_argument("--a2-p3a-dev", type=Path, default=None, help="Optional Kaggle A2 P3-A DEV extra-50 scores [4000, 50]")
    parser.add_argument("--a2-p3a-test", type=Path, default=None, help="Optional Kaggle A2 P3-A Test extra-50 scores [19858, 50]")
    parser.add_argument("--a2-variant", choices=("A2_base", "A2_plus_p3c"), default="A2_base")
    parser.add_argument("--p3b-w2-dev", type=Path, default=None, help="Optional P3-B DEV window-2 scores [4000, M]")
    parser.add_argument("--p3b-w2-dev-cols", type=Path, default=None, help="Optional P3-B DEV window-2 col indices [4000, M]")
    parser.add_argument("--p3b-w2-test", type=Path, default=None, help="Optional P3-B Test window-2 scores [19858, M]")
    parser.add_argument("--p3b-w2-test-cols", type=Path, default=None, help="Optional P3-B Test window-2 col indices [19858, M]")
    parser.add_argument("--compare-npz", type=Path, default=None, help="Optional saved scores.npz (from another run) for R7/P4 paired bootstrap")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    started = time.time()
    use_p3b = args.p3b_dev is not None
    use_a2 = args.a2_p3a_dev is not None
    w2_args = (args.p3b_w2_dev, args.p3b_w2_dev_cols, args.p3b_w2_test, args.p3b_w2_test_cols)
    use_p3b_w2 = any(x is not None for x in w2_args)
    if use_p3b_w2 and not all(x is not None for x in w2_args):
        raise ValueError("Provide all four --p3b-w2-{dev,dev-cols,test,test-cols} together")
    if use_p3b and (args.p3b_test is None and args.p3b_test_topk is None):
        raise ValueError("Provide --p3b-test or --p3b-test-topk alongside --p3b-dev")
    if use_a2 and args.a2_p3a_test is None:
        raise ValueError("Provide --a2-p3a-test alongside --a2-p3a-dev")

    args.output.mkdir(parents=True, exist_ok=True)
    p3a_dev_sha = sha(P3A_DEV)
    p3a_test_sha = sha(P3A_TEST)
    assert p3a_dev_sha == EXPECTED_P3A_DEV_SHA, p3a_dev_sha
    assert p3a_test_sha == EXPECTED_P3A_TEST_SHA, p3a_test_sha

    # 1. Load frozen U50/M3 DEV & Test bindings
    def log_stage(msg):
        print(f"[{time.time() - started:6.1f}s] {msg}", file=sys.stderr, flush=True)

    log_stage("1/8 loading frozen U50/M3 bindings")
    context = evaluation.load_u50("../project_release", "runs/bm25_baseline_20261028", "experiments/u50_feature_eval.json")
    large_dev_feat, large_names = evaluation.read_features("runs/ce_large_ensemble_s7_20261125/add_large_s7.npz", context)
    large_dev_raw = large_dev_feat[:, :, 0].astype(np.float64)

    plan_large = read(DIST_LARGE / "plan.json")
    bound = base.bind_inputs(context["plan"], context["dataset"])
    bound["plan_screen"] = context["plan"]["screen"]
    item_ids = bound["item_ids"]
    gold = context["gold"]
    fold_of = context["fold_of"]
    method = context["method"]
    dev_cand_150 = context["candidates"]
    base8_dev_150 = context["features"]

    dev_signals = base.load_split(bound, "dev", context["dev"]) if use_a2 else None
    test_signals = base.load_split(bound, "test", context["dataset"].test)
    test_qids = test_signals["query_ids"]
    # Free huge raw dataset JSON strings immediately (~600-900 MB RAM)
    del context
    gc.collect()

    log_stage("2/8 building base candidate matrices")
    test_prebuilt = base.build_candidates(test_signals, bound["plan_screen"])
    test_cand_150, ce_t, rr_t, dense_t, pos_t = test_prebuilt
    if array_sha(test_cand_150) != plan_large["test_binding"]["candidate_rows_sha256"]:
        raise ValueError("Test candidate order differs from frozen M3 binding!")

    large_pieces = [np.load(RETRIEVED_LARGE / "scores" / f"g{g}" / "test" / "scores.npy", allow_pickle=False) for g in range(len(plan_large["parts"]))]
    large_test_raw = np.concatenate(large_pieces, axis=1).astype(np.float64)
    del large_pieces
    p3a_dev_150 = np.load(P3A_DEV, allow_pickle=False).astype(np.float32)
    p3a_test_150 = np.load(P3A_TEST, allow_pickle=False).astype(np.float32)

    # 2. Construct candidate matrices & base-8 + large_s7 + P3-A matrices (150 or 200 cols)
    if not use_a2:
        dev_c = dev_cand_150
        test_c = test_cand_150
        base8_dev = base8_dev_150
        base8_test = union_features(ce_t, rr_t, dense_t, pos_t)
        large_dev_mat = large_dev_raw
        large_test_mat = large_test_raw
        p3a_dev_mat = p3a_dev_150.astype(np.float64)
        p3a_test_mat = p3a_test_150.astype(np.float64)
        width = 150
        p3c_dev_mat = p3c_test_mat = None
    else:
        dev_extra50 = np.load(args.a2_extra_dir / "dev_extra50_rows.npy", allow_pickle=False)
        test_extra50 = np.load(args.a2_extra_dir / "test_extra50_rows.npy", allow_pickle=False)
        dev_c, base8_dev = build_base8_200(dev_signals, bound, "dev", dev_extra50)
        del dev_signals
        gc.collect()
        test_c, base8_test = build_base8_200(test_signals, bound, "test", test_extra50, prebuilt=test_prebuilt)
        del test_signals, test_prebuilt, ce_t, rr_t, dense_t, pos_t
        gc.collect()
        large_dev_mat = np.concatenate([large_dev_raw, np.full((4000, 50), np.nan, dtype=np.float64)], axis=1)
        large_test_mat = np.concatenate([large_test_raw, np.full((19858, 50), np.nan, dtype=np.float64)], axis=1)
        a2_dev_sc = np.load(args.a2_p3a_dev, allow_pickle=False).astype(np.float64)
        a2_test_sc = np.load(args.a2_p3a_test, allow_pickle=False).astype(np.float64)
        if a2_dev_sc.shape != (4000, 50) or not np.isfinite(a2_dev_sc).all():
            raise ValueError(f"Invalid --a2-p3a-dev: {a2_dev_sc.shape}")
        if a2_test_sc.shape != (19858, 50) or not np.isfinite(a2_test_sc).all():
            raise ValueError(f"Invalid --a2-p3a-test: {a2_test_sc.shape}")
        p3a_dev_mat = np.concatenate([p3a_dev_150.astype(np.float64), a2_dev_sc], axis=1)
        p3a_test_mat = np.concatenate([p3a_test_150.astype(np.float64), a2_test_sc], axis=1)
        width = 200
        if args.a2_variant == "A2_plus_p3c":
            cat_m = np.load(args.a2_extra_dir / "catalog_mean.npy", allow_pickle=False)
            dev_m = np.load(args.a2_extra_dir / "dev_mean.npy", allow_pickle=False)
            test_m = np.load(args.a2_extra_dir / "test_mean.npy", allow_pickle=False)
            p3c_dev_mat = batched_gather_dots(dev_m, cat_m, dev_c)
            p3c_test_mat = batched_gather_dots(test_m, cat_m, test_c)
            del cat_m, dev_m, test_m
        else:
            p3c_dev_mat = p3c_test_mat = None
    del bound
    gc.collect()

    # 3. Optional P3-B matrices (apply exact R3 DEV masking when K < 150; NaN on cols 150..199 when A2 active)
    p3b_dev_mat = p3b_test_mat = None
    if use_p3b:
        p3b_dev_150 = np.load(args.p3b_dev, allow_pickle=False).astype(np.float64)
        if p3b_dev_150.shape != (4000, 150) or not np.isfinite(p3b_dev_150).all():
            raise ValueError(f"Invalid --p3b-dev: {p3b_dev_150.shape}")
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

        if args.p3b_test is not None:
            p3b_test_150 = np.load(args.p3b_test, allow_pickle=False).astype(np.float64)
        else:
            if args.p3b_orig_cols is None:
                raise ValueError("--p3b-orig-cols is required with --p3b-test-topk")
            raw_tk = np.load(args.p3b_test_topk, allow_pickle=False)
            orig_c = np.load(args.p3b_orig_cols, allow_pickle=False)[:, : raw_tk.shape[1]]
            p3b_test_150 = restore_150_from_topk(raw_tk, orig_c, width=150).astype(np.float64)
        if p3b_test_150.shape != (19858, 150):
            raise ValueError(f"Invalid P3-B Test shape: {p3b_test_150.shape}")

        if use_a2:
            p3b_dev_mat = np.concatenate([p3b_dev_150, np.full((4000, 50), np.nan, dtype=np.float64)], axis=1)
            p3b_test_mat = np.concatenate([p3b_test_150, np.full((19858, 50), np.nan, dtype=np.float64)], axis=1)
        else:
            p3b_dev_mat, p3b_test_mat = p3b_dev_150, p3b_test_150

    # 4. Assemble final DEV & Test feature tensors (exact float32 match to build_p3a_submission.py when baseline)
    if not use_p3b and not use_a2:
        dev_feats = np.concatenate([
            base8_dev, large_dev_feat,
            np.stack(triple(p3a_dev_150), axis=2).astype(np.float32),
        ], axis=2)
        test_feats = np.concatenate([
            base8_test,
            np.stack(triple(large_test_raw.astype(np.float32)), axis=2).astype(np.float32),
            np.stack(triple(p3a_test_150), axis=2).astype(np.float32),
        ], axis=2)
        fnames = STACK_FEATURES + tuple(large_names) + ("p3a_score", "p3a_rank", "p3a_gap")
    elif use_p3b and args.p3b_variant == "B":
        if use_a2:
            # On 200 candidates, large_s7 is NaN on 150..199 while P3-A is finite on all 200
            raise ValueError("Variant B on 200-candidate A2 is unsupported; use Variant A or check R6")
        dev_mz = nan_aligned_mean_z([large_dev_mat, p3a_dev_mat], p3b_dev_mat)
        test_mz = nan_aligned_mean_z([large_test_mat, p3a_test_mat], p3b_test_mat)
        dev_feats = np.concatenate([base8_dev, np.stack(triple(dev_mz), axis=2).astype(np.float32)], axis=2)
        test_feats = np.concatenate([base8_test, np.stack(triple(test_mz), axis=2).astype(np.float32)], axis=2)
        fnames = STACK_FEATURES + ("large_ens_z", "large_ens_rank", "large_ens_gap")
    else:
        dev_blocks = [base8_dev, np.stack(finite_triple(large_dev_mat), axis=2).astype(np.float32),
                      np.stack(triple(p3a_dev_mat), axis=2).astype(np.float32)]
        test_blocks = [base8_test, np.stack(finite_triple(large_test_mat), axis=2).astype(np.float32),
                       np.stack(triple(p3a_test_mat), axis=2).astype(np.float32)]
        names_list = list(STACK_FEATURES) + list(large_names) + ["p3a_score", "p3a_rank", "p3a_gap"]
        if use_p3b:
            dev_blocks.append(np.stack(finite_triple(p3b_dev_mat), axis=2).astype(np.float32))
            test_blocks.append(np.stack(finite_triple(p3b_test_mat), axis=2).astype(np.float32))
            names_list.extend(["p3b_score", "p3b_rank", "p3b_gap"])
        if p3c_dev_mat is not None:
            dev_blocks.append(np.stack(triple(p3c_dev_mat), axis=2).astype(np.float32))
            test_blocks.append(np.stack(triple(p3c_test_mat), axis=2).astype(np.float32))
            names_list.extend(["p3c_dense_score", "p3c_dense_rank", "p3c_dense_gap"])
        if use_p3b_w2:
            def _scatter_w2(scores_path, cols_path, nq):
                sc = np.load(scores_path, allow_pickle=False).astype(np.float64)
                cl = np.load(cols_path, allow_pickle=False).astype(np.int64)
                if sc.shape != cl.shape or sc.ndim != 2 or sc.shape[0] != nq:
                    raise ValueError(f"Mismatched w2 arrays: {sc.shape} vs {cl.shape} (expected nq={nq})")
                if (cl < 0).any() or (cl >= width).any():
                    raise ValueError(f"w2 column indices out of [0, {width})")
                if (np.diff(np.sort(cl, axis=1), axis=1) <= 0).any():
                    raise ValueError("Duplicate w2 column index within a query")
                if np.isinf(sc).any():
                    raise ValueError("Inf detected in w2 scores")
                mat = np.full((nq, width), np.nan, dtype=np.float64)
                mat[np.arange(nq)[:, None], cl] = sc
                return mat
            w2_dev_mat = _scatter_w2(args.p3b_w2_dev, args.p3b_w2_dev_cols, 4000)
            w2_test_mat = _scatter_w2(args.p3b_w2_test, args.p3b_w2_test_cols, 19858)
            dev_blocks.append(np.stack(finite_triple(w2_dev_mat), axis=2).astype(np.float32))
            test_blocks.append(np.stack(finite_triple(w2_test_mat), axis=2).astype(np.float32))
            names_list.extend(["p3b_w2_score", "p3b_w2_rank", "p3b_w2_gap"])
            del w2_dev_mat, w2_test_mat
        dev_feats = np.concatenate(dev_blocks, axis=2)
        test_feats = np.concatenate(test_blocks, axis=2)
        fnames = tuple(names_list)

    # 5. Fit 5 folds on DEV & predict Test
    log_stage(f"5/8 fitting 5-fold LightGBM ({len(fnames)} features x {width} cands)")
    labels = labels_for(dev_c, gold)
    dev_scores, models = base.fit_folds(method, dev_feats, labels, fold_of, fnames)
    dev_ranks, _ = ordered_ranks(dev_scores, dev_c, gold, width + 1)
    pre_hits = dev_ranks <= 10
    del dev_feats, base8_dev, base8_dev_150, large_dev_feat, large_dev_raw, large_dev_mat, p3a_dev_150, p3a_dev_mat
    gc.collect()
    log_stage("5b/8 predicting test scores")
    per_fold_test = np.stack([predict(m, test_feats) for m in models]).astype(np.float64)
    mean_test = per_fold_test.mean(axis=0)
    del test_feats, base8_test, large_test_raw, large_test_mat, p3a_test_150, p3a_test_mat
    gc.collect()

    # 6. Primary & Auxiliary 5-fold nested CSLS
    log_stage("6/8 computing 5-fold nested CSLS (candidate)")
    csls = compute_nested_csls(dev_scores, per_fold_test, dev_c, test_c, gold, fold_of)

    # 7. Compare vs frozen P3-A baseline (2,925 pre-CSLS, 2,957 DEV-nested, 2,976 primary nested)
    log_stage("7/8 computing 5-fold nested CSLS (P3-A baseline) & bootstrap")
    p3a_cache = np.load(P3A_SCORES_NPZ, allow_pickle=False)
    p3a_pre_hits = p3a_cache["dev_ranks"] <= 10
    p3a_csls = compute_nested_csls(p3a_cache["dev_scores"], p3a_cache["test_scores"],
                                   dev_cand_150, test_cand_150, gold, fold_of)
    del p3a_cache
    gc.collect()
    assert int(p3a_pre_hits.sum()) == 2925
    assert int(p3a_csls["nested_a_hits"].sum()) == 2957
    assert int(p3a_csls["nested_p_hits"].sum()) == 2976

    boot_r1_s1 = paired_bootstrap(pre_hits, p3a_pre_hits, RESAMPLES, BOOT_SEED)
    boot_r1_s2 = paired_bootstrap(csls["nested_a_hits"], p3a_csls["nested_a_hits"], RESAMPLES, BOOT_SEED)
    boot_r4 = paired_bootstrap(csls["nested_p_hits"], p3a_csls["nested_p_hits"], RESAMPLES, BOOT_SEED)
    r4_pass = bool(boot_r4["ci95"][0] > 0)

    extra_compare = None
    comp_top10 = None
    if args.compare_npz is not None:
        comp = np.load(args.compare_npz, allow_pickle=False)
        comp_hits = comp["primary_nested_hits"].astype(bool)
        comp_top10 = comp["test_top10"] if "test_top10" in comp else None
        boot_comp = paired_bootstrap(csls["nested_p_hits"], comp_hits, RESAMPLES, BOOT_SEED)
        boot_comp_fixed = paired_bootstrap(csls["fixed_deploy_p_hits"], comp_hits, RESAMPLES, BOOT_SEED)
        extra_compare = {
            "path": str(args.compare_npz),
            "baseline_primary_nested_hits": int(comp_hits.sum()),
            "diff": int(csls["nested_p_hits"].sum() - comp_hits.sum()),
            "pass": bool(boot_comp["ci95"][0] > 0),
            "fixed_deploy_10_035_med_primary": {
                "hits_at_10": int(csls["fixed_deploy_p_hits"].sum()),
                "diff_vs_baseline_primary_nested": int(csls["fixed_deploy_p_hits"].sum() - comp_hits.sum()),
                "pass": bool(boot_comp_fixed["ci95"][0] > 0),
                **boot_comp_fixed,
            },
            **boot_comp,
        }

    # 8. Build & validate final candidate CSV
    log_stage("8/8 building & validating candidate CSV")
    test_bank = Bank(mean_test / mean_test.std(), test_c)
    test_csls_scores = test_bank.apply(csls["final_method"], csls["final_params"])
    del test_bank
    new_top = np.take_along_axis(test_c, np.argsort(-test_csls_scores, axis=1, kind="stable")[:, :10], axis=1)

    positions = {item: i for i, item in enumerate(item_ids)}
    csv_path = args.output / "2024320196_final.csv"
    write_predictions(csv_path, test_qids, [[item_ids[i] for i in row] for row in new_top], item_ids)
    checked = validate_prediction_file(csv_path, test_qids, item_ids)
    with open(csv_path, newline="", encoding="utf-8") as handle:
        rows = list(csv.reader(handle))
    assert len(rows) - 1 == 19858
    assert [r[0] for r in rows[1:]] == list(test_qids)
    assert all(len(set(r[1:])) == 10 for r in rows[1:])
    assert all(i in positions for r in rows[1:] for i in r[1:])

    with open(P3A_CSV, newline="", encoding="utf-8") as handle:
        p3a_rows = list(csv.reader(handle))[1:]
    p3a_top = np.asarray([[positions[i] for i in r[1:11]] for r in p3a_rows])
    top1_same = float((new_top[:, 0] == p3a_top[:, 0]).mean())
    top10_overlap = float(np.mean([len(set(a) & set(b)) for a, b in zip(new_top.tolist(), p3a_top.tolist())]))

    np.savez(
        args.output / "scores.npz",
        dev_scores=dev_scores,
        dev_ranks=dev_ranks,
        test_scores=per_fold_test,
        test_csls_scores=test_csls_scores,
        test_top10=new_top,
        primary_nested_hits=csls["nested_p_hits"],
        aux_nested_hits=csls["nested_a_hits"],
    )

    if extra_compare is not None and comp_top10 is not None:
        extra_compare["vs_compare_csv"] = {
            "top1_agreement": round(float((new_top[:, 0] == comp_top10[:, 0]).mean()), 4),
            "top10_mean_overlap": round(float(np.mean([len(set(a) & set(b)) for a, b in zip(new_top.tolist(), comp_top10.tolist())])), 4),
            "top1_changed_queries": int((new_top[:, 0] != comp_top10[:, 0]).sum()),
        }

    csv_sha = sha(csv_path)
    summary = {
        "config": {
            "use_p3b": use_p3b,
            "p3b_variant": args.p3b_variant if use_p3b else None,
            "p3b_mask_top_k": args.p3b_mask_top_k if use_p3b else None,
            "use_a2": use_a2,
            "a2_variant": args.a2_variant if use_a2 else None,
            "use_p3b_w2": use_p3b_w2,
            "p3b_w2_dev_sha256": sha(args.p3b_w2_dev) if use_p3b_w2 else None,
            "p3b_w2_dev_cols_sha256": sha(args.p3b_w2_dev_cols) if use_p3b_w2 else None,
            "p3b_w2_test_sha256": sha(args.p3b_w2_test) if use_p3b_w2 else None,
            "p3b_w2_test_cols_sha256": sha(args.p3b_w2_test_cols) if use_p3b_w2 else None,
            "candidates_width": width,
            "n_features": len(fnames),
            "feature_names": list(fnames),
        },
        "submitted": False,
        "best_iterations": [int(m.best_iteration) for m in models],
        "fixed_deploy_10_035_med": {
            "primary_hits_at_10": int(csls["fixed_deploy_p_hits"].sum()),
            "aux_dev_hits_at_10": int(csls["fixed_deploy_a_hits"].sum()),
        },
        "grid_31_hits": {
            "primary": csls["primary_grid_hits"],
            "aux_dev": csls["aux_grid_hits"],
        },
        "r1_stage1_pre_csls": {
            "hits_at_10": int(pre_hits.sum()),
            "diff_vs_p3a_2925": int(pre_hits.sum() - 2925),
            "pass": bool(boot_r1_s1["ci95"][0] > 0),
            **boot_r1_s1,
        },
        "r1_stage2_aux_dev_nested": {
            "hits_at_10": int(csls["nested_a_hits"].sum()),
            "diff_vs_p3a_2957": int(csls["nested_a_hits"].sum() - 2957),
            "pass": bool(boot_r1_s2["ci95"][0] > 0),
            "selections": csls["sel_a"],
            **boot_r1_s2,
        },
        "r4_primary_nested": {
            "hits_at_10": int(csls["nested_p_hits"].sum()),
            "recall_at_10": int(csls["nested_p_hits"].sum()) / len(gold),
            "diff_vs_p3a_2976": int(csls["nested_p_hits"].sum() - 2976),
            "pass": r4_pass,
            "selections": csls["sel_p"],
            **boot_r4,
        },
        "r7_extra_compare": extra_compare,
        "final_all_folds_selection": {
            "method": csls["final_method"],
            "params": csls["final_params"],
            "full_dev_primary_hits_at_10": csls["full_dev_primary_hits"],
        },
        "hub_stats": {
            "test_pre_csls": hub_stats(mean_test, test_c),
            "test_post_csls": hub_stats(test_csls_scores, test_c),
        },
        "vs_p3a_076664_csv": {
            "top1_agreement": round(top1_same, 4),
            "top10_mean_overlap": round(top10_overlap, 4),
            "top1_changed_queries": int((new_top[:, 0] != p3a_top[:, 0]).sum()),
            "exact_csv_sha_match": bool(csv_sha == EXPECTED_P3A_CSV_SHA),
        },
        "candidate_csv": {
            "path": str(csv_path),
            "sha256": csv_sha,
            "rows": 19858,
            "validation": checked,
        },
        "elapsed_seconds": round(time.time() - started, 1),
    }
    write_json(args.output / "summary.json", summary)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
