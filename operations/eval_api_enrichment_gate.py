"""Pre-registered API product enrichment 2-stage DEV gate + R4 evaluator (docs/P4_DIRECTION_CLAUDE_20261204.md §27, §30).

Format identical to ELECTRA gate:
  - Baseline: adopted stack (26-feat if ELECTRA passes R4, else 23-feat) under inner5 (seed 42).
  - DEV 2-stage gate (default):
      Stage 1: DEV pre-CSLS hits@10 (paired bootstrap 10,000, seed 42) -> 95% CI lower bound > 0.
      Stage 2: DEV-only bank (fold-wise std scaled) fixed CSLS (10, 0.35, median) -> 95% CI lower bound > 0.
      Both stages must pass before building Test features / running R4.
  - R4 mode (--r4 --test-features ... --base-r4-npz ...):
      Primary Nested (DEV fold + 19,858 Test bank, 31-config grid) vs adopted baseline Primary Nested,
      95% CI lower bound > 0 AND point estimate > 3,209, plus validated candidate CSV (NEVER submitted).
"""

import argparse
import csv
import gc
from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "operations"))
sys.path.insert(0, str(ROOT / "src"))

from build_p3_final_submission import (  # noqa: E402
    CSLS_GRID,
    DIST_LARGE,
    M3_SCORES_NPZ,
    P3A_DEV,
    P3A_TEST,
    RETRIEVED_LARGE,
    batched_gather_dots,
    build_base8_200,
    compute_nested_csls,
    hub_stats,
)
from build_p3b_test_topk import restore_150_from_topk  # noqa: E402
from ce_ensemble_check import triple  # noqa: E402
from eval_p3_gate import finite_triple  # noqa: E402
from eval_p3b_2k_h2 import build_dev_stack, fit_inner5_models, h2_fixed_csls_hits  # noqa: E402
from eval_p4_electra_dev_gate import bootstrap_summary, sha256_file  # noqa: E402
from eval_p4_ranker_precheck import (  # noqa: E402
    A2_EXTRA_DIR,
    A2_P3A_DEV,
    A2_P3A_TEST,
    P3B_DEV,
    P3B_ORIG_COLS,
    P3B_TEST_K100,
    REF_59331000_NPZ,
    W2_DEV_COLS,
    W2_DEV_SCORES,
    W2_TEST_COLS,
    W2_TEST_SCORES,
    fit_inner5_bagging,
)
from eval_p4a_electra_r4 import (  # noqa: E402
    BASE_INNER5_NPZ,
    ELECTRA_DEV_SCORES,
    EXPECTED_BASE_INNER5_SHA,
    EXPECTED_ELECTRA_DEV_SHA,
    PREPARED_TOP50_DIR,
)
from hubness_rerank_probe import Bank, gold_ranks  # noqa: E402
from kaggle_large_test_session import read  # noqa: E402
from reviewmatch.artifacts import write_json  # noqa: E402
from reviewmatch.ce_fusion import STACK_FEATURES, ordered_ranks  # noqa: E402
from reviewmatch.lexical_rerank import labels_for  # noqa: E402
from reviewmatch.predictions import validate_prediction_file, write_predictions  # noqa: E402
import u50_feature_eval as evaluation  # noqa: E402
import u50_score_upgrade as base  # noqa: E402


def dev_nested_csls(dev_scores, dev_c, gold, fold_of):
    folds = np.unique(fold_of)
    scaled = np.empty_like(dev_scores, dtype=np.float64)
    for f in folds:
        rows = np.flatnonzero(fold_of == f)
        scaled[rows] = dev_scores[rows] / dev_scores[rows].std()
    bank = Bank(scaled, dev_c)
    rank_a = np.stack([gold_ranks(bank.apply(m, p), dev_c, gold) for m, p in CSLS_GRID])
    hit_a = rank_a <= 10
    grid_hits = [int(h.sum()) for h in hit_a]
    deploy_idx = next(i for i, (m, p) in enumerate(CSLS_GRID) if m == "csls" and p == {"k": 10, "lam": 0.35, "pad": "median"})
    nested_hits = np.zeros(len(gold), dtype=bool)
    sels = []
    for f in folds:
        train_m = fold_of != f
        val_m = fold_of == f
        best_i = int(np.argmax([int(hit_a[i, train_m].sum()) for i in range(len(CSLS_GRID))]))
        nested_hits[val_m] = hit_a[best_i, val_m]
        sels.append({"fold": int(f), "method": CSLS_GRID[best_i][0], "params": CSLS_GRID[best_i][1]})
    return {
        "fixed_deploy_hits": hit_a[deploy_idx],
        "nested_hits": nested_hits,
        "grid_hits": grid_hits,
        "selections": sels,
    }


def load_api_npz(path: Path, expected_cand: np.ndarray, expected_shape):
    with np.load(path, allow_pickle=False) as saved:
        cands = saved["candidates"].astype(np.int64)
        feats = saved["features"].astype(np.float32)
        names = tuple(saved["names"].tolist())
    if not np.array_equal(cands, expected_cand):
        raise ValueError(f"{path}: candidate matrix does not match 200-candidate stack")
    if feats.shape != expected_shape:
        raise ValueError(f"{path}: expected shape {expected_shape}, got {feats.shape}")
    if np.isinf(feats).any():
        raise ValueError(f"{path}: contains non-finite +/-inf values")
    return feats, names


def run_dev_gate(args):
    t0 = time.time()
    data = build_dev_stack(args.base_stack)
    dev_x, fnames = data["dev_x"], data["fnames"]
    dev_c, gold, fold_of, labels, method = data["dev_c"], data["gold"], data["fold_of"], data["labels"], data["method"]

    api_dev_feat, api_names = load_api_npz(args.dev_features, dev_c, (4000, 200, 3))
    cand_x = np.concatenate([dev_x, api_dev_feat], axis=2)
    cand_names = fnames + api_names

    # Baseline inner5 seed 42 (verify exact anchor)
    base_scores, _, base_iters = fit_inner5_models(method, dev_x, labels, fold_of, fnames, rseed=42, n_inner=5)
    base_pre_ranks, _ = ordered_ranks(base_scores, dev_c, gold, 201)
    base_pre_hits = base_pre_ranks <= 10
    base_dev_csls = dev_nested_csls(base_scores, dev_c, gold, fold_of)
    if args.base_stack == 23:
        assert int(base_pre_hits.sum()) == 3179 and int(base_dev_csls["fixed_deploy_hits"].sum()) == 3213
    else:
        assert int(base_pre_hits.sum()) == 3205 and int(base_dev_csls["fixed_deploy_hits"].sum()) == 3237

    # Candidate inner5 seed 42
    cand_scores, _, cand_iters = fit_inner5_models(method, cand_x, labels, fold_of, cand_names, rseed=42, n_inner=5)
    cand_pre_ranks, _ = ordered_ranks(cand_scores, dev_c, gold, 201)
    cand_pre_hits = cand_pre_ranks <= 10
    cand_dev_csls = dev_nested_csls(cand_scores, dev_c, gold, fold_of)

    s1 = bootstrap_summary(cand_pre_hits, base_pre_hits)
    s2 = bootstrap_summary(cand_dev_csls["fixed_deploy_hits"], base_dev_csls["fixed_deploy_hits"])
    ref_nested = bootstrap_summary(cand_dev_csls["nested_hits"], base_dev_csls["nested_hits"])
    non_id = [i for i, (m, _) in enumerate(CSLS_GRID) if m != "identity"]
    grid_deltas = [cand_dev_csls["grid_hits"][i] - base_dev_csls["grid_hits"][i] for i in non_id]
    overall_pass = bool(s1["pass_ci_low_gt_zero"] and s2["pass_ci_low_gt_zero"])

    args.output.mkdir(parents=True, exist_ok=True)
    summary = {
        "mode": "dev_2stage_gate",
        "gate_rule": "inner5 (seed 42): Stage 1 pre-CSLS 95% CI low > 0 AND Stage 2 DEV-only fixed CSLS (10, 0.35, median) 95% CI low > 0",
        "base_stack": args.base_stack,
        "cand_features": len(cand_names),
        "overall_dev_gate_pass": overall_pass,
        "inputs": {
            "dev_features": str(args.dev_features),
            "dev_features_sha256": sha256_file(args.dev_features),
            "api_feature_names": list(api_names),
            "missing_share": round(float(np.isnan(api_dev_feat[:, :, 0]).mean()), 6),
            "script_sha256": sha256_file(__file__),
        },
        "stage1_pre_csls": s1,
        "stage2_dev_fixed_csls": s2,
        "ref_dev_nested_csls": ref_nested,
        "ref_30_config_dev_grid": {
            "wins_gt_base": sum(d > 0 for d in grid_deltas),
            "ties": sum(d == 0 for d in grid_deltas),
            "losses": sum(d < 0 for d in grid_deltas),
            "min_delta": min(grid_deltas),
            "median_delta": float(np.median(grid_deltas)),
            "max_delta": max(grid_deltas),
        },
        "base_best_iterations": base_iters,
        "cand_best_iterations": cand_iters,
        "elapsed_seconds": round(time.time() - t0, 1),
    }
    write_json(args.output / "summary.json", summary)
    print(
        f"=== API DEV 2-STAGE GATE (base={args.base_stack} -> {len(cand_names)}): {'PASS' if overall_pass else 'FAIL'} ===\n"
        f"  S1 pre-CSLS: {s1['base_hits']} -> {s1['cand_hits']} ({s1['delta_hits']:+d}, CI [{s1['ci_low_pct_pt']:+.4f}, {s1['ci_high_pct_pt']:+.4f}]%p)\n"
        f"  S2 DEV-CSLS: {s2['base_hits']} -> {s2['cand_hits']} ({s2['delta_hits']:+d}, CI [{s2['ci_low_pct_pt']:+.4f}, {s2['ci_high_pct_pt']:+.4f}]%p)\n"
        f"  Ref nested:  {ref_nested['base_hits']} -> {ref_nested['cand_hits']} ({ref_nested['delta_hits']:+d}) | 30-grid wins: {summary['ref_30_config_dev_grid']['wins_gt_base']}/30",
        flush=True,
    )


def run_r4(args):
    t0 = time.time()
    if args.test_features is None or args.base_r4_npz is None:
        raise ValueError("--r4 requires --test-features and --base-r4-npz")
    if args.base_stack == 26 and args.electra_test_scores is None:
        raise ValueError("--r4 with --base-stack 26 requires --electra-test-scores")

    base_npz = np.load(args.base_r4_npz, allow_pickle=False)
    base_prim_nested_hits = base_npz["primary_nested_hits"].astype(bool)
    base_prim_deploy_hits = base_npz["primary_fixed_deploy_hits"].astype(bool)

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
    dev_signals = base.load_split(bound, "dev", context["dev"])
    test_signals = base.load_split(bound, "test", context["dataset"].test)
    test_qids = test_signals["query_ids"]
    del context
    gc.collect()

    test_prebuilt = base.build_candidates(test_signals, bound["plan_screen"])
    dev_extra50 = np.load(A2_EXTRA_DIR / "dev_extra50_rows.npy", allow_pickle=False)
    test_extra50 = np.load(A2_EXTRA_DIR / "test_extra50_rows.npy", allow_pickle=False)
    dev_c, base8_dev = build_base8_200(dev_signals, bound, "dev", dev_extra50)
    del dev_signals
    test_c, base8_test = build_base8_200(test_signals, bound, "test", test_extra50, prebuilt=test_prebuilt)
    del test_signals, test_prebuilt, bound
    gc.collect()

    api_dev_feat, api_names = load_api_npz(args.dev_features, dev_c, (4000, 200, 3))
    api_test_feat, api_names_t = load_api_npz(args.test_features, test_c, (19858, 200, 3))
    assert api_names == api_names_t

    large_pieces = [np.load(RETRIEVED_LARGE / "scores" / f"g{g}" / "test" / "scores.npy", allow_pickle=False) for g in range(len(plan_large["parts"]))]
    large_test_raw = np.concatenate(large_pieces, axis=1).astype(np.float64)
    del large_pieces
    large_dev_mat = np.concatenate([large_dev_raw, np.full((4000, 50), np.nan)], axis=1)
    large_test_mat = np.concatenate([large_test_raw, np.full((19858, 50), np.nan)], axis=1)
    p3a_dev_mat = np.concatenate([np.load(P3A_DEV, allow_pickle=False).astype(np.float64), np.load(A2_P3A_DEV, allow_pickle=False).astype(np.float64)], axis=1)
    p3a_test_mat = np.concatenate([np.load(P3A_TEST, allow_pickle=False).astype(np.float64), np.load(A2_P3A_TEST, allow_pickle=False).astype(np.float64)], axis=1)

    p3b_dev_150 = np.load(P3B_DEV, allow_pickle=False).astype(np.float64)
    m3_cache = np.load(M3_SCORES_NPZ, allow_pickle=False)
    m3_dev_s = m3_cache["dev_scores"].astype(np.float64)
    m3_scaled = np.empty_like(m3_dev_s)
    for f in np.unique(fold_of):
        rows = np.flatnonzero(fold_of == f)
        m3_scaled[rows] = m3_dev_s[rows] / m3_dev_s[rows].std()
    topk_cols = np.argsort(-Bank(m3_scaled, dev_cand_150).csls(k=3, lam=0.35, pad="median"), axis=1, kind="stable")[:, :100]
    mask100 = np.zeros_like(m3_dev_s, dtype=bool)
    mask100[np.arange(len(m3_dev_s))[:, None], topk_cols] = True
    p3b_dev_mat = np.concatenate([np.where(mask100, p3b_dev_150, np.nan), np.full((4000, 50), np.nan)], axis=1)
    raw_tk = np.load(P3B_TEST_K100, allow_pickle=False)
    orig_c = np.load(P3B_ORIG_COLS, allow_pickle=False)[:, : raw_tk.shape[1]]
    p3b_test_mat = np.concatenate([restore_150_from_topk(raw_tk, orig_c, width=150).astype(np.float64), np.full((19858, 50), np.nan)], axis=1)

    cat_m = np.load(A2_EXTRA_DIR / "catalog_mean.npy", allow_pickle=False)
    dev_m = np.load(A2_EXTRA_DIR / "dev_mean.npy", allow_pickle=False)
    test_m = np.load(A2_EXTRA_DIR / "test_mean.npy", allow_pickle=False)
    p3c_dev_mat = batched_gather_dots(dev_m, cat_m, dev_c)
    p3c_test_mat = batched_gather_dots(test_m, cat_m, test_c)
    del cat_m, dev_m, test_m, m3_cache

    w2_dev_mat = np.full((4000, 200), np.nan, dtype=np.float64)
    w2_dev_mat[np.arange(4000)[:, None], np.load(W2_DEV_COLS, allow_pickle=False).astype(np.int64)] = np.load(W2_DEV_SCORES, allow_pickle=False).astype(np.float64)
    w2_test_mat = np.full((19858, 200), np.nan, dtype=np.float64)
    w2_test_mat[np.arange(19858)[:, None], np.load(W2_TEST_COLS, allow_pickle=False).astype(np.int64)] = np.load(W2_TEST_SCORES, allow_pickle=False).astype(np.float64)

    dev_blocks = [
        base8_dev,
        np.stack(finite_triple(large_dev_mat), axis=2).astype(np.float32),
        np.stack(triple(p3a_dev_mat), axis=2).astype(np.float32),
        np.stack(finite_triple(p3b_dev_mat), axis=2).astype(np.float32),
        np.stack(triple(p3c_dev_mat), axis=2).astype(np.float32),
        np.stack(finite_triple(w2_dev_mat), axis=2).astype(np.float32),
    ]
    test_blocks = [
        base8_test,
        np.stack(finite_triple(large_test_mat), axis=2).astype(np.float32),
        np.stack(triple(p3a_test_mat), axis=2).astype(np.float32),
        np.stack(finite_triple(p3b_test_mat), axis=2).astype(np.float32),
        np.stack(triple(p3c_test_mat), axis=2).astype(np.float32),
        np.stack(finite_triple(w2_test_mat), axis=2).astype(np.float32),
    ]
    fnames = list(STACK_FEATURES) + list(large_names) + [
        "p3a_score", "p3a_rank", "p3a_gap",
        "p3b_score", "p3b_rank", "p3b_gap",
        "p3c_dense_score", "p3c_dense_rank", "p3c_dense_gap",
        "p3b_w2_score", "p3b_w2_rank", "p3b_w2_gap",
    ]
    if args.base_stack == 26:
        assert sha256_file(ELECTRA_DEV_SCORES) == EXPECTED_ELECTRA_DEV_SHA
        ref_npz = np.load(REF_59331000_NPZ, allow_pickle=False)
        ref_dev_top50_cols = np.argsort(-ref_npz["dev_scores"].astype(np.float64), axis=1, kind="stable")[:, :50]
        del ref_npz
        prep_test_cols = np.load(PREPARED_TOP50_DIR / "test_top50_cols.npy", allow_pickle=False).astype(np.int64)
        el_dev_mat = np.full((4000, 200), np.nan, dtype=np.float64)
        el_dev_mat[np.arange(4000)[:, None], ref_dev_top50_cols] = np.load(ELECTRA_DEV_SCORES, allow_pickle=False).astype(np.float64)
        el_test_mat = np.full((19858, 200), np.nan, dtype=np.float64)
        el_test_mat[np.arange(19858)[:, None], prep_test_cols] = np.load(args.electra_test_scores, allow_pickle=False).astype(np.float64)
        dev_blocks.append(np.stack(finite_triple(el_dev_mat), axis=2).astype(np.float32))
        test_blocks.append(np.stack(finite_triple(el_test_mat), axis=2).astype(np.float32))
        fnames += ["electra_score", "electra_rank", "electra_gap"]

    dev_blocks.append(api_dev_feat)
    test_blocks.append(api_test_feat)
    fnames = tuple(fnames + list(api_names))
    dev_x = np.concatenate(dev_blocks, axis=2)
    test_x = np.concatenate(test_blocks, axis=2)
    del dev_blocks, test_blocks
    gc.collect()

    labels = labels_for(dev_c, gold)
    cand_dev_scores, cand_per_fold_test, cand_iters = fit_inner5_bagging(method, dev_x, test_x, labels, fold_of, fnames, rseed=42)
    cand_dev_ranks, _ = ordered_ranks(cand_dev_scores, dev_c, gold, 201)
    cand_pre_hits = cand_dev_ranks <= 10
    cand_csls = compute_nested_csls(cand_dev_scores, cand_per_fold_test, dev_c, test_c, gold, fold_of)

    r4_prim = bootstrap_summary(cand_csls["nested_p_hits"], base_prim_nested_hits)
    r4_pass = bool(r4_prim["pass_ci_low_gt_zero"] and r4_prim["cand_hits"] > 3209)
    ref_fixed = bootstrap_summary(cand_csls["fixed_deploy_p_hits"], base_prim_deploy_hits)

    args.output.mkdir(parents=True, exist_ok=True)
    mean_test = cand_per_fold_test.mean(axis=0)
    test_csls_scores = Bank(mean_test / mean_test.std(), test_c).apply(cand_csls["final_method"], cand_csls["final_params"])
    new_top = np.take_along_axis(test_c, np.argsort(-test_csls_scores, axis=1, kind="stable")[:, :10], axis=1)
    csv_path = args.output / "2024320196_final.csv"
    write_predictions(csv_path, test_qids, [[item_ids[i] for i in row] for row in new_top], item_ids)
    checked = validate_prediction_file(csv_path, test_qids, item_ids)
    csv_sha = sha256_file(csv_path)

    npz_path = args.output / f"cand{len(fnames)}_api_inner5_r4_seed42.npz"
    np.savez(
        npz_path,
        dev_scores=cand_dev_scores,
        dev_ranks=cand_dev_ranks,
        test_scores=cand_per_fold_test,
        test_csls_scores=test_csls_scores,
        test_top10=new_top,
        pre_hits=cand_pre_hits,
        aux_fixed_deploy_hits=cand_csls["fixed_deploy_a_hits"],
        aux_nested_hits=cand_csls["nested_a_hits"],
        primary_fixed_deploy_hits=cand_csls["fixed_deploy_p_hits"],
        primary_nested_hits=cand_csls["nested_p_hits"],
    )
    summary = {
        "mode": "r4",
        "submitted": False,
        "base_stack": args.base_stack,
        "cand_features": len(fnames),
        "overall_r4_pass": r4_pass,
        "r4_primary_nested": r4_prim,
        "r4_primary_nested_selections": cand_csls["sel_p"],
        "ref_primary_fixed_deploy": ref_fixed,
        "final_all_folds_selection": {"method": cand_csls["final_method"], "params": cand_csls["final_params"], "full_dev_primary_hits_at_10": cand_csls["full_dev_primary_hits"]},
        "candidate_csv": {"path": str(csv_path), "sha256": csv_sha, "rows": 19858, "validation": checked},
        "cand_npz": {"path": str(npz_path), "sha256": sha256_file(npz_path)},
        "hub_stats": {"test_pre_csls": hub_stats(mean_test, test_c), "test_post_csls": hub_stats(test_csls_scores, test_c)},
        "cand_best_iterations": cand_iters,
        "elapsed_seconds": round(time.time() - t0, 1),
    }
    write_json(args.output / "summary.json", summary)
    print(f"=== API R4 ({args.base_stack} -> {len(fnames)}): {'PASS' if r4_pass else 'FAIL'} | {r4_prim['base_hits']} -> {r4_prim['cand_hits']} ({r4_prim['delta_hits']:+d}) | CSV SHA {csv_sha[:12]}... ===", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--base-stack", type=int, choices=(23, 26), default=26)
    parser.add_argument("--dev-features", type=Path, help="Path to dev_features_4000x200x3.npz")
    parser.add_argument("--test-features", type=Path, help="Path to test_features_19858x200x3.npz (for --r4)")
    parser.add_argument("--base-r4-npz", type=Path, help="Archived inner5 baseline .npz for --r4 comparison")
    parser.add_argument("--electra-test-scores", type=Path, help="Path to electra_test_top50_scores_19858x50.npy (for --r4 --base-stack 26)")
    parser.add_argument("--r4", action="store_true")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--self-check", action="store_true", help="Verify imports and helper functions without fitting")
    args = parser.parse_args()

    if args.self_check:
        t0 = time.time()
        # 1. Fast unit check of dev_nested_csls on synthetic scores
        rng = np.random.default_rng(42)
        s = rng.standard_normal((50, 10))
        c = np.tile(np.arange(10, dtype=np.int64), (50, 1))
        g = np.zeros(50, dtype=np.int64)
        f = np.repeat(np.arange(5, dtype=np.int64), 10)
        res = dev_nested_csls(s, c, g, f)
        assert res["fixed_deploy_hits"].shape == (50,) and res["nested_hits"].shape == (50,) and len(res["grid_hits"]) == 31

        # 2. Real baseline stack OOF bit-exact anchor reproduction (Claude §31 #3)
        data = build_dev_stack(args.base_stack)
        base_scores, _, _ = fit_inner5_models(
            data["method"], data["dev_x"], data["labels"], data["fold_of"], data["fnames"], rseed=42, n_inner=5
        )
        base_pre_ranks, _ = ordered_ranks(base_scores, data["dev_c"], data["gold"], 201)
        pre_hits = int((base_pre_ranks <= 10).sum())
        csls = dev_nested_csls(base_scores, data["dev_c"], data["gold"], data["fold_of"])
        fix_hits = int(csls["fixed_deploy_hits"].sum())
        nest_hits = int(csls["nested_hits"].sum())
        if args.base_stack == 23:
            assert sha256_file(BASE_INNER5_NPZ) == EXPECTED_BASE_INNER5_SHA
            arch = np.load(BASE_INNER5_NPZ, allow_pickle=False)
            assert np.array_equal(base_scores, arch["dev_scores"].astype(np.float64)), "23-feat OOF not bit-equal to archive!"
            assert pre_hits == 3179 and fix_hits == 3213 and nest_hits == 3200
        else:
            assert pre_hits == 3205 and fix_hits == 3237 and nest_hits == 3234
        print(
            f"SELF-CHECK PASS (base_stack={args.base_stack}, {time.time() - t0:.1f}s): "
            f"OOF anchor exact (pre={pre_hits}, dev_fixed={fix_hits}, dev_nested={nest_hits}, bit_equal_23={args.base_stack == 23})",
            flush=True,
        )
        return
    if args.dev_features is None or args.output is None:
        parser.error("--dev-features and --output are required unless --self-check is passed")
    if args.r4:
        run_r4(args)
    else:
        run_dev_gate(args)


if __name__ == "__main__":
    main()
