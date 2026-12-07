"""Pre-registered §8.7 reference checks for P4 Gate ② (w2 Test R4):
1) Baseline ref 59331000 31-grid Primary Bank hits -> 30-setting win count vs w2
2) Active (2,811) vs Inactive (1,189) DEV query breakdown & bootstrap p-value
3) 3 pre-registered random control seeds (12345, 777, 123) on exact Primary Bank & DEV-only Bank
   (random N(0,1) placed ONLY in active top-30 cells identically on DEV and Test).
"""

import gc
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
    M3_SCORES_NPZ,
    P3A_DEV,
    P3A_TEST,
    RESAMPLES,
    RETRIEVED_LARGE,
    DIST_LARGE,
    batched_gather_dots,
    build_base8_200,
    compute_nested_csls,
)
from build_p3b_test_topk import restore_150_from_topk  # noqa: E402
from ce_ensemble_check import triple  # noqa: E402
from eval_p3_gate import finite_triple  # noqa: E402
from hubness_rerank_probe import Bank  # noqa: E402
from kaggle_large_test_session import read  # noqa: E402
from reviewmatch.artifacts import write_json  # noqa: E402
from reviewmatch.ce_fusion import STACK_FEATURES, ordered_ranks  # noqa: E402
from reviewmatch.lexical_rerank import labels_for, predict  # noqa: E402
from reviewmatch.lexical_trials import paired_bootstrap  # noqa: E402
import u50_feature_eval as evaluation  # noqa: E402
import u50_score_upgrade as base  # noqa: E402


P3B_DEV = ROOT / "runs/aws_p3b_deberta_20261202_retrieved/final_project/runs/aws_p3b_deberta_20261202/results/p3b_deberta_v3_large_q256/dev/scores.npy"
P3B_TEST_K100 = ROOT / "runs/p3b_test_k100_20261204/test_scores_cols_0_100.npy"
P3B_ORIG_COLS = ROOT / "runs/p3b_test_topk_order_20261202/col_order_19858x150.npy"
A2_EXTRA_DIR = ROOT / "runs/p3c_extra_diag_20261202"
A2_P3A_DEV = ROOT / "runs/kaggle_p3a_extra50_20261202_retrieved/dev_extra50_scores_4000x50.npy"
A2_P3A_TEST = ROOT / "runs/kaggle_p3a_extra50_20261202_retrieved/test_extra50_scores_19858x50.npy"
W2_DEV_SCORES = ROOT / "runs/kaggle_p4_dev_gates_20261204_retrieved/p2_dev_w2_top30_scores_4000x30.npy"
W2_DEV_COLS = ROOT / "dist/kaggle_p4_dev_gates_20261204/dataset/dev_w2_top30_cols.npy"
W2_TEST_SCORES = ROOT / "runs/p4_w2_test_merged_20261204/p2_test_w2_top30_scores_19858x30.npy"
W2_TEST_COLS = ROOT / "dist/kaggle_p4_w2_test_cols0_15_20261204/dataset/test_w2_top30_cols.npy"
BASE_RUN = ROOT / "runs/eval_p3b_k100_plus_a2_20261204"
W2_RUN = ROOT / "runs/eval_p4_w2_r4_20261204"
SEEDS = (12345, 777, 123)


def bootstrap_p_le_zero(cand_hits, base_hits, resamples=RESAMPLES, seed=BOOT_SEED):
    rng = np.random.default_rng(seed)
    diff = cand_hits.astype(np.int8) - base_hits.astype(np.int8)
    n = len(diff)
    idx = rng.integers(0, n, size=(resamples, n))
    means = diff[idx].mean(axis=1)
    return float((means <= 0).mean())


def main():
    t0 = time.time()
    context = evaluation.load_u50("../project_release", "runs/bm25_baseline_20261028", "experiments/u50_feature_eval.json")
    large_dev_feat, large_names = evaluation.read_features("runs/ce_large_ensemble_s7_20261125/add_large_s7.npz", context)
    large_dev_raw = large_dev_feat[:, :, 0].astype(np.float64)

    plan_large = read(DIST_LARGE / "plan.json")
    bound = base.bind_inputs(context["plan"], context["dataset"])
    bound["plan_screen"] = context["plan"]["screen"]
    gold = context["gold"]
    fold_of = context["fold_of"]
    method = context["method"]
    dev_cand_150 = context["candidates"]
    dev_signals = base.load_split(bound, "dev", context["dev"])
    test_signals = base.load_split(bound, "test", context["dataset"].test)
    del context
    gc.collect()

    test_prebuilt = base.build_candidates(test_signals, bound["plan_screen"])
    dev_extra50 = np.load(A2_EXTRA_DIR / "dev_extra50_rows.npy", allow_pickle=False)
    test_extra50 = np.load(A2_EXTRA_DIR / "test_extra50_rows.npy", allow_pickle=False)
    dev_c, base8_dev = build_base8_200(dev_signals, bound, "dev", dev_extra50)
    del dev_signals
    gc.collect()
    test_c, base8_test = build_base8_200(test_signals, bound, "test", test_extra50, prebuilt=test_prebuilt)
    del test_signals, test_prebuilt, bound
    gc.collect()

    # 1) Baseline 31-grid primary & aux hits directly from saved scores.npz
    base_npz = np.load(BASE_RUN / "scores.npz", allow_pickle=False)
    base_csls = compute_nested_csls(base_npz["dev_scores"], base_npz["test_scores"], dev_c, test_c, gold, fold_of)
    assert int(base_csls["nested_p_hits"].sum()) == 3189
    assert int(base_csls["fixed_deploy_p_hits"].sum()) == 3189
    assert int(base_csls["nested_a_hits"].sum()) == 3181
    assert int(base_csls["fixed_deploy_a_hits"].sum()) == 3180

    w2_npz = np.load(W2_RUN / "scores.npz", allow_pickle=False)
    w2_sum = json.loads((W2_RUN / "summary.json").read_text())
    w2_p_hits = w2_npz["primary_nested_hits"].astype(bool)
    base_p_hits = base_npz["primary_nested_hits"].astype(bool)
    w2_pre_hits = (w2_npz["dev_ranks"] <= 10).astype(bool)
    base_pre_hits = (base_npz["dev_ranks"] <= 10).astype(bool)

    w2_grid_p = w2_sum["grid_31_hits"]["primary"]
    w2_grid_a = w2_sum["grid_31_hits"]["aux_dev"]
    base_grid_p = base_csls["primary_grid_hits"]
    base_grid_a = base_csls["aux_grid_hits"]

    # Exclude index 0 (identity) for the 30 CSLS settings
    primary_30_wins = sum(w > b for w, b in zip(w2_grid_p[1:], base_grid_p[1:]))
    primary_30_ties = sum(w == b for w, b in zip(w2_grid_p[1:], base_grid_p[1:]))
    primary_30_losses = sum(w < b for w, b in zip(w2_grid_p[1:], base_grid_p[1:]))
    primary_30_diffs = [w - b for w, b in zip(w2_grid_p[1:], base_grid_p[1:])]
    aux_30_wins = sum(w > b for w, b in zip(w2_grid_a[1:], base_grid_a[1:]))

    # 2) Active vs Inactive DEV decomposition
    w2_dev_sc = np.load(W2_DEV_SCORES, allow_pickle=False)
    w2_dev_cl = np.load(W2_DEV_COLS, allow_pickle=False).astype(np.int64)
    w2_test_sc = np.load(W2_TEST_SCORES, allow_pickle=False)
    w2_test_cl = np.load(W2_TEST_COLS, allow_pickle=False).astype(np.int64)
    dev_active = np.isfinite(w2_dev_sc).any(axis=1)
    test_active = np.isfinite(w2_test_sc).any(axis=1)
    assert int(dev_active.sum()) == 2811
    assert int(test_active.sum()) == 14068

    def slice_stats(cand_h, base_h, mask):
        ch, bh = cand_h[mask], base_h[mask]
        boot = paired_bootstrap(ch, bh, RESAMPLES, BOOT_SEED)
        return {
            "n": int(mask.sum()),
            "base_hits": int(bh.sum()),
            "cand_hits": int(ch.sum()),
            "diff": int(ch.sum() - bh.sum()),
            "p_le_zero": round(bootstrap_p_le_zero(ch, bh), 5),
            **boot,
        }

    decomp = {
        "primary_nested_all": slice_stats(w2_p_hits, base_p_hits, np.ones(4000, dtype=bool)),
        "primary_nested_active_2811": slice_stats(w2_p_hits, base_p_hits, dev_active),
        "primary_nested_inactive_1189": slice_stats(w2_p_hits, base_p_hits, ~dev_active),
        "pre_csls_active_2811": slice_stats(w2_pre_hits, base_pre_hits, dev_active),
        "pre_csls_inactive_1189": slice_stats(w2_pre_hits, base_pre_hits, ~dev_active),
        "fold_diffs_primary_nested": [
            int(w2_p_hits[fold_of == f].sum() - base_p_hits[fold_of == f].sum())
            for f in np.unique(fold_of)
        ],
    }

    # 3) Build shared 20-feature baseline matrices once, then run 3 random control seeds
    large_pieces = [np.load(RETRIEVED_LARGE / "scores" / f"g{g}" / "test" / "scores.npy", allow_pickle=False) for g in range(len(plan_large["parts"]))]
    large_test_raw = np.concatenate(large_pieces, axis=1).astype(np.float64)
    del large_pieces
    large_dev_mat = np.concatenate([large_dev_raw, np.full((4000, 50), np.nan, dtype=np.float64)], axis=1)
    large_test_mat = np.concatenate([large_test_raw, np.full((19858, 50), np.nan, dtype=np.float64)], axis=1)

    p3a_dev_mat = np.concatenate([np.load(P3A_DEV, allow_pickle=False).astype(np.float64),
                                  np.load(A2_P3A_DEV, allow_pickle=False).astype(np.float64)], axis=1)
    p3a_test_mat = np.concatenate([np.load(P3A_TEST, allow_pickle=False).astype(np.float64),
                                   np.load(A2_P3A_TEST, allow_pickle=False).astype(np.float64)], axis=1)

    p3b_dev_150 = np.load(P3B_DEV, allow_pickle=False).astype(np.float64)
    m3_cache = np.load(M3_SCORES_NPZ, allow_pickle=False)
    m3_dev_s = m3_cache["dev_scores"].astype(np.float64)
    m3_scaled = np.empty_like(m3_dev_s)
    for f in np.unique(fold_of):
        rows = np.flatnonzero(fold_of == f)
        m3_scaled[rows] = m3_dev_s[rows] / m3_dev_s[rows].std()
    m3_csls_dev = Bank(m3_scaled, dev_cand_150).csls(k=3, lam=0.35, pad="median")
    topk_cols = np.argsort(-m3_csls_dev, axis=1, kind="stable")[:, :100]
    mask100 = np.zeros_like(m3_dev_s, dtype=bool)
    mask100[np.arange(len(m3_dev_s))[:, None], topk_cols] = True
    p3b_dev_mat = np.concatenate([np.where(mask100, p3b_dev_150, np.nan), np.full((4000, 50), np.nan)], axis=1)

    raw_tk = np.load(P3B_TEST_K100, allow_pickle=False)
    orig_c = np.load(P3B_ORIG_COLS, allow_pickle=False)[:, : raw_tk.shape[1]]
    p3b_test_150 = restore_150_from_topk(raw_tk, orig_c, width=150).astype(np.float64)
    p3b_test_mat = np.concatenate([p3b_test_150, np.full((19858, 50), np.nan)], axis=1)

    cat_m = np.load(A2_EXTRA_DIR / "catalog_mean.npy", allow_pickle=False)
    dev_m = np.load(A2_EXTRA_DIR / "dev_mean.npy", allow_pickle=False)
    test_m = np.load(A2_EXTRA_DIR / "test_mean.npy", allow_pickle=False)
    p3c_dev_mat = batched_gather_dots(dev_m, cat_m, dev_c)
    p3c_test_mat = batched_gather_dots(test_m, cat_m, test_c)
    del cat_m, dev_m, test_m, m3_cache

    dev_base20 = np.concatenate([
        base8_dev,
        np.stack(finite_triple(large_dev_mat), axis=2).astype(np.float32),
        np.stack(triple(p3a_dev_mat), axis=2).astype(np.float32),
        np.stack(finite_triple(p3b_dev_mat), axis=2).astype(np.float32),
        np.stack(triple(p3c_dev_mat), axis=2).astype(np.float32),
    ], axis=2)
    test_base20 = np.concatenate([
        base8_test,
        np.stack(finite_triple(large_test_mat), axis=2).astype(np.float32),
        np.stack(triple(p3a_test_mat), axis=2).astype(np.float32),
        np.stack(finite_triple(p3b_test_mat), axis=2).astype(np.float32),
        np.stack(triple(p3c_test_mat), axis=2).astype(np.float32),
    ], axis=2)
    fnames = (
        list(STACK_FEATURES) + list(large_names)
        + ["p3a_score", "p3a_rank", "p3a_gap"]
        + ["p3b_score", "p3b_rank", "p3b_gap"]
        + ["p3c_dense_score", "p3c_dense_rank", "p3c_dense_gap"]
        + ["p3b_w2_score", "p3b_w2_rank", "p3b_w2_gap"]
    )
    labels = labels_for(dev_c, gold)
    del base8_dev, base8_test, large_dev_mat, large_test_mat, p3a_dev_mat, p3a_test_mat, p3b_dev_mat, p3b_test_mat, p3c_dev_mat, p3c_test_mat
    gc.collect()

    controls = []
    for seed in SEEDS:
        st = time.time()
        rng = np.random.default_rng(seed)
        d_mat = np.full((4000, 200), np.nan, dtype=np.float64)
        d_vals = rng.standard_normal((int(dev_active.sum()), 30))
        d_rows = np.flatnonzero(dev_active)
        d_mat[d_rows[:, None], w2_dev_cl[d_rows]] = d_vals

        t_mat = np.full((19858, 200), np.nan, dtype=np.float64)
        t_vals = rng.standard_normal((int(test_active.sum()), 30))
        t_rows = np.flatnonzero(test_active)
        t_mat[t_rows[:, None], w2_test_cl[t_rows]] = t_vals

        df = np.concatenate([dev_base20, np.stack(finite_triple(d_mat), axis=2).astype(np.float32)], axis=2)
        tf = np.concatenate([test_base20, np.stack(finite_triple(t_mat), axis=2).astype(np.float32)], axis=2)
        ds, models = base.fit_folds(method, df, labels, fold_of, tuple(fnames))
        dr, _ = ordered_ranks(ds, dev_c, gold, 201)
        pre_h = int((dr <= 10).sum())
        pft = np.stack([predict(m, tf) for m in models]).astype(np.float64)
        del df, tf, d_mat, t_mat
        gc.collect()

        cc = compute_nested_csls(ds, pft, dev_c, test_c, gold, fold_of)
        bp = paired_bootstrap(cc["nested_p_hits"], base_p_hits, RESAMPLES, BOOT_SEED)
        bw = paired_bootstrap(w2_p_hits, cc["nested_p_hits"], RESAMPLES, BOOT_SEED)
        p30_w = sum(c > b for c, b in zip(cc["primary_grid_hits"][1:], base_grid_p[1:]))
        a30_w = sum(c > b for c, b in zip(cc["aux_grid_hits"][1:], base_grid_a[1:]))
        controls.append({
            "seed": seed,
            "pre_csls_hits": pre_h,
            "primary_nested_hits": int(cc["nested_p_hits"].sum()),
            "primary_fixed_deploy_hits": int(cc["fixed_deploy_p_hits"].sum()),
            "aux_nested_hits": int(cc["nested_a_hits"].sum()),
            "aux_fixed_deploy_hits": int(cc["fixed_deploy_a_hits"].sum()),
            "primary_30_csls_gt_base": p30_w,
            "aux_30_csls_gt_base": a30_w,
            "diff_vs_base_3189": int(cc["nested_p_hits"].sum() - 3189),
            "ci95_vs_base_3189": bp["ci95"],
            "w2_minus_ctrl_primary_nested": int(w2_p_hits.sum() - cc["nested_p_hits"].sum()),
            "w2_vs_ctrl_ci95": bw["ci95"],
            "w2_vs_ctrl_wins_losses": [bw["wins"], bw["losses"]],
            "elapsed_seconds": round(time.time() - st, 1),
        })
        print(f"Control seed={seed}: pre={pre_h}, prim_nested={cc['nested_p_hits'].sum()}, prim_deploy={cc['fixed_deploy_p_hits'].sum()}, aux_deploy={cc['fixed_deploy_a_hits'].sum()}, prim30={p30_w}/30", flush=True)

    out = {
        "baseline_grid_31_primary": base_grid_p,
        "w2_grid_31_primary": w2_grid_p,
        "w2_vs_base_30_csls_primary": {
            "wins": primary_30_wins,
            "ties": primary_30_ties,
            "losses": primary_30_losses,
            "min_diff": int(min(primary_30_diffs)),
            "median_diff": float(np.median(primary_30_diffs)),
            "max_diff": int(max(primary_30_diffs)),
        },
        "w2_vs_base_30_csls_aux_dev": {"wins": aux_30_wins},
        "decomposition": decomp,
        "random_controls_3_seeds": controls,
        "elapsed_seconds": round(time.time() - t0, 1),
    }
    write_json(W2_RUN / "controls_and_diag.json", out)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
