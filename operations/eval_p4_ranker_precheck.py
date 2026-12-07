"""Pre-registered §8.10 CPU ranker variance pre-check (Option 3 Single vs Option 1 5-way Inner-CV Bagging).

Compares identically (hyperparameters unchanged):
  - 23-feature ② baseline with ranker seeds 42, 43, 44
  - 26-feature ② + N(0,1) random control in ref 59331000 pre-CSLS top-50 slots (seeds 12345, 777, 123; ranker seed 42)

Selection rule (pre-registered §8.10, Claude §17):
  Choose Option 1 iff BOTH:
    (i)  std(baseline Primary Nested across seeds 42/43/44) is smaller under Option 1 than Single, AND
    (ii) mean(baseline Primary Nested) - mean(random controls Primary Nested) is smaller under Option 1 than Single.
  Otherwise keep Option 3 (Single). Level relative to 3,209 is NOT used for selection.
"""

import copy
import gc
import hashlib
import json
from pathlib import Path
import sys
import time

import lightgbm
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "operations"))
sys.path.insert(0, str(ROOT / "src"))

from build_p3_final_submission import (  # noqa: E402
    DIST_LARGE,
    M3_SCORES_NPZ,
    P3A_DEV,
    P3A_TEST,
    RETRIEVED_LARGE,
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
from reviewmatch.lexical_rerank import labels_for, predict, train_ranker  # noqa: E402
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
REF_59331000_NPZ = ROOT / "runs/eval_p3b_k100_plus_a2_20261204/scores.npz"
OUT_DIR = ROOT / "runs/eval_p4_ranker_precheck_20261205"

BASE_SEEDS = (42, 43, 44)
CTRL_SEEDS = (12345, 777, 123)


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def fit_single(method, dev_x, test_x, labels, fold_of, names, rseed):
    m = copy.deepcopy(method)
    m["ranker"]["seed"] = int(rseed)
    dev_scores, models = base.fit_folds(m, dev_x, labels, fold_of, names)
    per_fold_test = np.stack([predict(mod, test_x) for mod in models]).astype(np.float64)
    best_iters = [int(mod.best_iteration) for mod in models]
    return dev_scores, per_fold_test, best_iters


def fit_inner5_bagging(method, dev_x, test_x, labels, fold_of, names, rseed, n_inner=5):
    """Option 1: 5-way disjoint inner early-stopping bagging per outer fold, hyperparameters unchanged."""
    folds = np.unique(fold_of)
    dev_scores = np.empty(labels.shape, dtype=np.float64)
    per_fold_test = np.empty((len(folds), test_x.shape[0], test_x.shape[1]), dtype=np.float64)
    best_iters = []
    for fi, fold in enumerate(folds):
        fit = np.flatnonzero(fold_of != fold)
        held = fold_of == fold
        shuffled = np.random.default_rng(int(rseed) + int(fold)).permutation(fit)
        stops = np.array_split(shuffled, n_inner)
        fold_dev_preds = []
        fold_test_preds = []
        fold_iters = []
        for j, stop in enumerate(stops):
            train_rows = np.setdiff1d(fit, stop)
            stop = np.sort(stop)
            ranker_cfg = {**method["ranker"], "seed": int(rseed) + 100 * int(fold) + 10 * int(j)}
            model = train_ranker(
                lightgbm, method["configuration"], ranker_cfg,
                dev_x[train_rows], labels[train_rows],
                dev_x[stop], labels[stop],
                feature_names=names,
            )
            fold_dev_preds.append(predict(model, dev_x[held]))
            fold_test_preds.append(predict(model, test_x))
            fold_iters.append(int(model.best_iteration))
        dev_scores[held] = np.mean(fold_dev_preds, axis=0)
        per_fold_test[fi] = np.mean(fold_test_preds, axis=0)
        best_iters.append(fold_iters)
    return dev_scores, per_fold_test, best_iters


def eval_variant(name, mode, method, dev_x, test_x, labels, dev_c, test_c, gold, fold_of, names, rseed, save_npz_path=None):
    t0 = time.time()
    if mode == "single":
        ds, pft, iters = fit_single(method, dev_x, test_x, labels, fold_of, names, rseed)
    else:
        ds, pft, iters = fit_inner5_bagging(method, dev_x, test_x, labels, fold_of, names, rseed)
    dr, _ = ordered_ranks(ds, dev_c, gold, 201)
    pre_hits = dr <= 10
    csls = compute_nested_csls(ds, pft, dev_c, test_c, gold, fold_of)
    npz_sha = None
    if save_npz_path is not None:
        np.savez(
            save_npz_path,
            dev_scores=ds,
            dev_ranks=dr,
            test_scores=pft,
            pre_hits=pre_hits,
            aux_fixed_deploy_hits=csls["fixed_deploy_a_hits"],
            aux_nested_hits=csls["nested_a_hits"],
            primary_fixed_deploy_hits=csls["fixed_deploy_p_hits"],
            primary_nested_hits=csls["nested_p_hits"],
        )
        npz_sha = sha256_file(save_npz_path)
    rec = {
        "name": name,
        "mode": mode,
        "ranker_seed": int(rseed),
        "pre_csls": int(pre_hits.sum()),
        "dev_only_fixed_deploy": int(csls["fixed_deploy_a_hits"].sum()),
        "dev_only_nested": int(csls["nested_a_hits"].sum()),
        "primary_fixed_deploy": int(csls["fixed_deploy_p_hits"].sum()),
        "primary_nested": int(csls["nested_p_hits"].sum()),
        "best_iterations": iters,
        "primary_selections": csls["sel_p"],
        "npz_path": str(save_npz_path) if save_npz_path is not None else None,
        "npz_sha256": npz_sha,
        "elapsed_seconds": round(time.time() - t0, 1),
    }
    print(
        f"[{mode:6s}] {name:24s} | pre={rec['pre_csls']} | dev_fix={rec['dev_only_fixed_deploy']} "
        f"| dev_nest={rec['dev_only_nested']} | prim_fix={rec['primary_fixed_deploy']} "
        f"| prim_nest={rec['primary_nested']} ({rec['elapsed_seconds']}s)",
        flush=True,
    )
    del ds, pft
    gc.collect()
    return rec


def main():
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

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

    # Fixed ref 59331000 pre-CSLS top-50 columns (DEV OOF / Test fold mean)
    ref_npz = np.load(REF_59331000_NPZ, allow_pickle=False)
    ref_dev_top50_cols = np.argsort(-ref_npz["dev_scores"].astype(np.float64), axis=1, kind="stable")[:, :50]
    ref_test_top50_cols = np.argsort(-ref_npz["test_scores"].mean(axis=0).astype(np.float64), axis=1, kind="stable")[:, :50]
    del ref_npz

    # Build shared 23-feature ② baseline tensors
    large_pieces = [np.load(RETRIEVED_LARGE / "scores" / f"g{g}" / "test" / "scores.npy", allow_pickle=False) for g in range(len(plan_large["parts"]))]
    large_test_raw = np.concatenate(large_pieces, axis=1).astype(np.float64)
    del large_pieces
    large_dev_mat = np.concatenate([large_dev_raw, np.full((4000, 50), np.nan)], axis=1)
    large_test_mat = np.concatenate([large_test_raw, np.full((19858, 50), np.nan)], axis=1)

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
    p3b_test_mat = np.concatenate([restore_150_from_topk(raw_tk, orig_c, width=150).astype(np.float64),
                                   np.full((19858, 50), np.nan)], axis=1)

    cat_m = np.load(A2_EXTRA_DIR / "catalog_mean.npy", allow_pickle=False)
    dev_m = np.load(A2_EXTRA_DIR / "dev_mean.npy", allow_pickle=False)
    test_m = np.load(A2_EXTRA_DIR / "test_mean.npy", allow_pickle=False)
    p3c_dev_mat = batched_gather_dots(dev_m, cat_m, dev_c)
    p3c_test_mat = batched_gather_dots(test_m, cat_m, test_c)
    del cat_m, dev_m, test_m, m3_cache

    w2_dev_sc = np.load(W2_DEV_SCORES, allow_pickle=False).astype(np.float64)
    w2_dev_cl = np.load(W2_DEV_COLS, allow_pickle=False).astype(np.int64)
    w2_dev_mat = np.full((4000, 200), np.nan, dtype=np.float64)
    w2_dev_mat[np.arange(4000)[:, None], w2_dev_cl] = w2_dev_sc

    w2_test_sc = np.load(W2_TEST_SCORES, allow_pickle=False).astype(np.float64)
    w2_test_cl = np.load(W2_TEST_COLS, allow_pickle=False).astype(np.int64)
    w2_test_mat = np.full((19858, 200), np.nan, dtype=np.float64)
    w2_test_mat[np.arange(19858)[:, None], w2_test_cl] = w2_test_sc

    dev_23 = np.concatenate([
        base8_dev,
        np.stack(finite_triple(large_dev_mat), axis=2).astype(np.float32),
        np.stack(triple(p3a_dev_mat), axis=2).astype(np.float32),
        np.stack(finite_triple(p3b_dev_mat), axis=2).astype(np.float32),
        np.stack(triple(p3c_dev_mat), axis=2).astype(np.float32),
        np.stack(finite_triple(w2_dev_mat), axis=2).astype(np.float32),
    ], axis=2)
    test_23 = np.concatenate([
        base8_test,
        np.stack(finite_triple(large_test_mat), axis=2).astype(np.float32),
        np.stack(triple(p3a_test_mat), axis=2).astype(np.float32),
        np.stack(finite_triple(p3b_test_mat), axis=2).astype(np.float32),
        np.stack(triple(p3c_test_mat), axis=2).astype(np.float32),
        np.stack(finite_triple(w2_test_mat), axis=2).astype(np.float32),
    ], axis=2)
    fnames_23 = tuple(
        list(STACK_FEATURES) + list(large_names)
        + ["p3a_score", "p3a_rank", "p3a_gap"]
        + ["p3b_score", "p3b_rank", "p3b_gap"]
        + ["p3c_dense_score", "p3c_dense_rank", "p3c_dense_gap"]
        + ["p3b_w2_score", "p3b_w2_rank", "p3b_w2_gap"]
    )
    fnames_26 = fnames_23 + ("rand_top50_score", "rand_top50_rank", "rand_top50_gap")
    labels = labels_for(dev_c, gold)
    del base8_dev, base8_test, large_dev_mat, large_test_mat, p3a_dev_mat, p3a_test_mat
    del p3b_dev_mat, p3b_test_mat, p3c_dev_mat, p3c_test_mat, w2_dev_mat, w2_test_mat
    gc.collect()

    results = {"single": {"baselines": [], "controls": []}, "inner5": {"baselines": [], "controls": []}}

    # 1. Baseline 23-feat seeds 42, 43, 44 under Single and Option 1 (inner5)
    for mode in ("single", "inner5"):
        for rseed in BASE_SEEDS:
            save_p = (OUT_DIR / f"base23_{mode}_seed{rseed}.npz") if rseed == 42 else None
            rec = eval_variant(
                f"base23_seed{rseed}", mode, method, dev_23, test_23, labels,
                dev_c, test_c, gold, fold_of, fnames_23, rseed, save_npz_path=save_p,
            )
            if mode == "single" and rseed == 42:
                assert rec["pre_csls"] == 3177, rec
                assert rec["dev_only_fixed_deploy"] == 3215, rec
                assert rec["primary_nested"] == 3209, rec
            results[mode]["baselines"].append(rec)

    # 2. Random control 3 seeds (12345, 777, 123) in ref 59331000 top-50 slots (ranker seed 42)
    for cseed in CTRL_SEEDS:
        rng = np.random.default_rng(cseed)
        d_mat = np.full((4000, 200), np.nan, dtype=np.float64)
        d_mat[np.arange(4000)[:, None], ref_dev_top50_cols] = rng.standard_normal((4000, 50))
        t_mat = np.full((19858, 200), np.nan, dtype=np.float64)
        t_mat[np.arange(19858)[:, None], ref_test_top50_cols] = rng.standard_normal((19858, 50))

        dev_26 = np.concatenate([dev_23, np.stack(finite_triple(d_mat), axis=2).astype(np.float32)], axis=2)
        test_26 = np.concatenate([test_23, np.stack(finite_triple(t_mat), axis=2).astype(np.float32)], axis=2)
        del d_mat, t_mat
        for mode in ("single", "inner5"):
            rec = eval_variant(
                f"ctrl_top50_seed{cseed}", mode, method, dev_26, test_26, labels,
                dev_c, test_c, gold, fold_of, fnames_26, 42,
            )
            results[mode]["controls"].append(rec)
        del dev_26, test_26
        gc.collect()

    # Compute exact pre-registered selection metrics
    summary_stats = {}
    for mode in ("single", "inner5"):
        b_prim = np.array([r["primary_nested"] for r in results[mode]["baselines"]], dtype=np.float64)
        c_prim = np.array([r["primary_nested"] for r in results[mode]["controls"]], dtype=np.float64)
        b_pre = np.array([r["pre_csls"] for r in results[mode]["baselines"]], dtype=np.float64)
        c_pre = np.array([r["pre_csls"] for r in results[mode]["controls"]], dtype=np.float64)
        b_dfix = np.array([r["dev_only_fixed_deploy"] for r in results[mode]["baselines"]], dtype=np.float64)
        c_dfix = np.array([r["dev_only_fixed_deploy"] for r in results[mode]["controls"]], dtype=np.float64)
        b_pfix = np.array([r["primary_fixed_deploy"] for r in results[mode]["baselines"]], dtype=np.float64)
        c_pfix = np.array([r["primary_fixed_deploy"] for r in results[mode]["controls"]], dtype=np.float64)
        summary_stats[mode] = {
            "base_prim_nested_mean": round(float(b_prim.mean()), 3),
            "base_prim_nested_std_ddof0": round(float(b_prim.std(ddof=0)), 3),
            "base_prim_nested_std_ddof1": round(float(b_prim.std(ddof=1)), 3),
            "ctrl_prim_nested_mean": round(float(c_prim.mean()), 3),
            "ctrl_drop_prim_nested_vs_base_mean": round(float(b_prim.mean() - c_prim.mean()), 3),
            "ctrl_drop_prim_nested_vs_seed42": round(float(b_prim[0] - c_prim.mean()), 3),
            "ctrl_drop_pre_csls_vs_base_mean": round(float(b_pre.mean() - c_pre.mean()), 3),
            "ctrl_drop_dev_fix_vs_base_mean": round(float(b_dfix.mean() - c_dfix.mean()), 3),
            "ctrl_drop_prim_fix_vs_base_mean": round(float(b_pfix.mean() - c_pfix.mean()), 3),
        }

    cond_i = summary_stats["inner5"]["base_prim_nested_std_ddof0"] < summary_stats["single"]["base_prim_nested_std_ddof0"]
    cond_ii = summary_stats["inner5"]["ctrl_drop_prim_nested_vs_base_mean"] < summary_stats["single"]["ctrl_drop_prim_nested_vs_base_mean"]
    selected_option = "option1_inner5_bagging" if (cond_i and cond_ii) else "option3_single_unchanged"

    out = {
        "rule": "Option 1 iff (i) baseline seed std (primary_nested) decreases AND (ii) mean(base) - mean(ctrl) drop decreases; else Option 3",
        "condition_i_std_reduced": bool(cond_i),
        "condition_ii_ctrl_drop_reduced": bool(cond_ii),
        "selected": selected_option,
        "summary_stats": summary_stats,
        "runs": results,
        "script_sha256": sha256_file(__file__),
        "elapsed_seconds": round(time.time() - t0, 1),
    }
    write_json(OUT_DIR / "summary.json", out)
    print("\n=== DECISION ===", selected_option, "| cond_i:", cond_i, "| cond_ii:", cond_ii, flush=True)
    print(json.dumps(summary_stats, indent=2), flush=True)


if __name__ == "__main__":
    main()
