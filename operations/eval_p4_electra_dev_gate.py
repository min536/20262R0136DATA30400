"""Pre-registered §8.10 / Claude §18 DEV 2-stage gate evaluation for P4-A ELECTRA-large.

Uses the confirmed Option 1 (inner5, 5-way disjoint inner early-stopping bagging) ranker
with seed=42 identically to base23_inner5_seed42.npz (SHA 39f7311d...).

Gates (10,000 paired bootstrap, seed=42, frozen 5 folds):
  - Stage 1 (pre-CSLS): candidate vs B_pre (3,179), 95% CI lower bound > 0
  - Stage 2 (DEV-only bank, fixed deploy (10, 0.35, median)): candidate vs B_dev_deploy (3,213), 95% CI lower bound > 0
  - Both must pass before requesting user approval for Test top-50 scoring.

Pre-registered reference metrics (§8.10 item 4):
  - DEV-only nested vs B_dev_nested (3,200)
  - DEV-only 30-config non-identity CSLS grid comparison vs inner5 baseline
  - 3 random controls (seeds 12345, 777, 123) in ref 59331000 top-50 slots under inner5 (seed 42)
  - ELECTRA standalone top-50 Recall@1/5/10/20/50 and MRR@10
"""

import argparse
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
    BOOT_SEED,
    CSLS_GRID,
    M3_SCORES_NPZ,
    P3A_DEV,
    RESAMPLES,
    batched_gather_dots,
    build_base8_200,
)
from ce_ensemble_check import triple  # noqa: E402
from eval_p3_gate import finite_triple  # noqa: E402
from hubness_rerank_probe import Bank, gold_ranks  # noqa: E402
from reviewmatch.artifacts import write_json  # noqa: E402
from reviewmatch.ce_fusion import STACK_FEATURES, ordered_ranks  # noqa: E402
from reviewmatch.lexical_rerank import labels_for, predict, train_ranker  # noqa: E402
from reviewmatch.lexical_trials import paired_bootstrap  # noqa: E402
import u50_feature_eval as evaluation  # noqa: E402
import u50_score_upgrade as base  # noqa: E402


P3B_DEV = ROOT / "runs/aws_p3b_deberta_20261202_retrieved/final_project/runs/aws_p3b_deberta_20261202/results/p3b_deberta_v3_large_q256/dev/scores.npy"
A2_EXTRA_DIR = ROOT / "runs/p3c_extra_diag_20261202"
A2_P3A_DEV = ROOT / "runs/kaggle_p3a_extra50_20261202_retrieved/dev_extra50_scores_4000x50.npy"
W2_DEV_SCORES = ROOT / "runs/kaggle_p4_dev_gates_20261204_retrieved/p2_dev_w2_top30_scores_4000x30.npy"
W2_DEV_COLS = ROOT / "dist/kaggle_p4_dev_gates_20261204/dataset/dev_w2_top30_cols.npy"
REF_59331000_NPZ = ROOT / "runs/eval_p3b_k100_plus_a2_20261204/scores.npz"
PREPARED_TOP50_DIR = ROOT / "prepared/ce_20261205_electra_top50"
BASE_INNER5_NPZ = ROOT / "runs/eval_p4_ranker_precheck_20261205/base23_inner5_seed42.npz"
EXPECTED_BASE_INNER5_SHA = "39f7311dcbac5e1b8461b38679846cc679ad45f53946cf1782b5939116c2b4dc"
CTRL_SEEDS = (12345, 777, 123)


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def bootstrap_summary(cand_hits, base_hits, resamples=RESAMPLES, seed=BOOT_SEED):
    cand_b = np.asarray(cand_hits, dtype=bool)
    base_b = np.asarray(base_hits, dtype=bool)
    bs = paired_bootstrap(cand_b, base_b, resamples=resamples, seed=seed)
    rng = np.random.default_rng(seed)
    diff = cand_b.astype(np.float64) - base_b.astype(np.float64)
    samples = np.empty(resamples, dtype=np.float64)
    for start in range(0, resamples, 500):
        rows = rng.integers(0, len(diff), size=(min(500, resamples - start), len(diff)))
        samples[start : start + len(rows)] = diff[rows].mean(axis=1)
    p_le_zero = float((samples <= 0.0).mean())
    ci_low, ci_high = float(bs["ci95"][0]), float(bs["ci95"][1])
    return {
        "cand_hits": int(cand_b.sum()),
        "base_hits": int(base_b.sum()),
        "delta_hits": int(cand_b.sum() - base_b.sum()),
        "wins": int(bs["wins"]),
        "losses": int(bs["losses"]),
        "delta_pct_pt": round(100.0 * float(bs["recall_at_10_difference"]), 4),
        "ci_low_pct_pt": round(100.0 * ci_low, 4),
        "ci_high_pct_pt": round(100.0 * ci_high, 4),
        "p_diff_le_zero": round(p_le_zero, 5),
        "pass_ci_low_gt_zero": bool(ci_low > 0.0),
    }


def fit_inner5_dev_only(method, dev_x, labels, fold_of, names, rseed=42, n_inner=5):
    """Exact inner5 bagging matching operations/eval_p4_ranker_precheck.py (DEV OOF only)."""
    folds = np.unique(fold_of)
    dev_scores = np.empty(labels.shape, dtype=np.float64)
    best_iters = []
    for fold in folds:
        fit = np.flatnonzero(fold_of != fold)
        held = fold_of == fold
        shuffled = np.random.default_rng(int(rseed) + int(fold)).permutation(fit)
        stops = np.array_split(shuffled, n_inner)
        fold_dev_preds = []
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
            fold_iters.append(int(model.best_iteration))
        dev_scores[held] = np.mean(fold_dev_preds, axis=0)
        best_iters.append(fold_iters)
    return dev_scores, best_iters


def compute_dev_only_csls(dev_scores, dev_c, gold, fold_of):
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
        sel_a.append({"outer_fold": int(f), "method": CSLS_GRID[ba][0], "params": CSLS_GRID[ba][1], "outer_hits": int(hit_a[ba, mask].sum())})
    deploy_idx = CSLS_GRID.index(("csls", {"k": 10, "lam": 0.35, "pad": "median"}))
    return {
        "fixed_deploy_a_hits": hit_a[deploy_idx],
        "nested_a_hits": nested_a,
        "aux_grid_hits": [int(fh_a[i].sum()) for i in range(len(CSLS_GRID))],
        "sel_a": sel_a,
    }


def standalone_top50_metrics(scores, cand_rows, gold_rows):
    order = np.lexsort((np.broadcast_to(np.arange(scores.shape[1]), scores.shape), -scores), axis=1)
    ranked = np.take_along_axis(cand_rows, order, axis=1)
    match = ranked == gold_rows[:, None]
    ranks = np.where(match.any(axis=1), match.argmax(axis=1) + 1, scores.shape[1] + 1)
    out = {f"hits_at_{k}": int((ranks <= k).sum()) for k in (1, 5, 10, 20, 50)}
    out["recall_at_10"] = round(out["hits_at_10"] / len(ranks), 6)
    out["mrr_at_10"] = round(float(np.where(ranks <= 10, 1.0 / ranks, 0.0).mean()), 6)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--electra-dev-scores", type=Path, required=True, help="Path to ELECTRA DEV top-50 scores.npy [4000, 50]")
    parser.add_argument("--output", type=Path, required=True, help="Output directory for gate summary and archived .npz")
    args = parser.parse_args()

    t0 = time.time()
    args.output.mkdir(parents=True, exist_ok=True)

    # 1. Verify archived inner5 baseline SHA & anchor metrics
    base_sha = sha256_file(BASE_INNER5_NPZ)
    assert base_sha == EXPECTED_BASE_INNER5_SHA, f"Baseline SHA mismatch: {base_sha}"
    base_npz = np.load(BASE_INNER5_NPZ, allow_pickle=False)
    base_dev_scores = base_npz["dev_scores"].astype(np.float64)
    base_pre_hits = base_npz["pre_hits"].astype(bool)
    base_dev_deploy_hits = base_npz["aux_fixed_deploy_hits"].astype(bool)
    base_dev_nested_hits = base_npz["aux_nested_hits"].astype(bool)
    base_prim_nested_hits = base_npz["primary_nested_hits"].astype(bool)
    assert int(base_pre_hits.sum()) == 3179
    assert int(base_dev_deploy_hits.sum()) == 3213
    assert int(base_dev_nested_hits.sum()) == 3200
    assert int(base_prim_nested_hits.sum()) == 3216

    # 2. Load ELECTRA DEV scores and verify shape/finiteness
    electra_sha = sha256_file(args.electra_dev_scores)
    electra_dev_50 = np.load(args.electra_dev_scores, allow_pickle=False).astype(np.float64)
    assert electra_dev_50.shape == (4000, 50), electra_dev_50.shape
    assert np.isfinite(electra_dev_50).all(), "Nonfinite ELECTRA DEV scores"

    # 3. Load frozen U50/M3 DEV context & build 23-feature ② baseline tensor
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

    dev_extra50 = np.load(A2_EXTRA_DIR / "dev_extra50_rows.npy", allow_pickle=False)
    dev_c, base8_dev = build_base8_200(dev_signals, bound, "dev", dev_extra50)
    del dev_signals, bound
    gc.collect()

    # Verify ref 59331000 pre-CSLS top-50 column mapping matches prepared dev_candidate_rows bit-for-bit
    ref_npz = np.load(REF_59331000_NPZ, allow_pickle=False)
    ref_dev_top50_cols = np.argsort(-ref_npz["dev_scores"].astype(np.float64), axis=1, kind="stable")[:, :50]
    del ref_npz
    prep_dev_cands = np.load(PREPARED_TOP50_DIR / "dev_candidate_rows.npy", allow_pickle=False)
    prep_dev_gold = np.load(PREPARED_TOP50_DIR / "dev_gold_rows.npy", allow_pickle=False)
    mapped_cands = dev_c[np.arange(4000)[:, None], ref_dev_top50_cols]
    assert np.array_equal(mapped_cands, prep_dev_cands), "Top-50 candidate alignment mismatch!"
    assert np.array_equal(gold, prep_dev_gold), "DEV gold rows mismatch!"

    standalone = standalone_top50_metrics(electra_dev_50, prep_dev_cands, prep_dev_gold)
    print(f"[STANDALONE] ELECTRA top-50: hits@10={standalone['hits_at_10']}/4000 (R@10={standalone['recall_at_10']:.4f}, MRR@10={standalone['mrr_at_10']:.4f})", flush=True)

    # Recompute baseline DEV-only 31-grid from archived base23_inner5_seed42.npz
    base_dev_csls = compute_dev_only_csls(base_dev_scores, dev_c, gold, fold_of)
    assert np.array_equal(base_dev_csls["fixed_deploy_a_hits"], base_dev_deploy_hits)
    assert np.array_equal(base_dev_csls["nested_a_hits"], base_dev_nested_hits)

    # Build 23-feature DEV tensor
    large_dev_mat = np.concatenate([large_dev_raw, np.full((4000, 50), np.nan)], axis=1)
    p3a_dev_mat = np.concatenate([np.load(P3A_DEV, allow_pickle=False).astype(np.float64),
                                  np.load(A2_P3A_DEV, allow_pickle=False).astype(np.float64)], axis=1)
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
    del m3_cache, m3_dev_s, m3_scaled, m3_csls_dev

    cat_m = np.load(A2_EXTRA_DIR / "catalog_mean.npy", allow_pickle=False)
    dev_m = np.load(A2_EXTRA_DIR / "dev_mean.npy", allow_pickle=False)
    p3c_dev_mat = batched_gather_dots(dev_m, cat_m, dev_c)
    del cat_m, dev_m

    w2_dev_sc = np.load(W2_DEV_SCORES, allow_pickle=False).astype(np.float64)
    w2_dev_cl = np.load(W2_DEV_COLS, allow_pickle=False).astype(np.int64)
    w2_dev_mat = np.full((4000, 200), np.nan, dtype=np.float64)
    w2_dev_mat[np.arange(4000)[:, None], w2_dev_cl] = w2_dev_sc

    dev_23 = np.concatenate([
        base8_dev,
        np.stack(finite_triple(large_dev_mat), axis=2).astype(np.float32),
        np.stack(triple(p3a_dev_mat), axis=2).astype(np.float32),
        np.stack(finite_triple(p3b_dev_mat), axis=2).astype(np.float32),
        np.stack(triple(p3c_dev_mat), axis=2).astype(np.float32),
        np.stack(finite_triple(w2_dev_mat), axis=2).astype(np.float32),
    ], axis=2)
    fnames_23 = tuple(
        list(STACK_FEATURES) + list(large_names)
        + ["p3a_score", "p3a_rank", "p3a_gap"]
        + ["p3b_score", "p3b_rank", "p3b_gap"]
        + ["p3c_dense_score", "p3c_dense_rank", "p3c_dense_gap"]
        + ["p3b_w2_score", "p3b_w2_rank", "p3b_w2_gap"]
    )
    fnames_26 = fnames_23 + ("electra_score", "electra_rank", "electra_gap")
    labels = labels_for(dev_c, gold)
    del base8_dev, large_dev_mat, p3a_dev_mat, p3b_dev_mat, p3c_dev_mat, w2_dev_mat
    gc.collect()

    # 4. Fit ELECTRA 26-feature DEV OOF using exact inner5 (seed 42)
    el_mat = np.full((4000, 200), np.nan, dtype=np.float64)
    el_mat[np.arange(4000)[:, None], ref_dev_top50_cols] = electra_dev_50
    dev_26 = np.concatenate([dev_23, np.stack(finite_triple(el_mat), axis=2).astype(np.float32)], axis=2)
    del el_mat

    cand_dev_scores, cand_iters = fit_inner5_dev_only(method, dev_26, labels, fold_of, fnames_26, rseed=42)
    cand_ranks, _ = ordered_ranks(cand_dev_scores, dev_c, gold, 201)
    cand_pre_hits = cand_ranks <= 10
    cand_dev_csls = compute_dev_only_csls(cand_dev_scores, dev_c, gold, fold_of)

    cand_npz_path = args.output / "cand26_electra_inner5_dev_seed42.npz"
    np.savez(
        cand_npz_path,
        dev_scores=cand_dev_scores,
        dev_ranks=cand_ranks,
        pre_hits=cand_pre_hits,
        aux_fixed_deploy_hits=cand_dev_csls["fixed_deploy_a_hits"],
        aux_nested_hits=cand_dev_csls["nested_a_hits"],
        aux_grid_hits=np.asarray(cand_dev_csls["aux_grid_hits"], dtype=np.int64),
    )
    cand_npz_sha = sha256_file(cand_npz_path)

    stage1 = bootstrap_summary(cand_pre_hits, base_pre_hits)
    stage2 = bootstrap_summary(cand_dev_csls["fixed_deploy_a_hits"], base_dev_deploy_hits)
    ref_nested = bootstrap_summary(cand_dev_csls["nested_a_hits"], base_dev_nested_hits)

    # 30 non-identity CSLS configs in DEV-only bank
    non_id_indices = [i for i, (m, _) in enumerate(CSLS_GRID) if m != "identity"]
    assert len(non_id_indices) == 30, len(non_id_indices)
    grid_deltas = [int(cand_dev_csls["aux_grid_hits"][i] - base_dev_csls["aux_grid_hits"][i]) for i in non_id_indices]
    grid_30_summary = {
        "n_configs": 30,
        "wins_gt_base": sum(d > 0 for d in grid_deltas),
        "ties_eq_base": sum(d == 0 for d in grid_deltas),
        "losses_lt_base": sum(d < 0 for d in grid_deltas),
        "min_delta": min(grid_deltas),
        "median_delta": float(np.median(grid_deltas)),
        "max_delta": max(grid_deltas),
        "base_grid_hits": base_dev_csls["aux_grid_hits"],
        "cand_grid_hits": cand_dev_csls["aux_grid_hits"],
    }

    print(
        f"[STAGE 1 pre-CSLS]      {stage1['base_hits']} -> {stage1['cand_hits']} ({stage1['delta_hits']:+d}, "
        f"{stage1['wins']}W/{stage1['losses']}L, 95% CI [{stage1['ci_low_pct_pt']:+.4f}, {stage1['ci_high_pct_pt']:+.4f}]%p, "
        f"P<=0={stage1['p_diff_le_zero']:.5f}) -> {'PASS' if stage1['pass_ci_low_gt_zero'] else 'FAIL'}",
        flush=True,
    )
    print(
        f"[STAGE 2 DEV-fix(10,.35)] {stage2['base_hits']} -> {stage2['cand_hits']} ({stage2['delta_hits']:+d}, "
        f"{stage2['wins']}W/{stage2['losses']}L, 95% CI [{stage2['ci_low_pct_pt']:+.4f}, {stage2['ci_high_pct_pt']:+.4f}]%p, "
        f"P<=0={stage2['p_diff_le_zero']:.5f}) -> {'PASS' if stage2['pass_ci_low_gt_zero'] else 'FAIL'}",
        flush=True,
    )
    print(
        f"[REF DEV-only nested]   {ref_nested['base_hits']} -> {ref_nested['cand_hits']} ({ref_nested['delta_hits']:+d}, "
        f"95% CI [{ref_nested['ci_low_pct_pt']:+.4f}, {ref_nested['ci_high_pct_pt']:+.4f}]%p) | "
        f"30-cfg wins: {grid_30_summary['wins_gt_base']}/30 (ties {grid_30_summary['ties_eq_base']})",
        flush=True,
    )

    # 5. Pre-registered 3 random controls (12345, 777, 123) under inner5 (seed 42)
    fnames_ctrl = fnames_23 + ("rand_top50_score", "rand_top50_rank", "rand_top50_gap")
    controls = []
    for cseed in CTRL_SEEDS:
        rng = np.random.default_rng(cseed)
        c_mat = np.full((4000, 200), np.nan, dtype=np.float64)
        c_mat[np.arange(4000)[:, None], ref_dev_top50_cols] = rng.standard_normal((4000, 50))
        c_dev_26 = np.concatenate([dev_23, np.stack(finite_triple(c_mat), axis=2).astype(np.float32)], axis=2)
        c_ds, _ = fit_inner5_dev_only(method, c_dev_26, labels, fold_of, fnames_ctrl, rseed=42)
        c_dr, _ = ordered_ranks(c_ds, dev_c, gold, 201)
        c_pre = c_dr <= 10
        c_csls = compute_dev_only_csls(c_ds, dev_c, gold, fold_of)
        rec = {
            "seed": int(cseed),
            "pre_csls": int(c_pre.sum()),
            "dev_only_fixed_deploy": int(c_csls["fixed_deploy_a_hits"].sum()),
            "dev_only_nested": int(c_csls["nested_a_hits"].sum()),
            "electra_vs_ctrl_pre_csls": bootstrap_summary(cand_pre_hits, c_pre),
            "electra_vs_ctrl_dev_fixed_deploy": bootstrap_summary(cand_dev_csls["fixed_deploy_a_hits"], c_csls["fixed_deploy_a_hits"]),
            "electra_vs_ctrl_dev_nested": bootstrap_summary(cand_dev_csls["nested_a_hits"], c_csls["nested_a_hits"]),
        }
        controls.append(rec)
        print(
            f"[CTRL seed {cseed:5d}] pre={rec['pre_csls']} | dev_fix={rec['dev_only_fixed_deploy']} | dev_nest={rec['dev_only_nested']} "
            f"| ELECTRA vs ctrl dev_fix: {rec['electra_vs_ctrl_dev_fixed_deploy']['delta_hits']:+d} "
            f"[{rec['electra_vs_ctrl_dev_fixed_deploy']['ci_low_pct_pt']:+.4f}, {rec['electra_vs_ctrl_dev_fixed_deploy']['ci_high_pct_pt']:+.4f}]%p",
            flush=True,
        )
        del c_mat, c_dev_26, c_ds
        gc.collect()

    overall_pass = bool(stage1["pass_ci_low_gt_zero"] and stage2["pass_ci_low_gt_zero"])
    out = {
        "gate_rule": "§8.10 + Claude §18: Option 1 (inner5, seed=42); PASS iff Stage 1 (pre-CSLS vs B_pre=3179) 95% CI low > 0 AND Stage 2 (DEV-only fixed (10,0.35,median) vs B_dev_deploy=3213) 95% CI low > 0",
        "overall_dev_gate_pass": overall_pass,
        "inputs": {
            "base_inner5_npz": str(BASE_INNER5_NPZ),
            "base_inner5_sha256": base_sha,
            "electra_dev_scores": str(args.electra_dev_scores),
            "electra_dev_scores_sha256": electra_sha,
            "cand_npz": str(cand_npz_path),
            "cand_npz_sha256": cand_npz_sha,
            "script_sha256": sha256_file(__file__),
        },
        "electra_standalone_top50": standalone,
        "stage1_pre_csls": stage1,
        "stage2_dev_only_fixed_deploy": stage2,
        "ref_dev_only_nested": ref_nested,
        "ref_dev_only_nested_selections": cand_dev_csls["sel_a"],
        "ref_dev_only_30_config_grid": grid_30_summary,
        "ref_random_controls_inner5": controls,
        "cand_best_iterations": cand_iters,
        "elapsed_seconds": round(time.time() - t0, 1),
    }
    write_json(args.output / "summary.json", out)
    print(f"\n=== OVERALL DEV 2-STAGE GATE: {'PASS' if overall_pass else 'FAIL'} ({out['elapsed_seconds']}s) ===", flush=True)


if __name__ == "__main__":
    main()
