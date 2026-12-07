"""Pre-registered P3-B 2k H2 split-validation evaluator (docs/P4_DIRECTION_CLAUDE_20261204.md §25, §28, §30).

Evaluates continued P3-B (2k H1 -> H2) WITHOUT retraining the ranker:
  - Fits the frozen adopted stack (26-feat if ELECTRA passes R4, else 23-feat) with inner5 (seed 42),
    asserting exact reproduction of archived OOF DEV scores.
  - Replaces ONLY the 3 P3-B features (p3b_score, p3b_rank, p3b_gap) on H2 (2,000 queries = 400/fold);
    W (p3b_w2_*) and all other blocks remain untouched.
  - Primary decision uses label-free affine calibration on H2 x top-100 mask:
        s_cal = a * s_new + b   (matching old B mean & std on the same 200,000 pairs; rank-invariant)
    and recomputes finite_triple(s_cal). Raw uncalibrated scores are reported as reference.
  - Stage 1: H2 pre-CSLS hits@10.
  - Stage 2: H2-only bank (fold-wise std scaled) fixed CSLS (k=10, lam=0.35, pad='median') hits@10.
  - 10,000 paired bootstrap resamples (seed 42).
  - Proceed-to-4k rule: calibrated Stage 1 delta >= 0 AND calibrated Stage 2 delta >= 0 AND all losses/scores finite.
"""

import argparse
import gc
import json
from pathlib import Path
import sys
import time

import lightgbm
import numpy as np
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "operations"))
sys.path.insert(0, str(ROOT / "src"))

from build_p3_final_submission import (  # noqa: E402
    M3_SCORES_NPZ,
    P3A_DEV,
    batched_gather_dots,
    build_base8_200,
)
from ce_ensemble_check import triple  # noqa: E402
from eval_p3_gate import finite_triple  # noqa: E402
from eval_p4_electra_dev_gate import bootstrap_summary, sha256_file  # noqa: E402
from eval_p4_ranker_precheck import (  # noqa: E402
    A2_EXTRA_DIR,
    A2_P3A_DEV,
    P3B_DEV,
    REF_59331000_NPZ,
    W2_DEV_COLS,
    W2_DEV_SCORES,
)
from eval_p4a_electra_r4 import (  # noqa: E402
    BASE_INNER5_NPZ,
    ELECTRA_DEV_SCORES,
    EXPECTED_BASE_INNER5_SHA,
    EXPECTED_ELECTRA_DEV_SHA,
)
from hubness_rerank_probe import Bank, gold_ranks  # noqa: E402
from reviewmatch.artifacts import read_json, write_json  # noqa: E402
from reviewmatch.ce_fusion import STACK_FEATURES, ordered_ranks  # noqa: E402
from reviewmatch.lexical_rerank import labels_for, predict, train_ranker  # noqa: E402
import u50_feature_eval as evaluation  # noqa: E402
import u50_score_upgrade as base  # noqa: E402


DEFAULT_PREP_2K = ROOT / "prepared/ce_20261206_p3b_2k"


def fit_inner5_models(method, dev_x, labels, fold_of, names, rseed=42, n_inner=5):
    """Exact fit_inner5_bagging on DEV, returning OOF dev_scores and per-fold frozen LightGBM models."""
    folds = np.unique(fold_of)
    dev_scores = np.empty(labels.shape, dtype=np.float64)
    models_by_fold = {}
    best_iters = []
    for fold in folds:
        fit = np.flatnonzero(fold_of != fold)
        held = fold_of == fold
        shuffled = np.random.default_rng(int(rseed) + int(fold)).permutation(fit)
        stops = np.array_split(shuffled, n_inner)
        fold_models = []
        fold_preds = []
        fold_iters = []
        for j, stop in enumerate(stops):
            train_rows = np.setdiff1d(fit, stop)
            stop = np.sort(stop)
            ranker_cfg = {**method["ranker"], "seed": int(rseed) + 100 * int(fold) + 10 * int(j)}
            model = train_ranker(
                lightgbm,
                method["configuration"],
                ranker_cfg,
                dev_x[train_rows],
                labels[train_rows],
                dev_x[stop],
                labels[stop],
                feature_names=names,
            )
            fold_models.append(model)
            fold_preds.append(predict(model, dev_x[held]))
            fold_iters.append(int(model.best_iteration))
        models_by_fold[int(fold)] = fold_models
        dev_scores[held] = np.mean(fold_preds, axis=0)
        best_iters.append(fold_iters)
    return dev_scores, models_by_fold, best_iters


def predict_subset_frozen(models_by_fold, sub_x, sub_fold_of):
    """Predict a subset of DEV queries using ONLY each query's own outer-fold frozen inner5 models."""
    out = np.empty((sub_x.shape[0], sub_x.shape[1]), dtype=np.float64)
    for fold in np.unique(sub_fold_of):
        mask = sub_fold_of == fold
        preds = [predict(mod, sub_x[mask]) for mod in models_by_fold[int(fold)]]
        out[mask] = np.mean(preds, axis=0)
    return out


def h2_fixed_csls_hits(scores_h2, cand_h2, gold_h2, fold_h2, k=10, lam=0.35, pad="median"):
    """H2-only bank with fold-wise std scaling and fixed CSLS(k=10, lam=0.35, pad='median')."""
    scaled = np.empty_like(scores_h2, dtype=np.float64)
    for f in np.unique(fold_h2):
        rows = np.flatnonzero(fold_h2 == f)
        scaled[rows] = scores_h2[rows] / scores_h2[rows].std()
    csls_scores = Bank(scaled, cand_h2).csls(k=k, lam=lam, pad=pad)
    ranks = gold_ranks(csls_scores, cand_h2, gold_h2)
    return ranks <= 10, ranks


def standalone_mask_metrics(scores_100, cand_100, gold_h2):
    """Standalone B retrieval metrics inside the 100-candidate mask (hits@1, hits@10, MRR@10)."""
    order = np.lexsort((np.broadcast_to(np.arange(scores_100.shape[1]), scores_100.shape), -scores_100), axis=1)
    ranked = np.take_along_axis(cand_100, order, axis=1)
    match = ranked == gold_h2[:, None]
    ranks = np.where(match.any(axis=1), match.argmax(axis=1) + 1, scores_100.shape[1] + 1)
    in_mask = int((cand_100 == gold_h2[:, None]).any(axis=1).sum())
    return {
        "n_queries": int(len(gold_h2)),
        "gold_in_mask": in_mask,
        "hits_at_1": int((ranks <= 1).sum()),
        "hits_at_10": int((ranks <= 10).sum()),
        "mrr_at_10": round(float(np.where(ranks <= 10, 1.0 / ranks, 0.0).mean()), 6),
    }


def querywise_spearman_summary(old_100, new_100):
    rhos = []
    for a, b in zip(old_100, new_100):
        r = spearmanr(a, b).statistic
        rhos.append(float(r) if np.isfinite(r) else float("nan"))
    arr = np.asarray(rhos, dtype=np.float64)
    return {
        "all_finite": bool(np.isfinite(arr).all()),
        "mean": round(float(np.nanmean(arr)), 6),
        "median": round(float(np.nanmedian(arr)), 6),
        "p10": round(float(np.nanquantile(arr, 0.10)), 6),
        "p90": round(float(np.nanquantile(arr, 0.90)), 6),
        "min": round(float(np.nanmin(arr)), 6),
    }


def calibrate_affine(old_100: np.ndarray, new_100: np.ndarray):
    """Label-free affine calibration matching mean and std of old_100 on the same 200,000 pairs."""
    old_f = old_100.astype(np.float64)
    new_f = new_100.astype(np.float64)
    mu_old, sd_old = float(old_f.mean()), float(old_f.std())
    mu_new, sd_new = float(new_f.mean()), float(new_f.std())
    if not (np.isfinite(mu_new) and np.isfinite(sd_new) and sd_new > 0.0):
        raise ValueError(f"Cannot calibrate non-finite or zero-variance scores: mean={mu_new}, std={sd_new}")
    a = sd_old / sd_new
    b = mu_old - a * mu_new
    cal = a * new_f + b
    info = {
        "a": round(a, 8),
        "b": round(b, 8),
        "old_mean": round(mu_old, 6),
        "old_std": round(sd_old, 6),
        "raw_mean": round(mu_new, 6),
        "raw_std": round(sd_new, 6),
        "cal_mean": round(float(cal.mean()), 6),
        "cal_std": round(float(cal.std()), 6),
        "raw_minus_old_mean": round(mu_new - mu_old, 6),
        "raw_over_old_std": round(sd_new / sd_old, 6),
    }
    return cal, info


def build_dev_stack(stack: int):
    """Build exact DEV 23-feat or 26-feat tensor, candidates, gold, fold_of, old P3-B 150, and top-100 mask."""
    context = evaluation.load_u50("../project_release", "runs/bm25_baseline_20261028", "experiments/u50_feature_eval.json")
    large_dev_feat, large_names = evaluation.read_features("runs/ce_large_ensemble_s7_20261125/add_large_s7.npz", context)
    large_dev_raw = large_dev_feat[:, :, 0].astype(np.float64)

    bound = base.bind_inputs(context["plan"], context["dataset"])
    bound["plan_screen"] = context["plan"]["screen"]
    gold = context["gold"].astype(np.int64)
    fold_of = context["fold_of"].astype(np.int64)
    method = context["method"]
    dev_cand_150 = context["candidates"].astype(np.int64)
    dev_signals = base.load_split(bound, "dev", context["dev"])
    del context
    gc.collect()

    dev_extra50 = np.load(A2_EXTRA_DIR / "dev_extra50_rows.npy", allow_pickle=False)
    dev_c, base8_dev = build_base8_200(dev_signals, bound, "dev", dev_extra50)
    del dev_signals, bound
    gc.collect()

    large_dev_mat = np.concatenate([large_dev_raw, np.full((4000, 50), np.nan)], axis=1)
    p3a_dev_mat = np.concatenate(
        [np.load(P3A_DEV, allow_pickle=False).astype(np.float64), np.load(A2_P3A_DEV, allow_pickle=False).astype(np.float64)],
        axis=1,
    )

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
    del m3_cache

    cat_m = np.load(A2_EXTRA_DIR / "catalog_mean.npy", allow_pickle=False)
    dev_m = np.load(A2_EXTRA_DIR / "dev_mean.npy", allow_pickle=False)
    p3c_dev_mat = batched_gather_dots(dev_m, cat_m, dev_c)
    del cat_m, dev_m

    w2_dev_sc = np.load(W2_DEV_SCORES, allow_pickle=False).astype(np.float64)
    w2_dev_cl = np.load(W2_DEV_COLS, allow_pickle=False).astype(np.int64)
    w2_dev_mat = np.full((4000, 200), np.nan, dtype=np.float64)
    w2_dev_mat[np.arange(4000)[:, None], w2_dev_cl] = w2_dev_sc

    dev_23 = np.concatenate(
        [
            base8_dev,
            np.stack(finite_triple(large_dev_mat), axis=2).astype(np.float32),
            np.stack(triple(p3a_dev_mat), axis=2).astype(np.float32),
            np.stack(finite_triple(p3b_dev_mat), axis=2).astype(np.float32),
            np.stack(triple(p3c_dev_mat), axis=2).astype(np.float32),
            np.stack(finite_triple(w2_dev_mat), axis=2).astype(np.float32),
        ],
        axis=2,
    )
    fnames_23 = tuple(
        list(STACK_FEATURES)
        + list(large_names)
        + ["p3a_score", "p3a_rank", "p3a_gap"]
        + ["p3b_score", "p3b_rank", "p3b_gap"]
        + ["p3c_dense_score", "p3c_dense_rank", "p3c_dense_gap"]
        + ["p3b_w2_score", "p3b_w2_rank", "p3b_w2_gap"]
    )
    if stack == 23:
        dev_x, fnames = dev_23, fnames_23
    elif stack == 26:
        assert sha256_file(ELECTRA_DEV_SCORES) == EXPECTED_ELECTRA_DEV_SHA
        electra_dev_50 = np.load(ELECTRA_DEV_SCORES, allow_pickle=False).astype(np.float64)
        ref_npz = np.load(REF_59331000_NPZ, allow_pickle=False)
        ref_dev_top50_cols = np.argsort(-ref_npz["dev_scores"].astype(np.float64), axis=1, kind="stable")[:, :50]
        del ref_npz
        el_dev_mat = np.full((4000, 200), np.nan, dtype=np.float64)
        el_dev_mat[np.arange(4000)[:, None], ref_dev_top50_cols] = electra_dev_50
        dev_x = np.concatenate([dev_23, np.stack(finite_triple(el_dev_mat), axis=2).astype(np.float32)], axis=2)
        fnames = fnames_23 + ("electra_score", "electra_rank", "electra_gap")
    else:
        raise ValueError(f"Unsupported stack size: {stack}")

    labels = labels_for(dev_c, gold)
    return {
        "dev_x": dev_x,
        "fnames": fnames,
        "dev_c": dev_c,
        "dev_cand_150": dev_cand_150,
        "gold": gold,
        "fold_of": fold_of,
        "labels": labels,
        "method": method,
        "p3b_dev_150": p3b_dev_150,
        "topk_cols": topk_cols,
    }


def evaluate_h2_variant(label, new_h2_100, base_h2_x, b_slice, h2_cols, models_by_fold, cand_h2, gold_h2, fold_h2, old_pre_hits, old_csls_hits):
    """Replace ONLY the 3 P3-B columns on H2 and score with frozen fold models (Stage 1 pre-CSLS + Stage 2 H2-only fixed CSLS)."""
    h2_x = base_h2_x.copy()
    mat = np.full((len(h2_cols), 200), np.nan, dtype=np.float64)
    mat[np.arange(len(h2_cols))[:, None], h2_cols] = new_h2_100
    h2_x[:, :, b_slice] = np.stack(finite_triple(mat), axis=2).astype(np.float32)

    pred_scores = predict_subset_frozen(models_by_fold, h2_x, fold_h2)
    ranks_pre, _ = ordered_ranks(pred_scores, cand_h2, gold_h2, 201)
    pre_hits = ranks_pre <= 10
    csls_hits, _ = h2_fixed_csls_hits(pred_scores, cand_h2, gold_h2, fold_h2)

    s1 = bootstrap_summary(pre_hits, old_pre_hits)
    s2 = bootstrap_summary(csls_hits, old_csls_hits)
    fold_deltas = {}
    for f in sorted(np.unique(fold_h2).tolist()):
        fm = fold_h2 == f
        fold_deltas[str(f)] = {
            "n": int(fm.sum()),
            "stage1_old": int(old_pre_hits[fm].sum()),
            "stage1_new": int(pre_hits[fm].sum()),
            "stage1_delta": int(pre_hits[fm].sum() - old_pre_hits[fm].sum()),
            "stage2_old": int(old_csls_hits[fm].sum()),
            "stage2_new": int(csls_hits[fm].sum()),
            "stage2_delta": int(csls_hits[fm].sum() - old_csls_hits[fm].sum()),
        }
    return {
        "label": label,
        "stage1_pre_csls": s1,
        "stage2_h2_fixed_csls": s2,
        "fold_deltas": fold_deltas,
        "pred_scores": pred_scores,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--stack", type=int, choices=(23, 26), default=26, help="Adopted stack size (26 if ELECTRA passes R4, else 23)")
    parser.add_argument("--prepared-2k", type=Path, default=DEFAULT_PREP_2K)
    parser.add_argument("--new-h2-scores", type=Path, help="Path to new P3-B 2k H2 scores.npy (2000, 100)")
    parser.add_argument("--training-json", type=Path, help="Optional path to P3-B 2k training.json to verify all losses finite")
    parser.add_argument("--output", type=Path, help="Output directory for summary.json")
    parser.add_argument("--self-check", action="store_true", help="Verify bit-exact identity on original P3-B H2 scores and affine invariance")
    args = parser.parse_args()

    if not args.self_check and args.new_h2_scores is None:
        parser.error("Provide --new-h2-scores or --self-check")

    t0 = time.time()
    prep_manifest = read_json(args.prepared_2k / "preparation_manifest.json")
    for fname, digest in prep_manifest["artifact_sha256"].items():
        if sha256_file(args.prepared_2k / fname) != digest:
            raise ValueError(f"Prepared 2k artifact checksum mismatch: {fname}")
    h2_idx = np.load(args.prepared_2k / "h2_dev_indices.npy", allow_pickle=False).astype(np.int64)
    h2_cols = np.load(args.prepared_2k / "h2_p3b_top100_cols.npy", allow_pickle=False).astype(np.int64)
    assert h2_idx.shape == (2000,) and h2_cols.shape == (2000, 100)

    data = build_dev_stack(args.stack)
    dev_x = data["dev_x"]
    fnames = data["fnames"]
    dev_c = data["dev_c"]
    gold = data["gold"]
    fold_of = data["fold_of"]
    p3b_dev_150 = data["p3b_dev_150"]

    # Verify h2_cols matches computed M3+CSLS top-100 mask bit-for-bit
    assert np.array_equal(data["topk_cols"][h2_idx], h2_cols), "h2_p3b_top100_cols mismatch with M3+CSLS top-100 mask"

    b_idx = fnames.index("p3b_score")
    assert fnames[b_idx : b_idx + 3] == ("p3b_score", "p3b_rank", "p3b_gap")
    b_slice = slice(b_idx, b_idx + 3)

    # Fit frozen inner5 seed 42 fold models & verify exact anchor reproduction
    oof_scores, models_by_fold, best_iters = fit_inner5_models(
        data["method"], dev_x, data["labels"], fold_of, fnames, rseed=42, n_inner=5
    )
    full_pre_ranks, _ = ordered_ranks(oof_scores, dev_c, gold, 201)
    full_pre_hits = int((full_pre_ranks <= 10).sum())
    full_dev_csls_hits, _ = h2_fixed_csls_hits(oof_scores, dev_c, gold, fold_of)
    full_dev_fixed = int(full_dev_csls_hits.sum())
    if args.stack == 23:
        assert sha256_file(BASE_INNER5_NPZ) == EXPECTED_BASE_INNER5_SHA
        arch = np.load(BASE_INNER5_NPZ, allow_pickle=False)
        assert np.array_equal(oof_scores, arch["dev_scores"].astype(np.float64)), "23-feat OOF scores differ from archive"
        assert full_pre_hits == 3179 and full_dev_fixed == 3213
    else:
        assert full_pre_hits == 3205 and full_dev_fixed == 3237, f"Unexpected 26-feat anchor: pre={full_pre_hits}, fix={full_dev_fixed}"

    # H2 baseline (= exact H2 slice of frozen stack's original OOF predictions)
    cand_h2 = dev_c[h2_idx]
    gold_h2 = gold[h2_idx]
    fold_h2 = fold_of[h2_idx]
    base_h2_x = dev_x[h2_idx]
    old_h2_scores = oof_scores[h2_idx]
    old_pre_ranks, _ = ordered_ranks(old_h2_scores, cand_h2, gold_h2, 201)
    old_pre_hits = old_pre_ranks <= 10
    old_csls_hits, _ = h2_fixed_csls_hits(old_h2_scores, cand_h2, gold_h2, fold_h2)

    old_h2_100 = p3b_dev_150[h2_idx[:, None], h2_cols].astype(np.float64)
    cand_h2_100 = data["dev_cand_150"][h2_idx[:, None], h2_cols]

    if args.self_check:
        # 1. Exact identity check with original P3-B H2 scores
        cal_id, info_id = calibrate_affine(old_h2_100, old_h2_100)
        assert abs(info_id["a"] - 1.0) < 1e-12 and abs(info_id["b"]) < 1e-12
        res_id = evaluate_h2_variant("identity", cal_id, base_h2_x, b_slice, h2_cols, models_by_fold, cand_h2, gold_h2, fold_h2, old_pre_hits, old_csls_hits)
        assert np.array_equal(res_id["pred_scores"], old_h2_scores), "Identity H2 prediction is not bit-equal to original OOF!"
        assert res_id["stage1_pre_csls"]["delta_hits"] == 0 and res_id["stage2_h2_fixed_csls"]["delta_hits"] == 0
        sp_id = querywise_spearman_summary(old_h2_100, old_h2_100)
        assert abs(sp_id["mean"] - 1.0) < 1e-12

        # 2. Affine shift invariance check: s_shifted = 2.5 * old - 3.0 -> calibrated recovers old exactly
        shifted = 2.5 * old_h2_100 - 3.0
        cal_sh, info_sh = calibrate_affine(old_h2_100, shifted)
        assert abs(info_sh["a"] - 0.4) < 1e-8 and abs(info_sh["b"] - 1.2) < 1e-8
        np.testing.assert_allclose(cal_sh, old_h2_100, rtol=1e-12, atol=1e-12)
        res_sh = evaluate_h2_variant("shifted_calibrated", cal_sh, base_h2_x, b_slice, h2_cols, models_by_fold, cand_h2, gold_h2, fold_h2, old_pre_hits, old_csls_hits)
        assert res_sh["stage1_pre_csls"]["delta_hits"] == 0 and res_sh["stage2_h2_fixed_csls"]["delta_hits"] == 0
        # Verify raw shifted scores DO distort the frozen ranker (justifying calibration!)
        res_sh_raw = evaluate_h2_variant("shifted_raw", shifted, base_h2_x, b_slice, h2_cols, models_by_fold, cand_h2, gold_h2, fold_h2, old_pre_hits, old_csls_hits)
        standalone_old = standalone_mask_metrics(old_h2_100, cand_h2_100, gold_h2)
        print(
            f"SELF-CHECK PASS (stack={args.stack}, full pre={full_pre_hits}/fix={full_dev_fixed}, {time.time() - t0:.1f}s):\n"
            f"  H2 baseline: pre={int(old_pre_hits.sum())}/2000, h2_csls={int(old_csls_hits.sum())}/2000\n"
            f"  Identity:    a={info_id['a']}, b={info_id['b']}, delta_s1=0, delta_s2=0, bit_equal=True, spearman={sp_id['mean']}\n"
            f"  Shift(2.5x-3): cal a={info_sh['a']}, b={info_sh['b']} -> cal delta_s1={res_sh['stage1_pre_csls']['delta_hits']}, cal delta_s2={res_sh['stage2_h2_fixed_csls']['delta_hits']} "
            f"(raw uncalibrated delta_s1={res_sh_raw['stage1_pre_csls']['delta_hits']}, delta_s2={res_sh_raw['stage2_h2_fixed_csls']['delta_hits']})\n"
            f"  Old B standalone on H2 mask: {standalone_old}",
            flush=True,
        )
        return

    # Real evaluation of new P3-B 2k H2 scores
    new_h2_raw = np.load(args.new_h2_scores, allow_pickle=False)
    if new_h2_raw.shape != (2000, 100):
        raise ValueError(f"Expected H2 scores shape (2000, 100), got {new_h2_raw.shape}")
    new_h2_100 = new_h2_raw.astype(np.float64)
    scores_all_finite = bool(np.isfinite(new_h2_100).all())

    losses_all_finite = True
    training_complete = None
    training_sha = None
    if args.training_json is not None:
        training_sha = sha256_file(args.training_json)
        tr = read_json(args.training_json)
        training_complete = bool(tr.get("complete") is True)
        lh = tr.get("loss_history", [])
        losses_all_finite = bool(len(lh) > 0 and all(np.isfinite(x) for x in lh) and training_complete)

    if not scores_all_finite:
        raise ValueError("Non-finite values found in new P3-B 2k H2 scores!")

    cal_h2_100, cal_info = calibrate_affine(old_h2_100, new_h2_100)
    res_cal = evaluate_h2_variant("calibrated_primary", cal_h2_100, base_h2_x, b_slice, h2_cols, models_by_fold, cand_h2, gold_h2, fold_h2, old_pre_hits, old_csls_hits)
    res_raw = evaluate_h2_variant("raw_reference", new_h2_100, base_h2_x, b_slice, h2_cols, models_by_fold, cand_h2, gold_h2, fold_h2, old_pre_hits, old_csls_hits)

    s1_delta = int(res_cal["stage1_pre_csls"]["delta_hits"])
    s2_delta = int(res_cal["stage2_h2_fixed_csls"]["delta_hits"])
    proceed_to_4k = bool(s1_delta >= 0 and s2_delta >= 0 and scores_all_finite and losses_all_finite)

    summary = {
        "rule": "§25/§28/§30: calibrated Stage 1 (H2 pre-CSLS) delta >= 0 AND calibrated Stage 2 (H2-only fixed CSLS 10/0.35/median) delta >= 0 AND all losses/scores finite",
        "proceed_to_4k": proceed_to_4k,
        "stack": args.stack,
        "full_dev_anchor": {"pre_csls": full_pre_hits, "dev_fixed_csls": full_dev_fixed},
        "inputs": {
            "prepared_2k": str(args.prepared_2k),
            "split_sha256": prep_manifest["sources"]["split_sha256"],
            "new_h2_scores": str(args.new_h2_scores),
            "new_h2_scores_sha256": sha256_file(args.new_h2_scores),
            "training_json": str(args.training_json) if args.training_json else None,
            "training_json_sha256": training_sha,
            "script_sha256": sha256_file(__file__),
        },
        "finiteness": {
            "scores_all_finite": scores_all_finite,
            "losses_all_finite": losses_all_finite,
            "training_complete": training_complete,
        },
        "calibration": cal_info,
        "primary_calibrated": {k: v for k, v in res_cal.items() if k != "pred_scores"},
        "reference_raw": {k: v for k, v in res_raw.items() if k != "pred_scores"},
        "reference_standalone_h2_mask": {
            "old_b": standalone_mask_metrics(old_h2_100, cand_h2_100, gold_h2),
            "new_b": standalone_mask_metrics(new_h2_100, cand_h2_100, gold_h2),
        },
        "reference_querywise_spearman_old_vs_new": querywise_spearman_summary(old_h2_100, new_h2_100),
        "best_iterations_frozen_stack": best_iters,
        "elapsed_seconds": round(time.time() - t0, 1),
    }

    if args.output is not None:
        args.output.mkdir(parents=True, exist_ok=True)
        write_json(args.output / "summary.json", summary)
    print(
        f"=== P3-B 2k H2 VERDICT (stack={args.stack}): {'PROCEED_TO_4K' if proceed_to_4k else 'STOP_SAFE_ONLY'} ===\n"
        f"  Calibration: a={cal_info['a']}, b={cal_info['b']} | old {cal_info['old_mean']:.4f}±{cal_info['old_std']:.4f} -> raw {cal_info['raw_mean']:.4f}±{cal_info['raw_std']:.4f}\n"
        f"  [PRIMARY CAL] S1 pre-CSLS: {res_cal['stage1_pre_csls']['base_hits']} -> {res_cal['stage1_pre_csls']['cand_hits']} ({s1_delta:+d}, CI [{res_cal['stage1_pre_csls']['ci_low_pct_pt']:+.3f}, {res_cal['stage1_pre_csls']['ci_high_pct_pt']:+.3f}]%p)\n"
        f"                S2 H2-CSLS:  {res_cal['stage2_h2_fixed_csls']['base_hits']} -> {res_cal['stage2_h2_fixed_csls']['cand_hits']} ({s2_delta:+d}, CI [{res_cal['stage2_h2_fixed_csls']['ci_low_pct_pt']:+.3f}, {res_cal['stage2_h2_fixed_csls']['ci_high_pct_pt']:+.3f}]%p)\n"
        f"  [REF RAW]     S1 pre-CSLS: {res_raw['stage1_pre_csls']['base_hits']} -> {res_raw['stage1_pre_csls']['cand_hits']} ({res_raw['stage1_pre_csls']['delta_hits']:+d})\n"
        f"                S2 H2-CSLS:  {res_raw['stage2_h2_fixed_csls']['base_hits']} -> {res_raw['stage2_h2_fixed_csls']['cand_hits']} ({res_raw['stage2_h2_fixed_csls']['delta_hits']:+d})",
        flush=True,
    )


if __name__ == "__main__":
    main()
