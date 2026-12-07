"""Pre-registered 2-stage DEV evaluation gate for P3 models (P3-A RoBERTa-large, P3-B DeBERTa-v3-large, P3-C Bi-Encoder).

Compares ONLY the pre-registered compact integrations on the frozen 4,000 DEV queries, 150 U50/M3 candidates, and 5 folds:
  - A_add_triple:   M3 (11 features) + new model (score, rank, gap) -> 14 features (or +3 per additional model)
  - B_meanz_large:  replace large-CE triple with query-wise z-score average of all large CEs (keeps 11 features)
  - (optional --dense-dev): replace or add P3-C bi-encoder cosine inside the same 150 candidates

Stage 1 (pre-CSLS): paired bootstrap (10,000 resamples, seed 42) vs M3 (2,853).
Stage 2 (post 5-fold nested CSLS): paired bootstrap vs M3+CSLS on the exact same bank (DEV-only bank before test scores exist;
primary DEV+test bank when --test-scores are provided). Also measures M3+CSLS top-60 masking loss on DEV.

  PYTHONPATH=src .venv-rerank/bin/python operations/eval_p3_gate.py \
      --ce-dev p3a=runs/aws_p3a_roberta_20261201/results/p3a_roberta_large_q256/dev/scores.npy \
      --output runs/eval_p3a_gate_20261201
"""

import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "operations"))
sys.path.insert(0, str(ROOT / "src"))

from ce_ensemble_check import triple  # noqa: E402
from hubness_rerank_probe import Bank, gold_ranks  # noqa: E402
from reviewmatch.artifacts import write_json  # noqa: E402
from reviewmatch.ce_fusion import STACK_FEATURES, finite_ranks, ordered_ranks  # noqa: E402
from reviewmatch.data import sha256_file  # noqa: E402
from reviewmatch.dense_fusion import zscore  # noqa: E402
from reviewmatch.lexical_trials import paired_bootstrap  # noqa: E402
import u50_feature_eval as evaluation  # noqa: E402
import u50_score_upgrade as base  # noqa: E402


CSLS_GRID = [("identity", {})] + [
    ("csls", {"k": k, "lam": lam, "pad": pad})
    for k in (1, 3, 10)
    for lam in (0.1, 0.2, 0.35, 0.5, 0.75)
    for pad in ("median", "p10")
]
RESAMPLES, BOOT_SEED = 10000, 42


def nested_csls_dev_only(dev_scores, dev_cands, dev_gold, fold_of):
    """5-fold nested CSLS over the 31-point identity+CSLS grid on the DEV-only bank (per-fold sigma scaling)."""
    folds = np.unique(fold_of)
    scaled = np.empty_like(dev_scores, dtype=np.float64)
    for f in folds:
        rows = np.flatnonzero(fold_of == f)
        scaled[rows] = dev_scores[rows] / dev_scores[rows].std()
    bank = Bank(scaled, dev_cands)
    rank_mat = np.stack([gold_ranks(bank.apply(m, p), dev_cands, dev_gold) for m, p in CSLS_GRID])
    hit_mat = rank_mat <= 10
    fold_hits = np.stack([hit_mat[:, fold_of == f].sum(axis=1) for f in folds], axis=1)
    out_hits = np.zeros(len(dev_gold), dtype=bool)
    out_ranks = np.zeros(len(dev_gold), dtype=np.int64)
    selections = []
    for f in folds:
        inner = fold_hits[:, folds != f].sum(axis=1)
        best = int(np.argmax(inner))
        mask = fold_of == f
        out_hits[mask] = hit_mat[best, mask]
        out_ranks[mask] = rank_mat[best, mask]
        selections.append({"outer_fold": int(f), "method": CSLS_GRID[best][0], "params": CSLS_GRID[best][1],
                           "outer_hits": int(hit_mat[best, mask].sum())})
    return out_hits, out_ranks, selections


def parse_named(items):
    parsed = []
    for item in items or []:
        if "=" not in item:
            raise ValueError(f"Expected name=path, got: {item}")
        name, path = item.split("=", 1)
        parsed.append((name.strip(), Path(path.strip())))
    return parsed


def load_dev_matrix(path, expected_shape=(4000, 150)):
    arr = np.load(path, allow_pickle=False).astype(np.float64)
    if arr.shape != expected_shape or not np.isfinite(arr).all():
        raise ValueError(f"Expected finite {expected_shape} matrix at {path}, got {arr.shape}")
    return arr


def finite_triple(score):
    """Score, within-query finite rank, and gap to query's max finite score; NaN entries stay NaN in all three."""
    present = np.isfinite(score)
    if present.all():
        return triple(score)
    ranks = finite_ranks(score)
    row_max = np.nanmax(score, axis=1, keepdims=True)
    gap = np.where(present, score - row_max, np.nan)
    return [score, ranks, gap]


def nan_aligned_mean_z(ref_mats, masked_mat):
    """NaN-aware query-wise z-score mean over full reference CEs and one top-K-masked CE.

    Standardizes the masked CE over its finite entries and aligns its per-query mean/std to the mean
    of the reference CEs' z-score moments on the same finite mask (reduces to exact mean(zscore) when
    all entries are finite, and avoids a top-K boundary shift when K < 150).
    """
    ref_z = [zscore(mat) for mat in ref_mats]
    present = np.isfinite(masked_mat)
    if present.all():
        return sum(ref_z + [zscore(masked_mat)]) / (len(ref_z) + 1)
    ref_means = [np.nanmean(np.where(present, rz, np.nan), axis=1, keepdims=True) for rz in ref_z]
    ref_stds = [np.nanstd(np.where(present, rz, np.nan), axis=1, keepdims=True) for rz in ref_z]
    mu_ref = np.mean(ref_means, axis=0)
    sd_ref = np.mean(ref_stds, axis=0)
    m_mean = np.nanmean(masked_mat, axis=1, keepdims=True)
    m_std = np.nanstd(masked_mat, axis=1, keepdims=True)
    m_z = np.divide(masked_mat - m_mean, m_std, out=np.zeros_like(masked_mat, dtype=np.float64), where=present & (m_std > 0))
    aligned = np.where(present, mu_ref + sd_ref * m_z, np.nan)
    return np.nanmean(np.stack(ref_z + [aligned], axis=0), axis=0)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--ce-dev", action="append", default=[], help="name=path/to/dev/scores.npy (repeatable)")
    parser.add_argument("--baseline-ce", default=None, help="Optional CE name (or comma-separated names from --ce-dev) to include in the gate comparator baseline (e.g. p3a)")
    parser.add_argument("--dense-dev", type=Path, default=None, help="Optional P3-C dev_cosines.npy [4000, 150]")
    parser.add_argument("--mask-top-k", type=int, default=60, help="Diagnostic M3+CSLS top-k masking check on DEV")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    started = time.time()
    context = evaluation.load_u50("../project_release", "runs/bm25_baseline_20261028", "experiments/u50_feature_eval.json")
    large_s7_feat, large_s7_names = evaluation.read_features("runs/ce_large_ensemble_s7_20261125/add_large_s7.npz", context)
    m3_features = np.concatenate([context["features"], large_s7_feat], axis=2)
    m3_names = STACK_FEATURES + tuple(large_s7_names)

    # 0. Exact M3 baseline reproduction gate
    m3_dev_scores, _ = base.fit_folds(context["method"], m3_features, context["labels"], context["fold_of"], m3_names)
    m3_ranks, _ = ordered_ranks(m3_dev_scores, context["candidates"], context["gold"], 151)
    m3_hits = m3_ranks <= 10
    if int(m3_hits.sum()) != 2853:
        raise ValueError(f"M3 baseline reproduction failed: expected 2853, got {int(m3_hits.sum())}")
    m3_csls_hits, m3_csls_ranks, m3_csls_sel = nested_csls_dev_only(m3_dev_scores, context["candidates"], context["gold"], context["fold_of"])

    # M3+CSLS top-k mask using final P1 params (k=3, lam=0.35, median) on DEV bank
    folds = np.unique(context["fold_of"])
    m3_scaled = np.empty_like(m3_dev_scores, dtype=np.float64)
    for f in folds:
        rows = np.flatnonzero(context["fold_of"] == f)
        m3_scaled[rows] = m3_dev_scores[rows] / m3_dev_scores[rows].std()
    m3_csls_scores = Bank(m3_scaled, context["candidates"]).csls(k=3, lam=0.35, pad="median")
    topk_cols = np.argsort(-m3_csls_scores, axis=1, kind="stable")[:, : args.mask_top_k]
    topk_mask = np.zeros_like(m3_dev_scores, dtype=bool)
    topk_mask[np.arange(len(m3_dev_scores))[:, None], topk_cols] = True

    ce_list = [(name, load_dev_matrix(path), path) for name, path in parse_named(args.ce_dev)]
    ce_by_name = {name: mat for name, mat, _ in ce_list}
    large_s7_raw = large_s7_feat[:, :, 0].astype(np.float64)

    # Active gate comparator baseline: M3 (default) or M3 + --baseline-ce (e.g. M3+P3-A: 2,925 / 2,957)
    ref_label = "m3"
    ref_hits = m3_hits
    ref_csls_hits = m3_csls_hits
    ref_csls_sel = m3_csls_sel
    if args.baseline_ce:
        base_names = [item.strip() for item in args.baseline_ce.split(",") if item.strip()]
        missing_base = [n for n in base_names if n not in ce_by_name]
        if missing_base:
            raise ValueError(f"--baseline-ce names not found in --ce-dev: {missing_base}")
        b_cols, b_fnames = [], []
        for name in base_names:
            b_cols.extend(triple(ce_by_name[name]))
            b_fnames.extend([f"{name}_{part}" for part in ("score", "rank", "gap")])
        ref_feats = np.concatenate([m3_features, np.stack(b_cols, axis=2).astype(np.float32)], axis=2)
        ref_fnames = m3_names + tuple(b_fnames)
        ref_scores, _ = base.fit_folds(context["method"], ref_feats, context["labels"], context["fold_of"], ref_fnames)
        ref_ranks, _ = ordered_ranks(ref_scores, context["candidates"], context["gold"], 151)
        ref_hits = ref_ranks <= 10
        ref_csls_hits, _, ref_csls_sel = nested_csls_dev_only(ref_scores, context["candidates"], context["gold"], context["fold_of"])
        ref_label = "m3+" + "+".join(base_names)

    variants = {}
    if ce_list:
        # Variant A: M3(11) + each new CE triple (+3 each)
        extra_cols, extra_names = [], []
        for name, mat, _ in ce_list:
            extra_cols.extend(triple(mat))
            extra_names.extend([f"{name}_{part}" for part in ("score", "rank", "gap")])
        variants["A_add_triple"] = (
            np.concatenate([m3_features, np.stack(extra_cols, axis=2).astype(np.float32)], axis=2),
            m3_names + tuple(extra_names),
        )
        # Variant B: compress all large CEs (BERT-large s7 + new CEs) via query-wise z-score mean (keeps 11 features)
        mean_z = sum([zscore(large_s7_raw)] + [zscore(mat) for _, mat, _ in ce_list]) / (1 + len(ce_list))
        variants["B_meanz_large"] = (
            np.concatenate([context["features"], np.stack(triple(mean_z), axis=2).astype(np.float32)], axis=2),
            STACK_FEATURES + ("large_ens_z", "large_ens_rank", "large_ens_gap"),
        )
        # Diagnostics: top-k masking simulation on the last added CE (for DeBERTa top-K Test depth check, both A & B)
        last_name, last_mat, _ = ce_list[-1]
        masked_last = np.where(topk_mask, last_mat, np.nan)
        m_cols, m_names = [], []
        for name, mat, _ in ce_list[:-1]:
            m_cols.extend(triple(mat))
            m_names.extend([f"{name}_{part}" for part in ("score", "rank", "gap")])
        m_cols.extend(finite_triple(masked_last))
        m_names.extend([f"{last_name}_top{args.mask_top_k}_{part}" for part in ("score", "rank", "gap")])
        variants[f"diag_A_masked_top{args.mask_top_k}_{last_name}"] = (
            np.concatenate([m3_features, np.stack(m_cols, axis=2).astype(np.float32)], axis=2),
            m3_names + tuple(m_names),
        )
        masked_mean_z = nan_aligned_mean_z([large_s7_raw] + [mat for _, mat, _ in ce_list[:-1]], masked_last)
        variants[f"diag_B_masked_top{args.mask_top_k}_{last_name}"] = (
            np.concatenate([context["features"], np.stack(triple(masked_mean_z), axis=2).astype(np.float32)], axis=2),
            STACK_FEATURES + ("large_ens_z", "large_ens_rank", "large_ens_gap"),
        )

    if args.dense_dev is not None:
        dense_mat = load_dev_matrix(args.dense_dev)
        dense_idx = STACK_FEATURES.index("dense_cosine")
        dense_rank_idx = STACK_FEATURES.index("dense_rank")
        dense_score_col, dense_rank_col, dense_gap_col = triple(dense_mat)
        replaced = m3_features.copy()
        replaced[:, :, dense_idx] = dense_score_col.astype(np.float32)
        replaced[:, :, dense_rank_idx] = dense_rank_col.astype(np.float32)
        variants["P3C_replace_dense"] = (replaced, m3_names)
        variants["P3C_add_dense_triple"] = (
            np.concatenate([m3_features, np.stack((dense_score_col, dense_rank_col, dense_gap_col), axis=2).astype(np.float32)], axis=2),
            m3_names + ("p3c_dense_score", "p3c_dense_rank", "p3c_dense_gap"),
        )
        if ce_list:
            base_a_feats, base_a_names = variants["A_add_triple"]
            replaced_a = base_a_feats.copy()
            replaced_a[:, :, dense_idx] = dense_score_col.astype(np.float32)
            replaced_a[:, :, dense_rank_idx] = dense_rank_col.astype(np.float32)
            variants["A_plus_P3C_replace_dense"] = (replaced_a, base_a_names)
            variants["A_plus_P3C_add_dense_triple"] = (
                np.concatenate([base_a_feats, np.stack((dense_score_col, dense_rank_col, dense_gap_col), axis=2).astype(np.float32)], axis=2),
                base_a_names + ("p3c_dense_score", "p3c_dense_rank", "p3c_dense_gap"),
            )

    report = {
        "baseline": {
            "reference_name": ref_label,
            "reference_hits_at_10": int(ref_hits.sum()),
            "reference_csls_dev_nested_hits_at_10": int(ref_csls_hits.sum()),
            "reference_csls_dev_selections": ref_csls_sel,
            "m3_hits_at_10": int(m3_hits.sum()),
            "m3_csls_dev_nested_hits_at_10": int(m3_csls_hits.sum()),
            "m3_csls_dev_selections": m3_csls_sel,
        },
        "inputs": {
            "ce_dev": {name: {"path": str(path), "sha256": sha256_file(path),
                              "standalone_hits_at_10": int((gold_ranks(mat, context["candidates"], context["gold"]) <= 10).sum())}
                       for name, mat, path in ce_list},
            "baseline_ce": args.baseline_ce,
            "mask_top_k": int(args.mask_top_k),
            "dense_dev": str(args.dense_dev) if args.dense_dev else None,
        },
        "variants": {},
    }

    for vname, (feats, fnames) in variants.items():
        scores, models = base.fit_folds(context["method"], feats, context["labels"], context["fold_of"], fnames)
        ranks, _ = ordered_ranks(scores, context["candidates"], context["gold"], 151)
        hits = ranks <= 10
        boot_s1 = paired_bootstrap(hits, ref_hits, RESAMPLES, BOOT_SEED)
        csls_hits, csls_ranks, csls_sel = nested_csls_dev_only(scores, context["candidates"], context["gold"], context["fold_of"])
        boot_s2 = paired_bootstrap(csls_hits, ref_csls_hits, RESAMPLES, BOOT_SEED)
        s1_pass = boot_s1["ci95"][0] > 0
        s2_pass = boot_s2["ci95"][0] > 0
        report["variants"][vname] = {
            "n_features": len(fnames),
            "stage1_pre_csls": {
                "hits_at_10": int(hits.sum()),
                "diff_vs_baseline": int(hits.sum() - ref_hits.sum()),
                "diff_vs_m3": int(hits.sum() - m3_hits.sum()),
                **boot_s1,
                "pass": bool(s1_pass),
            },
            "stage2_post_csls_dev_nested": {
                "hits_at_10": int(csls_hits.sum()),
                "diff_vs_baseline_csls": int(csls_hits.sum() - ref_csls_hits.sum()),
                "diff_vs_m3_csls": int(csls_hits.sum() - m3_csls_hits.sum()),
                **boot_s2,
                "pass": bool(s2_pass),
                "selections": csls_sel,
            },
            "two_stage_pass": bool(s1_pass and s2_pass),
            "best_iterations": [int(m.best_iteration) for m in models],
        }

    report["elapsed_seconds"] = round(time.time() - started, 1)
    args.output.mkdir(parents=True, exist_ok=True)
    write_json(args.output / "gate_summary.json", report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
