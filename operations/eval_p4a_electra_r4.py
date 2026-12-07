"""Pre-registered §8.10 + Claude §20 local acceptance checks & R4 evaluation for P4-A ELECTRA-large.

Mandatory Local Acceptance Checks BEFORE R4 (if ANY fails, writes acceptance_checks.json and exits 2):
  (1) Re-run fp16 probe vs 1st fp16 probe (runs/kaggle_p4a_electra_probe_20261205/g{0,1}/probe/scores.npy):
        both g0 & g1 all_finite, pearson >= 0.99999, mean_abs <= 0.005
  (2) Test scores [19858, 50]:
        all_finite, shape (19858, 50), SHA matches session_summary.json (complete=True),
        and test_top50_cols matches prepared/ce_20261205_electra_top50/test_top50_cols.npy bit-for-bit
  (3) Test vs DEV distribution:
        |mean_test - mean_dev| <= 0.25 * std_dev AND 0.85 <= std_test / std_dev <= 1.15

If ALL 3 checks PASS -> runs §8.10 R4 (inner5, seed=42, 10,000 paired bootstrap):
  - Primary Gate: Primary Nested vs B_primary (3,216 from base23_inner5_seed42.npz SHA 39f7311d...):
      95% CI lower bound > 0 AND point estimate > 3,209
  - Reference metrics:
      Primary fixed deploy (10, 0.35, median), DEV-only fixed/nested, 30-config Primary/DEV grid wins,
      3 inner5 random controls (12345, 777, 123) on Primary Bank
  - Candidate submission CSV (2024320196_final.csv) validated locally (NEVER submitted).
"""

import argparse
import csv
import gc
import hashlib
import io
import json
from pathlib import Path
import sys
import time
import zipfile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "operations"))
sys.path.insert(0, str(ROOT / "src"))

from build_p3_final_submission import (  # noqa: E402
    BOOT_SEED,
    CSLS_GRID,
    DIST_LARGE,
    M3_SCORES_NPZ,
    P3A_DEV,
    P3A_TEST,
    RESAMPLES,
    RETRIEVED_LARGE,
    batched_gather_dots,
    build_base8_200,
    compute_nested_csls,
    hub_stats,
)
from build_p3b_test_topk import restore_150_from_topk  # noqa: E402
from ce_ensemble_check import triple  # noqa: E402
from eval_p3_gate import finite_triple  # noqa: E402
from eval_p4_electra_dev_gate import bootstrap_summary, sha256_file  # noqa: E402
from eval_p4_ranker_precheck import (  # noqa: E402
    A2_EXTRA_DIR,
    A2_P3A_DEV,
    A2_P3A_TEST,
    CTRL_SEEDS,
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
from hubness_rerank_probe import Bank  # noqa: E402
from kaggle_large_test_session import read  # noqa: E402
from reviewmatch.artifacts import write_json  # noqa: E402
from reviewmatch.ce_fusion import STACK_FEATURES, ordered_ranks  # noqa: E402
from reviewmatch.predictions import validate_prediction_file, write_predictions  # noqa: E402
from reviewmatch.lexical_rerank import labels_for  # noqa: E402
import u50_feature_eval as evaluation  # noqa: E402
import u50_score_upgrade as base  # noqa: E402


ELECTRA_DEV_SCORES = ROOT / "runs/aws_p4a_electra_20261205_retrieved/final_project/runs/aws_p4a_electra_20261205/results/p4a_electra_large_q256/dev/scores.npy"
EXPECTED_ELECTRA_DEV_SHA = "14137ee0e0557f25fe18555b4bebafca6fdcc575a9c0db76c4b27976f03ca556"
PROBE_V1_DIR = ROOT / "runs/kaggle_p4a_electra_probe_20261205"
PREPARED_TOP50_DIR = ROOT / "prepared/ce_20261205_electra_top50"
KAGGLE_DATASET_DIR = ROOT / "dist/kaggle_p4a_electra_test_20261205/dataset"
BASE_INNER5_NPZ = ROOT / "runs/eval_p4_ranker_precheck_20261205/base23_inner5_seed42.npz"
EXPECTED_BASE_INNER5_SHA = "39f7311dcbac5e1b8461b38679846cc679ad45f53946cf1782b5939116c2b4dc"
BEST_SUB_CSV = ROOT / "runs/eval_p4_w2_r4_20261204/2024320196_final.csv"
REF_59331000_CSV = ROOT / "runs/eval_p3b_k100_plus_a2_20261204/2024320196_final.csv"


def run_acceptance_checks(retrieved_dir: Path, output_dir: Path):
    """Run Claude §20 mandatory pre-R4 checks ①②③. Returns (all_pass, report, dev_50, test_50, test_cols)."""
    summary_path = retrieved_dir / "session_summary.json"
    test_scores_path = retrieved_dir / "electra_test_top50_scores_19858x50.npy"

    checks = {"retrieved_dir": str(retrieved_dir)}

    # Load session_summary if present
    sess = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.exists() else {}
    checks["session_summary_exists"] = summary_path.exists()
    checks["session_complete"] = bool(sess.get("complete") is True)

    # Check ①: Re-run fp16 probe vs 1st fp16 probe (g0 & g1)
    c1_gpus = {}
    c1_pass = True
    for g in ("g0", "g1"):
        p_v1 = PROBE_V1_DIR / g / "probe" / "scores.npy"
        # Kaggle output preserves nested paths or flattens; check standard path first
        p_v2 = retrieved_dir / "scores" / g / "probe" / "scores.npy"
        if not p_v2.exists():
            p_v2 = retrieved_dir / g / "probe" / "scores.npy"
        if not p_v1.exists() or not p_v2.exists():
            c1_gpus[g] = {"exists_v1": p_v1.exists(), "exists_v2": p_v2.exists(), "pass": False}
            c1_pass = False
            continue
        a = np.load(p_v1, allow_pickle=False).astype(np.float64)
        b = np.load(p_v2, allow_pickle=False).astype(np.float64)
        diff = np.abs(a - b)
        all_fin = bool(np.isfinite(a).all() and np.isfinite(b).all())
        same_shape = bool(a.shape == b.shape == (64, 25))
        pearson = float(np.corrcoef(a.ravel(), b.ravel())[0, 1]) if (all_fin and same_shape) else float("nan")
        mean_abs = float(diff.mean()) if (all_fin and same_shape) else float("nan")
        max_abs = float(diff.max()) if (all_fin and same_shape) else float("nan")
        p99_abs = float(np.quantile(diff, 0.99)) if (all_fin and same_shape) else float("nan")
        ok = bool(all_fin and same_shape and pearson >= 0.99999 and mean_abs <= 0.005)
        c1_gpus[g] = {
            "v1_path": str(p_v1),
            "v2_path": str(p_v2),
            "v1_sha256": sha256_file(p_v1),
            "v2_sha256": sha256_file(p_v2),
            "shape": list(b.shape),
            "all_finite": all_fin,
            "pearson": round(pearson, 9),
            "mean_abs": round(mean_abs, 7),
            "p99_abs": round(p99_abs, 7),
            "max_abs": round(max_abs, 7),
            "pass": ok,
        }
        c1_pass = c1_pass and ok
    checks["check1_probe_vs_v1"] = {
        "rule": "g0 & g1 all_finite, shape (64,25), pearson >= 0.99999, mean_abs <= 0.005",
        "pass": bool(c1_pass),
        "gpus": c1_gpus,
    }

    # Check ②: Test scores (19858, 50) all_finite + SHA + g0/g1 concat match + exact test_top50_cols alignment
    prep_cols_path = PREPARED_TOP50_DIR / "test_top50_cols.npy"
    prep_cands_path = PREPARED_TOP50_DIR / "test_candidate_rows.npy"
    prep_cols = np.load(prep_cols_path, allow_pickle=False).astype(np.int64)
    prep_test_cands = np.load(prep_cands_path, allow_pickle=False)
    prep_cols_sha = sha256_file(prep_cols_path)

    ds_manifest_path = KAGGLE_DATASET_DIR / "manifest.json"
    ds_bundle_path = KAGGLE_DATASET_DIR / "deploy_bundle.bin"
    ds_manifest = json.loads(ds_manifest_path.read_text(encoding="utf-8"))
    ds_manifest_sha = sha256_file(ds_manifest_path)
    ds_bundle_sha = sha256_file(ds_bundle_path)
    c2_manifest_match = bool(
        sess.get("dataset_manifest_sha256") == ds_manifest_sha
        and ds_manifest.get("deploy_zip_sha256") == ds_bundle_sha
        and sess.get("weights_sha256") == ds_manifest.get("weights_sha256")
    )
    with zipfile.ZipFile(ds_bundle_path, "r") as zf:
        ds_cols_bytes = zf.read("ce_inputs/test_top50_cols.npy")
        ds_cands_bytes = zf.read("ce_inputs/test_candidate_rows.npy")
    ds_cols = np.load(io.BytesIO(ds_cols_bytes), allow_pickle=False).astype(np.int64)
    ds_test_cands = np.load(io.BytesIO(ds_cands_bytes), allow_pickle=False)
    ds_cols_sha = hashlib.sha256(ds_cols_bytes).hexdigest()

    if not test_scores_path.exists():
        checks["check2_test_integrity"] = {"exists": False, "pass": False}
        all_pass = False
        checks["all_pass"] = False
        write_json(output_dir / "acceptance_checks.json", checks)
        return False, checks, None, None, None

    test_scores_sha = sha256_file(test_scores_path)
    test_50_raw = np.load(test_scores_path, allow_pickle=False)
    test_50 = test_50_raw.astype(np.float64)
    c2_shape_ok = bool(test_50_raw.shape == (19858, 50))
    c2_finite_ok = bool(np.isfinite(test_50).all())
    c2_cols_match = bool(
        np.array_equal(prep_cols, ds_cols)
        and prep_cols_sha == ds_cols_sha == ds_manifest.get("prep_test_top50_cols_sha256")
    )
    c2_sha_match = bool(sess.get("scores_sha256") == test_scores_sha)
    c2_complete = bool(sess.get("complete") is True)

    # Verify g0 [0,25) + g1 [25,50) concatenation matches merged test scores bit-for-bit (Claude §24)
    g0_part_path = retrieved_dir / "electra_test_g0_cols_0_25.npy"
    g1_part_path = retrieved_dir / "electra_test_g1_cols_25_50.npy"
    g0_raw_path = retrieved_dir / "g0" / "scores" / "scores.npy"
    g1_raw_path = retrieved_dir / "g1" / "scores" / "scores.npy"
    c2_parts_exist = bool(g0_part_path.exists() and g1_part_path.exists())
    c2_parts_concat_match = False
    c2_worker_raw_match = False
    g0_part_sha = g1_part_sha = None
    if c2_parts_exist:
        g0_part = np.load(g0_part_path, allow_pickle=False)
        g1_part = np.load(g1_part_path, allow_pickle=False)
        g0_part_sha = sha256_file(g0_part_path)
        g1_part_sha = sha256_file(g1_part_path)
        if g0_part.shape == (19858, 25) and g1_part.shape == (19858, 25):
            merged_check = np.concatenate([g0_part, g1_part], axis=1).astype(np.float32)
            c2_parts_concat_match = bool(np.array_equal(merged_check, test_50_raw))
        if g0_raw_path.exists() and g1_raw_path.exists():
            c2_worker_raw_match = bool(
                np.array_equal(np.load(g0_raw_path, allow_pickle=False), g0_part)
                and np.array_equal(np.load(g1_raw_path, allow_pickle=False), g1_part)
            )

    c2_cands_match = bool(np.array_equal(prep_test_cands, ds_test_cands))

    c2_pass = bool(
        c2_shape_ok and c2_finite_ok and c2_cols_match and c2_cands_match
        and c2_manifest_match and c2_sha_match and c2_complete
        and c2_parts_concat_match and c2_worker_raw_match
    )
    checks["check2_test_integrity"] = {
        "rule": "complete==True, shape (19858,50), all_finite, scores_sha256 matches session_summary, dataset manifest+bundle SHA match, g0+g1 concat bit-equal (incl. worker scores), cols == prepared/ce_20261205_electra_top50/test_top50_cols.npy",
        "pass": c2_pass,
        "test_scores_path": str(test_scores_path),
        "test_scores_sha256": test_scores_sha,
        "summary_scores_sha256": sess.get("scores_sha256"),
        "sha_match": c2_sha_match,
        "dataset_manifest_bundle_match": c2_manifest_match,
        "complete": c2_complete,
        "shape": list(test_50_raw.shape),
        "dtype": str(test_50_raw.dtype),
        "all_finite": c2_finite_ok,
        "g0_part_sha256": g0_part_sha,
        "g1_part_sha256": g1_part_sha,
        "g0_g1_concat_bit_equal": c2_parts_concat_match,
        "g0_g1_worker_raw_bit_equal": c2_worker_raw_match,
        "prep_cols_sha256": prep_cols_sha,
        "dataset_cols_sha256": ds_cols_sha,
        "cols_match_prepared": c2_cols_match,
        "cands_match_prepared": c2_cands_match,
    }

    # Check ③: Test vs DEV distribution
    dev_sha = sha256_file(ELECTRA_DEV_SCORES)
    assert dev_sha == EXPECTED_ELECTRA_DEV_SHA, f"ELECTRA DEV SHA mismatch: {dev_sha}"
    dev_50 = np.load(ELECTRA_DEV_SCORES, allow_pickle=False).astype(np.float64)
    assert dev_50.shape == (4000, 50) and np.isfinite(dev_50).all()

    mean_dev, std_dev = float(dev_50.mean()), float(dev_50.std())
    mean_test, std_test = float(test_50.mean()), float(test_50.std())
    abs_mean_diff = abs(mean_test - mean_dev)
    mean_diff_in_dev_std = abs_mean_diff / std_dev
    std_ratio = std_test / std_dev
    c3_mean_ok = bool(abs_mean_diff <= 0.25 * std_dev)
    c3_std_ok = bool(0.85 <= std_ratio <= 1.15)
    c3_pass = bool(c3_mean_ok and c3_std_ok)
    checks["check3_distribution_test_vs_dev"] = {
        "rule": "|mean_test - mean_dev| <= 0.25 * std_dev AND 0.85 <= std_test / std_dev <= 1.15",
        "pass": c3_pass,
        "dev_mean": round(mean_dev, 5),
        "dev_std": round(std_dev, 5),
        "test_mean": round(mean_test, 5),
        "test_std": round(std_test, 5),
        "abs_mean_diff": round(abs_mean_diff, 5),
        "mean_diff_over_dev_std": round(mean_diff_in_dev_std, 5),
        "std_ratio_test_over_dev": round(std_ratio, 5),
        "mean_check_pass": c3_mean_ok,
        "std_check_pass": c3_std_ok,
        "dev_quantiles_01_05_50_95_99": [round(float(x), 4) for x in np.quantile(dev_50, [0.01, 0.05, 0.50, 0.95, 0.99])],
        "test_quantiles_01_05_50_95_99": [round(float(x), 4) for x in np.quantile(test_50, [0.01, 0.05, 0.50, 0.95, 0.99])],
    }

    all_pass = bool(c1_pass and c2_pass and c3_pass)
    checks["all_pass"] = all_pass
    write_json(output_dir / "acceptance_checks.json", checks)
    print("=== PRE-R4 ACCEPTANCE CHECKS ===", flush=True)
    print(f"  (1) Probe v2 vs v1 (g0/g1):  {'PASS' if c1_pass else 'FAIL'}", flush=True)
    for g, info in c1_gpus.items():
        print(f"      {g}: pearson={info.get('pearson')}, mean_abs={info.get('mean_abs')}, max_abs={info.get('max_abs')}, pass={info.get('pass')}", flush=True)
    print(f"  (2) Test integrity & cols:   {'PASS' if c2_pass else 'FAIL'} (shape={list(test_50.shape)}, finite={c2_finite_ok}, sha_ok={c2_sha_match}, cols_ok={c2_cols_match})", flush=True)
    print(f"  (3) Test vs DEV dist:        {'PASS' if c3_pass else 'FAIL'} (|dmean|/std={mean_diff_in_dev_std:.4f} <= 0.25, std_ratio={std_ratio:.4f} in [0.85,1.15])", flush=True)
    return all_pass, checks, dev_50, test_50, prep_cols


def read_csv_top10(path: Path, positions: dict):
    with open(path, newline="", encoding="utf-8") as handle:
        rows = list(csv.reader(handle))[1:]
    return np.asarray([[positions[i] for i in r[1:11]] for r in rows], dtype=np.int64)


def compare_top10(new_top, ref_top):
    return {
        "top1_agreement": round(float((new_top[:, 0] == ref_top[:, 0]).mean()), 4),
        "top10_mean_overlap": round(float(np.mean([len(set(a) & set(b)) for a, b in zip(new_top.tolist(), ref_top.tolist())])), 4),
        "top1_changed_queries": int((new_top[:, 0] != ref_top[:, 0]).sum()),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--retrieved", type=Path, required=True, help="Directory with retrieved Kaggle ELECTRA Test outputs")
    parser.add_argument("--output", type=Path, required=True, help="Output directory for acceptance checks, R4 summary, npz, and candidate CSV")
    args = parser.parse_args()

    t0 = time.time()
    args.output.mkdir(parents=True, exist_ok=True)

    # 0. Mandatory Pre-R4 Acceptance Checks ①②③
    all_pass, checks, electra_dev_50, electra_test_50, prep_test_cols = run_acceptance_checks(args.retrieved, args.output)
    if not all_pass:
        print("ABORTING BEFORE R4: One or more mandatory pre-R4 acceptance checks FAILED!", file=sys.stderr, flush=True)
        sys.exit(2)

    # 1. Verify archived inner5 baseline SHA & anchor hits
    base_sha = sha256_file(BASE_INNER5_NPZ)
    assert base_sha == EXPECTED_BASE_INNER5_SHA, f"Baseline SHA mismatch: {base_sha}"
    base_npz = np.load(BASE_INNER5_NPZ, allow_pickle=False)
    base_pre_hits = base_npz["pre_hits"].astype(bool)
    base_dev_deploy_hits = base_npz["aux_fixed_deploy_hits"].astype(bool)
    base_dev_nested_hits = base_npz["aux_nested_hits"].astype(bool)
    base_prim_deploy_hits = base_npz["primary_fixed_deploy_hits"].astype(bool)
    base_prim_nested_hits = base_npz["primary_nested_hits"].astype(bool)
    base_dev_scores = base_npz["dev_scores"].astype(np.float64)
    base_test_scores = base_npz["test_scores"].astype(np.float64)
    assert int(base_pre_hits.sum()) == 3179
    assert int(base_dev_deploy_hits.sum()) == 3213
    assert int(base_dev_nested_hits.sum()) == 3200
    assert int(base_prim_nested_hits.sum()) == 3216

    # 2. Load frozen U50/M3 DEV & Test bindings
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
    gc.collect()
    test_c, base8_test = build_base8_200(test_signals, bound, "test", test_extra50, prebuilt=test_prebuilt)
    del test_signals, test_prebuilt, bound
    gc.collect()

    # Verify ref 59331000 pre-CSLS top-50 columns match prepared DEV & Test top-50 bit-for-bit
    ref_npz = np.load(REF_59331000_NPZ, allow_pickle=False)
    ref_dev_top50_cols = np.argsort(-ref_npz["dev_scores"].astype(np.float64), axis=1, kind="stable")[:, :50]
    ref_test_top50_cols = np.argsort(-ref_npz["test_scores"].mean(axis=0).astype(np.float64), axis=1, kind="stable")[:, :50]
    del ref_npz
    assert np.array_equal(ref_test_top50_cols, prep_test_cols), "ref_test_top50_cols != prepared test_top50_cols!"
    prep_dev_cands = np.load(PREPARED_TOP50_DIR / "dev_candidate_rows.npy", allow_pickle=False)
    prep_test_cands = np.load(PREPARED_TOP50_DIR / "test_candidate_rows.npy", allow_pickle=False)
    assert np.array_equal(dev_c[np.arange(4000)[:, None], ref_dev_top50_cols], prep_dev_cands)
    assert np.array_equal(test_c[np.arange(19858)[:, None], ref_test_top50_cols], prep_test_cands)

    # Recompute baseline 31-grid hits from archived base23_inner5_seed42.npz
    base_csls = compute_nested_csls(base_dev_scores, base_test_scores, dev_c, test_c, gold, fold_of)
    assert np.array_equal(base_csls["nested_p_hits"], base_prim_nested_hits)
    assert np.array_equal(base_csls["fixed_deploy_p_hits"], base_prim_deploy_hits)
    del base_dev_scores, base_test_scores
    gc.collect()

    # Build 23-feature ② tensors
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
    fnames_26 = fnames_23 + ("electra_score", "electra_rank", "electra_gap")
    labels = labels_for(dev_c, gold)
    del base8_dev, base8_test, large_dev_mat, large_test_mat, p3a_dev_mat, p3a_test_mat
    del p3b_dev_mat, p3b_test_mat, p3c_dev_mat, p3c_test_mat, w2_dev_mat, w2_test_mat
    gc.collect()

    # 3. Fit ELECTRA 26-feature DEV & Test under inner5 (seed 42)
    el_dev_mat = np.full((4000, 200), np.nan, dtype=np.float64)
    el_dev_mat[np.arange(4000)[:, None], ref_dev_top50_cols] = electra_dev_50
    el_test_mat = np.full((19858, 200), np.nan, dtype=np.float64)
    el_test_mat[np.arange(19858)[:, None], ref_test_top50_cols] = electra_test_50

    dev_26 = np.concatenate([dev_23, np.stack(finite_triple(el_dev_mat), axis=2).astype(np.float32)], axis=2)
    test_26 = np.concatenate([test_23, np.stack(finite_triple(el_test_mat), axis=2).astype(np.float32)], axis=2)
    del el_dev_mat, el_test_mat
    gc.collect()

    cand_dev_scores, cand_per_fold_test, cand_iters = fit_inner5_bagging(
        method, dev_26, test_26, labels, fold_of, fnames_26, rseed=42,
    )
    del dev_26, test_26
    gc.collect()

    cand_dev_ranks, _ = ordered_ranks(cand_dev_scores, dev_c, gold, 201)
    cand_pre_hits = cand_dev_ranks <= 10
    cand_csls = compute_nested_csls(cand_dev_scores, cand_per_fold_test, dev_c, test_c, gold, fold_of)

    # Sanity verification against Claude §19 verified DEV gate numbers
    assert int(cand_pre_hits.sum()) == 3205, f"Unexpected pre_csls: {int(cand_pre_hits.sum())}"
    assert int(cand_csls["fixed_deploy_a_hits"].sum()) == 3237, f"Unexpected dev_fix: {int(cand_csls['fixed_deploy_a_hits'].sum())}"
    assert int(cand_csls["nested_a_hits"].sum()) == 3234, f"Unexpected dev_nest: {int(cand_csls['nested_a_hits'].sum())}"

    # 4. Primary R4 & Reference Bootstraps
    r4_prim_nested = bootstrap_summary(cand_csls["nested_p_hits"], base_prim_nested_hits)
    r4_point_gt_3209 = bool(r4_prim_nested["cand_hits"] > 3209)
    r4_overall_pass = bool(r4_prim_nested["pass_ci_low_gt_zero"] and r4_point_gt_3209)

    ref_prim_fixed_vs_base_fixed = bootstrap_summary(cand_csls["fixed_deploy_p_hits"], base_prim_deploy_hits)
    ref_prim_fixed_vs_base_nested = bootstrap_summary(cand_csls["fixed_deploy_p_hits"], base_prim_nested_hits)
    ref_stage1 = bootstrap_summary(cand_pre_hits, base_pre_hits)
    ref_stage2 = bootstrap_summary(cand_csls["fixed_deploy_a_hits"], base_dev_deploy_hits)
    ref_dev_nested = bootstrap_summary(cand_csls["nested_a_hits"], base_dev_nested_hits)

    non_id_indices = [i for i, (m, _) in enumerate(CSLS_GRID) if m != "identity"]
    prim_grid_deltas = [int(cand_csls["primary_grid_hits"][i] - base_csls["primary_grid_hits"][i]) for i in non_id_indices]
    prim_grid_30 = {
        "n_configs": 30,
        "wins_gt_base": sum(d > 0 for d in prim_grid_deltas),
        "ties_eq_base": sum(d == 0 for d in prim_grid_deltas),
        "losses_lt_base": sum(d < 0 for d in prim_grid_deltas),
        "min_delta": min(prim_grid_deltas),
        "median_delta": float(np.median(prim_grid_deltas)),
        "max_delta": max(prim_grid_deltas),
        "base_grid_hits": base_csls["primary_grid_hits"],
        "cand_grid_hits": cand_csls["primary_grid_hits"],
    }

    print(
        f"\n[R4 PRIMARY NESTED]     {r4_prim_nested['base_hits']} -> {r4_prim_nested['cand_hits']} ({r4_prim_nested['delta_hits']:+d}, "
        f"{r4_prim_nested['wins']}W/{r4_prim_nested['losses']}L, 95% CI [{r4_prim_nested['ci_low_pct_pt']:+.4f}, {r4_prim_nested['ci_high_pct_pt']:+.4f}]%p, "
        f"P<=0={r4_prim_nested['p_diff_le_zero']:.5f}, >3209={r4_point_gt_3209}) -> {'PASS' if r4_overall_pass else 'FAIL'}",
        flush=True,
    )
    print(
        f"[REF PRIM FIXED(10,.35)] {ref_prim_fixed_vs_base_fixed['base_hits']} -> {ref_prim_fixed_vs_base_fixed['cand_hits']} "
        f"({ref_prim_fixed_vs_base_fixed['delta_hits']:+d}, 95% CI [{ref_prim_fixed_vs_base_fixed['ci_low_pct_pt']:+.4f}, {ref_prim_fixed_vs_base_fixed['ci_high_pct_pt']:+.4f}]%p) "
        f"| 30-cfg Primary wins: {prim_grid_30['wins_gt_base']}/30 (min {prim_grid_30['min_delta']:+d}, max {prim_grid_30['max_delta']:+d})",
        flush=True,
    )

    # 5. Reference: 3 inner5 Random Controls (12345, 777, 123) on Primary Bank
    fnames_ctrl = fnames_23 + ("rand_top50_score", "rand_top50_rank", "rand_top50_gap")
    controls = []
    for cseed in CTRL_SEEDS:
        rng = np.random.default_rng(cseed)
        d_mat = np.full((4000, 200), np.nan, dtype=np.float64)
        d_mat[np.arange(4000)[:, None], ref_dev_top50_cols] = rng.standard_normal((4000, 50))
        t_mat = np.full((19858, 200), np.nan, dtype=np.float64)
        t_mat[np.arange(19858)[:, None], ref_test_top50_cols] = rng.standard_normal((19858, 50))
        c_dev_26 = np.concatenate([dev_23, np.stack(finite_triple(d_mat), axis=2).astype(np.float32)], axis=2)
        c_test_26 = np.concatenate([test_23, np.stack(finite_triple(t_mat), axis=2).astype(np.float32)], axis=2)
        del d_mat, t_mat
        c_ds, c_pft, _ = fit_inner5_bagging(method, c_dev_26, c_test_26, labels, fold_of, fnames_ctrl, rseed=42)
        del c_dev_26, c_test_26
        c_dr, _ = ordered_ranks(c_ds, dev_c, gold, 201)
        c_pre = c_dr <= 10
        c_csls = compute_nested_csls(c_ds, c_pft, dev_c, test_c, gold, fold_of)
        rec = {
            "seed": int(cseed),
            "pre_csls": int(c_pre.sum()),
            "dev_only_fixed_deploy": int(c_csls["fixed_deploy_a_hits"].sum()),
            "dev_only_nested": int(c_csls["nested_a_hits"].sum()),
            "primary_fixed_deploy": int(c_csls["fixed_deploy_p_hits"].sum()),
            "primary_nested": int(c_csls["nested_p_hits"].sum()),
            "electra_vs_ctrl_primary_nested": bootstrap_summary(cand_csls["nested_p_hits"], c_csls["nested_p_hits"]),
            "electra_vs_ctrl_primary_fixed_deploy": bootstrap_summary(cand_csls["fixed_deploy_p_hits"], c_csls["fixed_deploy_p_hits"]),
        }
        controls.append(rec)
        print(
            f"[CTRL seed {cseed:5d}] pre={rec['pre_csls']} | prim_fix={rec['primary_fixed_deploy']} | prim_nest={rec['primary_nested']} "
            f"| ELECTRA vs ctrl prim_nest: {rec['electra_vs_ctrl_primary_nested']['delta_hits']:+d} "
            f"[{rec['electra_vs_ctrl_primary_nested']['ci_low_pct_pt']:+.4f}, {rec['electra_vs_ctrl_primary_nested']['ci_high_pct_pt']:+.4f}]%p",
            flush=True,
        )
        del c_ds, c_pft
        gc.collect()

    # 6. Build & validate candidate submission CSV (DO NOT SUBMIT)
    mean_test = cand_per_fold_test.mean(axis=0)
    test_bank = Bank(mean_test / mean_test.std(), test_c)
    test_csls_scores = test_bank.apply(cand_csls["final_method"], cand_csls["final_params"])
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
    csv_sha = sha256_file(csv_path)

    best_top = read_csv_top10(BEST_SUB_CSV, positions)
    ref5933_top = read_csv_top10(REF_59331000_CSV, positions)

    cand_npz_path = args.output / "cand26_electra_inner5_r4_seed42.npz"
    np.savez(
        cand_npz_path,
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
        primary_grid_hits=np.asarray(cand_csls["primary_grid_hits"], dtype=np.int64),
        aux_grid_hits=np.asarray(cand_csls["aux_grid_hits"], dtype=np.int64),
    )
    cand_npz_sha = sha256_file(cand_npz_path)

    summary = {
        "gate_rule": "§8.10 R4 + Claude §20: inner5 (seed 42) Primary Nested vs B_primary=3216 (base23_inner5_seed42.npz) 95% CI low > 0 AND point estimate > 3209",
        "submitted": False,
        "acceptance_checks_all_pass": True,
        "overall_r4_pass": r4_overall_pass,
        "r4_point_gt_3209": r4_point_gt_3209,
        "inputs": {
            "base_inner5_npz": str(BASE_INNER5_NPZ),
            "base_inner5_sha256": base_sha,
            "electra_dev_scores": str(ELECTRA_DEV_SCORES),
            "electra_dev_scores_sha256": EXPECTED_ELECTRA_DEV_SHA,
            "electra_test_scores": checks["check2_test_integrity"]["test_scores_path"],
            "electra_test_scores_sha256": checks["check2_test_integrity"]["test_scores_sha256"],
            "cand_npz": str(cand_npz_path),
            "cand_npz_sha256": cand_npz_sha,
            "script_sha256": sha256_file(__file__),
        },
        "acceptance_checks": checks,
        "r4_primary_nested": r4_prim_nested,
        "r4_primary_nested_selections": cand_csls["sel_p"],
        "final_all_folds_selection": {
            "method": cand_csls["final_method"],
            "params": cand_csls["final_params"],
            "full_dev_primary_hits_at_10": cand_csls["full_dev_primary_hits"],
        },
        "ref_primary_fixed_deploy_vs_base_fixed": ref_prim_fixed_vs_base_fixed,
        "ref_primary_fixed_deploy_vs_base_nested": ref_prim_fixed_vs_base_nested,
        "ref_stage1_pre_csls": ref_stage1,
        "ref_stage2_dev_only_fixed_deploy": ref_stage2,
        "ref_dev_only_nested": ref_dev_nested,
        "ref_primary_30_config_grid": prim_grid_30,
        "ref_random_controls_inner5_primary": controls,
        "cand_best_iterations": cand_iters,
        "hub_stats": {
            "test_pre_csls": hub_stats(mean_test, test_c),
            "test_post_csls": hub_stats(test_csls_scores, test_c),
        },
        "vs_best_sub_59349738_csv": compare_top10(new_top, best_top),
        "vs_ref_59331000_csv": compare_top10(new_top, ref5933_top),
        "candidate_csv": {
            "path": str(csv_path),
            "sha256": csv_sha,
            "rows": 19858,
            "validation": checked,
        },
        "elapsed_seconds": round(time.time() - t0, 1),
    }
    write_json(args.output / "summary.json", summary)
    print(f"\n=== OVERALL R4 GATE: {'PASS' if r4_overall_pass else 'FAIL'} | CSV SHA {csv_sha[:12]}... ({summary['elapsed_seconds']}s) ===", flush=True)


if __name__ == "__main__":
    main()
