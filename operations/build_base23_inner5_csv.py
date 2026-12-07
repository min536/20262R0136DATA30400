"""Build and locally validate the base23 inner5 (seed 42) submission CSV from archived npz (DOES NOT SUBMIT)."""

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

from build_p3_final_submission import build_base8_200, compute_nested_csls, hub_stats  # noqa: E402
from eval_p4_electra_dev_gate import sha256_file  # noqa: E402
from eval_p4_ranker_precheck import A2_EXTRA_DIR  # noqa: E402
from eval_p4a_electra_r4 import (  # noqa: E402
    BASE_INNER5_NPZ,
    BEST_SUB_CSV,
    EXPECTED_BASE_INNER5_SHA,
    compare_top10,
    read_csv_top10,
)
from hubness_rerank_probe import Bank  # noqa: E402
from reviewmatch.artifacts import write_json  # noqa: E402
from reviewmatch.predictions import validate_prediction_file, write_predictions  # noqa: E402
import u50_feature_eval as evaluation  # noqa: E402
import u50_score_upgrade as base  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--npz", type=Path, default=BASE_INNER5_NPZ)
    parser.add_argument("--output", type=Path, default=ROOT / "runs/sub_base23_inner5_20261206")
    args = parser.parse_args()

    t0 = time.time()
    args.output.mkdir(parents=True, exist_ok=True)

    npz_sha = sha256_file(args.npz)
    if npz_sha != EXPECTED_BASE_INNER5_SHA:
        raise ValueError(f"base23_inner5_seed42.npz SHA mismatch: {npz_sha}")

    z = np.load(args.npz, allow_pickle=False)
    dev_scores = z["dev_scores"].astype(np.float64)
    test_scores = z["test_scores"].astype(np.float64)
    pre_hits = z["pre_hits"].astype(bool)
    aux_fixed_hits = z["aux_fixed_deploy_hits"].astype(bool)
    aux_nested_hits = z["aux_nested_hits"].astype(bool)
    prim_fixed_hits = z["primary_fixed_deploy_hits"].astype(bool)
    prim_nested_hits = z["primary_nested_hits"].astype(bool)
    assert dev_scores.shape == (4000, 200) and np.isfinite(dev_scores).all()
    assert test_scores.shape == (5, 19858, 200) and np.isfinite(test_scores).all()
    assert int(pre_hits.sum()) == 3179
    assert int(aux_fixed_hits.sum()) == 3213
    assert int(aux_nested_hits.sum()) == 3200
    assert int(prim_fixed_hits.sum()) == 3216
    assert int(prim_nested_hits.sum()) == 3216

    # Load frozen 200-candidate bindings (exact same path as build_p3_final_submission / eval_p4a_electra_r4)
    context = evaluation.load_u50("../project_release", "runs/bm25_baseline_20261028", "experiments/u50_feature_eval.json")
    bound = base.bind_inputs(context["plan"], context["dataset"])
    bound["plan_screen"] = context["plan"]["screen"]
    item_ids = bound["item_ids"]
    gold = context["gold"]
    fold_of = context["fold_of"]
    dev_signals = base.load_split(bound, "dev", context["dev"])
    test_signals = base.load_split(bound, "test", context["dataset"].test)
    test_qids = test_signals["query_ids"]
    del context
    gc.collect()

    test_prebuilt = base.build_candidates(test_signals, bound["plan_screen"])
    dev_extra50 = np.load(A2_EXTRA_DIR / "dev_extra50_rows.npy", allow_pickle=False)
    test_extra50 = np.load(A2_EXTRA_DIR / "test_extra50_rows.npy", allow_pickle=False)
    dev_c, _ = build_base8_200(dev_signals, bound, "dev", dev_extra50)
    del dev_signals
    gc.collect()
    test_c, _ = build_base8_200(test_signals, bound, "test", test_extra50, prebuilt=test_prebuilt)
    del test_signals, test_prebuilt, bound
    gc.collect()

    csls = compute_nested_csls(dev_scores, test_scores, dev_c, test_c, gold, fold_of)
    assert np.array_equal(csls["nested_p_hits"], prim_nested_hits), "Primary nested hits mismatch"
    assert np.array_equal(csls["fixed_deploy_p_hits"], prim_fixed_hits), "Primary fixed deploy hits mismatch"
    assert np.array_equal(csls["nested_a_hits"], aux_nested_hits), "Aux nested hits mismatch"
    assert np.array_equal(csls["fixed_deploy_a_hits"], aux_fixed_hits), "Aux fixed deploy hits mismatch"

    mean_test = test_scores.mean(axis=0)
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
    csv_sha = sha256_file(csv_path)

    best_top = read_csv_top10(BEST_SUB_CSV, positions)
    vs_best = compare_top10(new_top, best_top)

    summary = {
        "submitted": False,
        "source_npz": str(args.npz),
        "source_npz_sha256": npz_sha,
        "script_sha256": sha256_file(__file__),
        "dev_verified": {
            "pre_csls": 3179,
            "dev_only_fixed_deploy": 3213,
            "dev_only_nested": 3200,
            "primary_fixed_deploy": 3216,
            "primary_nested": 3216,
            "primary_nested_selections": csls["sel_p"],
        },
        "final_all_folds_selection": {
            "method": csls["final_method"],
            "params": csls["final_params"],
            "full_dev_primary_hits_at_10": csls["full_dev_primary_hits"],
        },
        "hub_stats": {
            "test_pre_csls": hub_stats(mean_test, test_c),
            "test_post_csls": hub_stats(test_csls_scores, test_c),
        },
        "vs_best_sub_59349738_csv": vs_best,
        "candidate_csv": {
            "path": str(csv_path),
            "sha256": csv_sha,
            "rows": 19858,
            "validation": checked,
        },
        "elapsed_seconds": round(time.time() - t0, 1),
    }
    write_json(args.output / "summary.json", summary)
    print(
        f"BUILT & VALIDATED (NOT SUBMITTED): {csv_path}\n"
        f"  csv_sha256:  {csv_sha}\n"
        f"  rows:        19858 (valid={checked['valid']}, cols={checked['columns']}, top_k={checked['top_k']})\n"
        f"  final_csls:  {csls['final_method']} {csls['final_params']} (full_dev_primary={csls['full_dev_primary_hits']})\n"
        f"  vs 59349738: top1_agree={vs_best['top1_agreement']} ({vs_best['top1_changed_queries']} changed), top10_overlap={vs_best['top10_mean_overlap']}",
        flush=True,
    )


if __name__ == "__main__":
    main()
