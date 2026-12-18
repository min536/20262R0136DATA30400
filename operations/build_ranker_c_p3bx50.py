"""Fit ranker C (23-feature LambdaMART with DeBERTa first-window scores on the 50 added candidates) and save its scores.

Output: ranker_scores.npz (dev_scores [4000, 200], out-of-fold; test_scores [5, 19858, 200], one per outer fold),
dev_c200.npy and test_c200.npy (catalog rows of the 200 candidates). No known-review columns, no CSV, no submission.
This is the first half of operations/known_review/c60_eight_col_p3bx50_csv.py without its known-review stage.

Run from the project root:
  .venv-rerank/bin/python operations/build_ranker_c_p3bx50.py \
      --p3b-extra50-test runs/p3b_x50_test_kaggle_20261218_LSryd0/test_extra50_scores_19858x50.npy --out runs/NEW_FOLDER
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "operations" / "known_review"), str(ROOT / "operations"), str(ROOT / "src")]

ARCHIVED = ROOT / "runs/c60_eight_col_p3bx50_20261218_yfTdu5/ranker_scores.npz"
EXPECTED_DEV_HITS = 3216  # top-10 hits of the out-of-fold DEV scores before any post-processing


def load_c60():
    spec = importlib.util.spec_from_file_location("c60", ROOT / "operations/known_review/c60_eight_col_p3bx50_csv.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def array_sha(array: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def main(extra50_test: Path, out: Path) -> None:
    import random

    random.seed(42)
    np.random.seed(42)
    c60 = load_c60()
    import eval_p4_ranker_precheck as pre

    out.mkdir(parents=True, exist_ok=False)
    feats = c60.build_features(extra50_test)
    dev_c, test_c, gold = feats["dev_c"], feats["test_c"], feats["gold"]
    assert feats["dev_x"].shape == (4000, 200, 23) and feats["test_x"].shape == (19858, 200, 23)
    dev_scores, per_fold_test, iterations = pre.fit_inner5_bagging(
        feats["method"], feats["dev_x"], feats["test_x"], feats["labels"], feats["fold_of"], feats["names"], c60.RANKER_SEED)
    test_scores = per_fold_test.astype(np.float32)
    top10 = np.take_along_axis(dev_c, np.argsort(-dev_scores, axis=1, kind="stable")[:, :10], axis=1)
    hits = int((top10 == gold[:, None]).any(1).sum())
    assert hits == EXPECTED_DEV_HITS, f"DEV hits {hits} differ from the recorded {EXPECTED_DEV_HITS}"
    np.savez(out / "ranker_scores.npz", dev_scores=dev_scores, test_scores=test_scores)
    np.save(out / "dev_c200.npy", dev_c.astype(np.int32))
    np.save(out / "test_c200.npy", test_c.astype(np.int32))
    summary = {"dev_hits_at_10": hits, "best_iterations_mean": float(np.mean(iterations)),
               "dev_scores_sha256": array_sha(dev_scores), "test_scores_sha256": array_sha(test_scores),
               "extra50_test_sha256": hashlib.sha256(extra50_test.read_bytes()).hexdigest()}
    if ARCHIVED.is_file():
        with np.load(ARCHIVED) as z:
            summary["same_as_archived"] = {"dev": bool(np.array_equal(z["dev_scores"], dev_scores)),
                                           "test": bool(np.array_equal(z["test_scores"], test_scores))}
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print("RANKER_C", json.dumps(summary), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    cli.add_argument("--p3b-extra50-test", type=Path, required=True,
                     help="DeBERTa first-window scores of the 50 added test candidates, shape [19858, 50]")
    cli.add_argument("--out", type=Path, required=True, help="new output folder")
    args = cli.parse_args()
    main(args.p3b_extra50_test, args.out.resolve())
