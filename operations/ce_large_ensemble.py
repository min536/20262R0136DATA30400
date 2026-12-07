"""BERT-base and BERT-large cross-encoder scores together in U50 (CPU, existing DEV scores only).

Fixed 2026-11-18, before either fit (the BERT-large U50 alone was 2,831 against 2,824, +0.175 points [-0.650, +1.000]):
  add_large    U50's 8 features (bert-base score) plus the bert-large score, rank and gap (3 features)
  meanz_bl     U50's 8 features plus the mean of the two per-query z-scores, its rank and gap (3 features)
Each variant passes only if its paired bootstrap against U50 (operations/u50_feature_eval.py compare: same 150 candidates,
folds and ranker, 10,000 resamples, seed 42) has a 95% lower bound above 0. Two variants on the reused DEV: a pass is a
selection. Using a passing variant needs bert-large test scores, which do not exist yet. No test output, no submission.

  PYTHONPATH=src .venv-rerank/bin/python operations/ce_large_ensemble.py --output runs/ce_large_ensemble_20261118

Seed-7 replicate (rule in configs/kaggle_ce_q256_large_seed7.json evaluation.adoption, fixed 2026-11-18 before its scores existed):
the primary test is add_large_s7 (U50 plus the seed-7 model's score, rank and gap) against U50, lower bound above 0.
meanz_bl_s7 and add_both (both seeds' score, rank and gap, 6 features) are diagnostics, not eligible.

  PYTHONPATH=src .venv-rerank/bin/python operations/ce_large_ensemble.py --large-plan configs/stage6_kaggle_ce_large_seed7.json \
      --tag s7 --output runs/ce_large_ensemble_s7_20261118
"""

import argparse
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ce_ensemble_check import PLANS, scores_150, triple  # noqa: E402

from reviewmatch.artifacts import write_json  # noqa: E402
from reviewmatch.data import sha256_file  # noqa: E402
from reviewmatch.dense_fusion import zscore  # noqa: E402

LARGE_PLAN = "configs/stage6_kaggle_ce_large.json"


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--u50", default="runs/u50_eval_validation_20261110/baseline/u50_dev.npz")
    parser.add_argument("--large-plan", default=LARGE_PLAN)
    parser.add_argument("--tag", default="", help="Suffix of the variant names; with a tag, add_both joins the seed-42 large model")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True)
    with np.load(args.u50, allow_pickle=False) as saved:
        query_ids, candidates, features = saved["query_ids"], saved["candidates"], saved["features"]
    queries = len(query_ids)
    base, large = scores_150(PLANS["s42"], queries), scores_150(args.large_plan, queries)
    if not np.array_equal(base.astype(np.float32), features[:, :, 0]):
        raise ValueError("Seed-42 bert-base scores do not reproduce U50's cross-encoder feature")
    suffix = f"_{args.tag}" if args.tag else ""
    variants = {f"add_large{suffix}": (triple(large), [f"large{suffix}_{part}" for part in ("score", "rank", "gap")]),
                f"meanz_bl{suffix}": (triple((zscore(base) + zscore(large)) / 2), [f"meanz_bl{suffix}_{part}" for part in ("score", "rank", "gap")])}
    if args.tag:
        first = scores_150(LARGE_PLAN, queries)
        variants["add_both"] = (triple(first) + triple(large), ["large_score", "large_rank", "large_gap"] + variants[f"add_large{suffix}"][1])
    files = {}
    for name, (columns, names) in variants.items():
        path = args.output / f"{name}.npz"
        np.savez(path, query_ids=query_ids, candidates=candidates, features=np.stack(columns, axis=2).astype(np.float32), names=np.asarray(names))
        files[name] = sha256_file(path)
    write_json(args.output / "features.json", {"variants": list(variants), "feature_files_sha256": files, "large_plan": args.large_plan,
                                               "rule": "pass only if the paired bootstrap 95% lower bound against U50 is above 0"})
    print(files)


if __name__ == "__main__":
    main()
