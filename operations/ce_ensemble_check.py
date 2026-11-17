"""Cross-encoders trained on 2026-11-16/17 as extra evidence for U50, from DEV scores that already exist (CPU only).

Models scored on the same 150 U50 candidates: seed 42 (U50's own), v3 (three-review views), tm (title-word masking),
nt (title dropping). The seed-7 model scored the first 100 candidates only and is used in the decomposition only.

  features   one .npz per variant for operations/u50_feature_eval.py compare:
               add_v3, add_tm, add_nt   score, rank and gap of that model (3 features)
               add_all3                 the nine features above together
               add_meanz4               mean of the four per-query z-scores, its rank and gap (3 features)
             Rule fixed before any of these fits: a variant passes only if its paired bootstrap against U50 has a 95% lower
             bound above 0. Five variants on the reused DEV: a pass is a selection, and test scores of the added models do not exist.
  decompose  U50's rank failures (gold among the 150 candidates, below rank 10) split by what the other models do with them.

Outputs are counts, IDs and hashes only. No test output, no submission.

  PYTHONPATH=src .venv-rerank/bin/python operations/ce_ensemble_check.py --output runs/ce_ensemble_20261117
"""

import argparse
from pathlib import Path

import numpy as np

from reviewmatch.artifacts import read_json, write_json
from reviewmatch.ce_fusion import load_ce_scores, ordered_ranks, pool_ranks
from reviewmatch.data import sha256_file
from reviewmatch.dense_fusion import zscore

PLANS = {"s42": "configs/stage6_kaggle_ce_union.json", "v3": "configs/stage6_kaggle_ce_views3.json",
         "tm": "configs/stage6_kaggle_ce_masking_tm.json", "nt": "configs/stage6_kaggle_ce_masking_nt.json"}
STACKS = {"s42": "runs/stage6_kaggle_ce_union_20261107", "v3": "runs/stage6_views3_20261117",
          "tm": "runs/stage6_masking_tm_20261117", "nt": "runs/stage6_masking_nt_20261117"}
SEED7 = "runs/kaggle_ce_s3_20261107_retrieved/runs/kaggle_ce_q256seed7_20261107/results/ce_e2_q256_seed7"


def scores_150(plan_path, queries):
    inputs = read_json(plan_path)["inputs"]
    base, _ = load_ce_scores(inputs["ce_results"], "dev", (queries, 100))
    extra = np.full((queries, 100), np.nan)
    for part in inputs["extra_candidates"]["scores"]:
        low, high = part["columns"]
        extra[:, low:high], _ = load_ce_scores(part["path"], "dev", (queries, high - low))
    return np.concatenate([base, extra[:, :50]], axis=1)


def triple(score):
    return [score, pool_ranks(score).astype(np.float64), score - score.max(axis=1, keepdims=True)]


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--u50", default="runs/u50_eval_validation_20261110/baseline/u50_dev.npz")
    parser.add_argument("--slices", default="runs/u50_error_decomposition_20261110/per_query.npz")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True)
    with np.load(args.u50, allow_pickle=False) as saved:
        query_ids, candidates, gold, u50_ranks, u50_features = (saved[k] for k in ("query_ids", "candidates", "gold", "ranks", "features"))
    queries, width = candidates.shape
    ce = {name: scores_150(path, queries) for name, path in PLANS.items()}
    if not np.array_equal(ce["s42"].astype(np.float32), u50_features[:, :, 0]):
        raise ValueError("Seed-42 scores do not reproduce U50's cross-encoder feature")

    variants = {f"add_{name}": (triple(ce[name]), [f"{name}_{part}" for part in ("score", "rank", "gap")]) for name in ("v3", "tm", "nt")}
    variants["add_all3"] = (sum((variants[f"add_{n}"][0] for n in ("v3", "tm", "nt")), []), sum((variants[f"add_{n}"][1] for n in ("v3", "tm", "nt")), []))
    mean_z = np.mean([zscore(score) for score in ce.values()], axis=0)
    variants["add_meanz4"] = (triple(mean_z), ["meanz4_score", "meanz4_rank", "meanz4_gap"])
    files = {}
    for name, (columns, names) in variants.items():
        path = args.output / f"{name}.npz"
        np.savez(path, query_ids=query_ids, candidates=candidates, features=np.stack(columns, axis=2).astype(np.float32), names=np.asarray(names))
        files[name] = sha256_file(path)

    # Decomposition of U50's outcomes by the other models.
    alone = {name: ordered_ranks(score, candidates, gold, width + 1)[0] for name, score in ce.items()}
    alone["meanz4"] = ordered_ranks(mean_z, candidates, gold, width + 1)[0]
    seed7, _ = load_ce_scores(SEED7, "dev", (queries, 100))
    seed7_rank = ordered_ranks(seed7, candidates[:, :100], gold, 101)[0]
    stacks = {}
    for name, run in STACKS.items():
        with np.load(Path(run) / "dev_ranks.npz", allow_pickle=False) as saved:
            if not np.array_equal(saved["query_ids"], query_ids):
                raise ValueError(f"{run}: query order differs")
            stacks[name] = saved["U50_stack"]
    if not np.array_equal(stacks["s42"], u50_ranks):
        raise ValueError("Recorded U50 ranks differ from u50_dev.npz")
    hit = {name: ranks <= 10 for name, ranks in stacks.items()}
    others = [hit[n] for n in ("v3", "tm", "nt")]
    fail = (u50_ranks > 10) & (u50_ranks <= width)
    outside = u50_ranks > width
    with np.load(args.slices, allow_pickle=False) as saved:
        cue = saved["cue_in_reviews"]
    groups = {"no_distinctive_title_word_in_reviews": cue == 0, "1_or_2": (cue >= 1) & (cue <= 2), "3_or_more": cue >= 3}

    def band(ranks, mask):
        edges = [(1, 10), (11, 20), (21, 50), (51, width)]
        return {f"{low}-{high}": int(((ranks >= low) & (ranks <= high) & mask).sum()) for low, high in edges}

    best_alone = np.minimum.reduce([alone[n] for n in PLANS])
    any_other, all_other = np.logical_or.reduce(others), np.logical_and.reduce(others)
    in_first_100 = fail & (seed7_rank <= 100)
    record = {
        "dev_queries": int(queries), "candidates_per_query": int(width),
        "u50_outcomes": {"hit": int(hit["s42"].sum()), "rank_fail": int(fail.sum()), "gold_outside_candidates": int(outside.sum())},
        "stack_hits_at_10": {name: int(h.sum()) for name, h in hit.items()},
        "ce_alone_hits_at_10": {name: int((ranks <= 10).sum()) for name, ranks in alone.items()},
        "u50_rank_fail": {
            "u50_rank_band": band(u50_ranks, fail),
            "hit_by_stacks_of_other_models": {str(count): int((fail & (sum(o.astype(int) for o in others) == count)).sum()) for count in range(4)},
            "hit_by_at_least_one_other_stack": int((fail & any_other).sum()),
            "best_cross_encoder_alone_rank_band_over_4_models": band(best_alone, fail),
            "mean_z_of_4_alone_rank_band": band(alone["meanz4"], fail),
            "seed42_alone_rank_band": band(alone["s42"], fail),
            "gold_in_first_100": int(in_first_100.sum()), "of_those_seed7_alone_top10": int((in_first_100 & (seed7_rank <= 10)).sum()),
            "by_distinctive_title_words_in_reviews": {name: {"rank_fail": int((fail & mask).sum()), "hit_by_at_least_one_other_stack": int((fail & mask & any_other).sum()),
                                                             "best_alone_top10": int((fail & mask & (best_alone <= 10)).sum())} for name, mask in groups.items()},
        },
        "u50_hit": {"kept_by_all_three_other_stacks": int((hit["s42"] & all_other).sum()), "lost_by_at_least_one": int((hit["s42"] & ~all_other).sum()),
                    "lost_by_all_three": int((hit["s42"] & ~any_other).sum())},
        "all_queries": {"hit_by_all_4_stacks": int((hit["s42"] & all_other).sum()), "hit_by_some": int(((hit["s42"] | any_other) & ~(hit["s42"] & all_other)).sum()),
                        "hit_by_none": int((~hit["s42"] & ~any_other).sum()), "of_none_gold_outside_candidates": int(outside.sum())},
        "feature_files_sha256": files,
        "scope": "Reused DEV. Oracle counts (hit by at least one) are upper references, not achievable scores. No test output, no submission.",
    }
    write_json(args.output / "decomposition.json", record)
    print(record)


if __name__ == "__main__":
    main()
