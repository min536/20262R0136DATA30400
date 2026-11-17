"""Paired DEV comparison of two saved rank files: hits@10, wins, losses and the paired bootstrap interval.

Both files must hold the same DEV queries in the same order and the same folds (dev_ranks.npz of reviewmatch.ce_fusion).
With --u50 the comparison is also split by where the gold product sits (base top-N, extras, outside); with --slices by
the distinctive title words found in the reviews (the group the masking augmentation targets) and by a full window.
Counts only. DEV (4,000) is the reused selection set.

  PYTHONPATH=src .venv-rerank/bin/python operations/compare_dev_ranks.py --new runs/<new>/dev_ranks.npz --reference runs/stage6_kaggle_ce_union_20261107/dev_ranks.npz
"""

import argparse
import json

import numpy as np

from reviewmatch.data import sha256_file
from reviewmatch.lexical_trials import paired_bootstrap


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--new", required=True)
    parser.add_argument("--reference", required=True)
    parser.add_argument("--new-method", default="U50_stack")
    parser.add_argument("--reference-method", default="U50_stack")
    parser.add_argument("--u50", help="u50_dev.npz (candidates and gold) for the split by gold position")
    parser.add_argument("--slices", help="per_query.npz of the 2026-11-10 error decomposition: split by distinctive title words found in the reviews and by a full window")
    parser.add_argument("--resamples", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output")
    args = parser.parse_args()
    with np.load(args.new, allow_pickle=False) as new, np.load(args.reference, allow_pickle=False) as old:
        if new["query_ids"].tolist() != old["query_ids"].tolist() or not np.array_equal(new["fold_of"], old["fold_of"]):
            raise ValueError("The two rank files use different DEV queries or folds")
        query_ids, a, b = new["query_ids"].tolist(), new[args.new_method] <= 10, old[args.reference_method] <= 10
    result = {"new": {"file": args.new, "sha256": sha256_file(args.new), "method": args.new_method, "hits_at_10": int(a.sum())},
              "reference": {"file": args.reference, "sha256": sha256_file(args.reference), "method": args.reference_method, "hits_at_10": int(b.sum())},
              "queries": len(a), "paired_bootstrap": paired_bootstrap(a, b, args.resamples, args.seed)}
    result["adopt_rule_lower_bound_above_0"] = result["paired_bootstrap"]["ci95"][0] > 0
    if args.u50:
        with np.load(args.u50, allow_pickle=False) as saved:
            if saved["query_ids"].tolist() != query_ids:
                raise ValueError("u50_dev.npz is not in the same DEV order")
            match = saved["candidates"] == saved["gold"][:, None]
        position = np.where(match.any(axis=1), match.argmax(axis=1), -1)
        groups = {"gold_in_base_top_100": (position >= 0) & (position < 100), "gold_in_extras": position >= 100, "gold_outside_candidates": position < 0}
        result["by_gold_position"] = {name: {"queries": int(mask.sum()), "hits_new": int(a[mask].sum()), "hits_reference": int(b[mask].sum()),
                                             "wins": int((a & ~b & mask).sum()), "losses": int((~a & b & mask).sum())} for name, mask in groups.items()}
    if args.slices:
        with np.load(args.slices, allow_pickle=False) as saved:
            if saved["query_ids"].tolist() != query_ids:
                raise ValueError("The slice file uses different DEV queries")
            cue, full = saved["cue_in_reviews"], saved["window_full"]
        groups = {"no_distinctive_title_word_in_reviews": cue == 0, "1_or_2_distinctive_title_words": (cue >= 1) & (cue <= 2), "3_or_more_distinctive_title_words": cue >= 3,
                  "window_full": full, "window_not_full": ~full}
        result["by_slice"] = {name: {"queries": int(mask.sum()), "hits_new": int(a[mask].sum()), "hits_reference": int(b[mask].sum()),
                                     "wins": int((a & ~b & mask).sum()), "losses": int((~a & b & mask).sum())} for name, mask in groups.items()}
    text = json.dumps(result, indent=2)
    if args.output:
        with open(args.output, "x") as stream:
            stream.write(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
