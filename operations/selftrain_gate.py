"""Self-training gate: DEV treated as unlabeled. How clean is U50's top-1 prediction at each confidence level?

Reads the saved U50 out-of-fold DEV scores (operations/u50_feature_eval.py baseline) and, for several confidence rules,
counts the selected queries and how many of their top-1 predictions are the gold product. Confidence rules:
  margin    out-of-fold top-1 minus top-2 score, cut at within-fold quantiles (fold models have different score scales)
  agree     the stack top-1 is also the top-1 of the named single signals
Outputs are counts only. DEV (4,000) is the reused selection set. Nothing is trained, scored, submitted or sent.

  PYTHONPATH=src .venv-rerank/bin/python operations/selftrain_gate.py --data-dir <data> --baseline runs/bm25_baseline_20261028 \
      --u50 runs/u50_eval_validation_20261110/baseline/u50_dev.npz --output runs/selftrain_gate_20261116
"""

import argparse
from pathlib import Path

import numpy as np

from reviewmatch.artifacts import write_json
from reviewmatch.data import sha256_file
from reviewmatch.preparation import load_frozen


def row(mask, correct, top1_train_gold, in_base, ce_first):
    n = int(mask.sum())
    hit = int((mask & correct).sum())
    wrong = mask & ~correct
    return {"selected": n, "correct": hit, "precision": round(hit / n, 4) if n else None, "wrong": n - hit,
            "wrong_top1_is_train_gold": int((wrong & top1_train_gold).sum()),
            "correct_top1_from_extras": int((mask & correct & ~in_base).sum()),
            "correct_and_ce_alone_also_first": int((mask & correct & ce_first).sum())}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--baseline", required=True)
    parser.add_argument("--u50", type=Path, required=True)
    parser.add_argument("--base-depth", type=int, default=100)
    parser.add_argument("--teacher", choices=("u50", "ce"), default="u50",
                        help="u50: out-of-fold stack scores (rankers fitted on DEV labels of the other folds). ce: the q256 cross-encoder score alone "
                             "(parameters trained on the 16,000 training pairs only); one model, so quantiles are taken over all queries")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    dataset, _, train, dev = load_frozen(args.data_dir, args.baseline)
    positions = {row["item_id"]: i for i, row in enumerate(dataset.catalog)}
    train_gold = np.zeros(len(positions), dtype=bool)
    train_gold[[positions[row["item_id"]] for row in train]] = True
    with np.load(args.u50, allow_pickle=False) as saved:
        if saved["query_ids"].tolist() != [row["query_id"] for row in dev]:
            raise ValueError("u50_dev.npz is not in DEV order")
        fold_of, candidates, gold, scores = saved["fold_of"], saved["candidates"], saved["gold"], saved["scores"]
        features, names = saved["features"], saved["feature_names"].tolist()
    if args.teacher == "ce":
        scores = np.where(np.isnan(features[:, :, names.index("ce_score")]), -np.inf, features[:, :, names.index("ce_score")]).astype(np.float64)
        fold_of = np.zeros(len(scores), dtype=np.int64)
    order = np.argsort(-scores, axis=1, kind="stable")
    first, second = order[:, 0], order[:, 1]
    rows = np.arange(len(scores))
    top1 = candidates[rows, first]
    correct = top1 == gold
    margin = scores[rows, first] - scores[rows, second]
    in_base = first < args.base_depth
    top1_train_gold = train_gold[top1]
    single_first = {name: np.nanargmax(np.where(np.isnan(features[:, :, i]), -np.inf, features[:, :, i]), axis=1) == first
                    for i, name in enumerate(names) if name in ("ce_score", "rr_score", "dense_cosine")}
    ce_first = single_first["ce_score"]
    ce = np.where(np.isnan(features[:, :, names.index("ce_score")]), -np.inf, features[:, :, names.index("ce_score")]).astype(np.float64)
    ce_top1_share = np.exp(ce[rows, first] - np.logaddexp.reduce(ce, axis=1))  # softmax share of the stack top-1 among the 150 candidates
    counts = lambda mask: {**row(mask, correct, top1_train_gold, in_base, ce_first), "median_ce_softmax_share_of_top1": round(float(np.median(ce_top1_share[mask])), 4),
                           "distinct_top1_products": int(len(np.unique(top1[mask])))}
    within = np.empty(len(scores))
    for fold in np.unique(fold_of):
        member = fold_of == fold
        within[member] = (np.argsort(np.argsort(margin[member])) + 0.5) / member.sum()
    table = {"all_top1": counts(np.ones(len(scores), dtype=bool))}
    for keep in (0.5, 0.3, 0.2, 0.1, 0.05):
        table[f"margin_top_{int(keep * 100)}pct_within_fold"] = counts(within >= 1 - keep)
    table["agree_ce"] = counts(ce_first)
    table["agree_ce_dense"] = counts(ce_first & single_first["dense_cosine"])
    table["agree_ce_rr_dense"] = counts(ce_first & single_first["rr_score"] & single_first["dense_cosine"])
    for keep in (0.5, 0.3, 0.2):
        table[f"agree_ce_and_margin_top_{int(keep * 100)}pct"] = counts(ce_first & (within >= 1 - keep))
    summary = {"queries": len(scores), "teacher": args.teacher, "feature_names": names, "table": table,
               "margin_quantiles_by_fold": {str(int(fold)): [round(float(v), 3) for v in np.quantile(margin[fold_of == fold], [0.5, 0.8, 0.95])] for fold in np.unique(fold_of)},
               "train_gold_products": int(train_gold.sum()), "u50_dev_npz_sha256": sha256_file(args.u50), "operation_sha256": sha256_file(__file__),
               "scope": "Reused DEV, out-of-fold scores. Counts only. No training, test output, submission or LLM API call."}
    args.output.mkdir(parents=True, exist_ok=False)
    write_json(args.output / "summary.json", summary)
    print(f"{'rule':44s} {'n':>5s} {'ok':>5s} {'prec':>6s} {'wrongTG':>7s} {'okExtra':>7s} {'okCE1':>6s} {'distinct':>8s}")
    for name, r in table.items():
        print(f"{name:44s} {r['selected']:5d} {r['correct']:5d} {r['precision'] or 0:6.3f} {r['wrong_top1_is_train_gold']:7d} {r['correct_top1_from_extras']:7d} {r['correct_and_ce_alone_also_first']:6d} {r['distinct_top1_products']:8d}")
    print("margin quantiles (50/80/95%) by fold:", summary["margin_quantiles_by_fold"])


if __name__ == "__main__":
    main()
