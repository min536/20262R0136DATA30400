"""Same-candidate evaluation path for U50: rebuild U50 from the saved scores, then measure what appended per-candidate
features change on the same 150 candidates, ranker and DEV folds.

    baseline  refits U50, requires its DEV ranks to equal the 2026-11-07 record element by element, and writes u50_dev.npz
              (query IDs, folds, candidate catalog positions, gold positions, out-of-fold scores and ranks, the 8 features).
    compare   appends the features of one or more .npz files to the 8 U50 features, refits on the same folds and reports
              DEV hits@10, wins, losses and the paired bootstrap interval against U50.

A feature file holds query_ids (DEV order), candidates (catalog positions, equal to U50's 150 per query),
features (queries x 150 x k, NaN = missing) and names (k strings). Outputs are counts, IDs and hashes only.
DEV (4,000) is the reused selection set. No test output is written and nothing is submitted.
"""

import argparse
from pathlib import Path
import sys
import time

import lightgbm
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import u50_score_upgrade as base  # noqa: E402

from reviewmatch.artifacts import environment_snapshot, read_json, source_fingerprint, write_json  # noqa: E402
from reviewmatch.ce_fusion import STACK_FEATURES, ordered_ranks, union_features  # noqa: E402
from reviewmatch.data import sha256_file  # noqa: E402
from reviewmatch.dense_fusion import dev_folds  # noqa: E402
from reviewmatch.lexical_rerank import labels_for, rank_summary  # noqa: E402
from reviewmatch.lexical_trials import paired_bootstrap  # noqa: E402
from reviewmatch.preparation import load_frozen  # noqa: E402


def load_u50(data_dir, baseline, plan_path):
    """Everything the U50 stack reads on DEV, bound to the recorded run."""
    plan = read_json(plan_path)
    dataset, _, _, dev = load_frozen(data_dir, baseline)
    bound = base.bind_inputs(plan, dataset)
    signals = base.load_split(bound, "dev", dev)
    candidates, ce, rr, dense, position = base.build_candidates(signals, plan["screen"])
    positions = {item: i for i, item in enumerate(bound["item_ids"])}
    gold = np.asarray([positions[row["item_id"]] for row in dev])
    folds = bound["reference"]["dev_folds"]
    fold_of = dev_folds(len(dev), folds["k"], folds["seed"])
    reference_run = Path(plan["reference_run"])
    if sha256_file(reference_run / "dev_ranks.npz") != read_json(reference_run / "summary.json")["artifact_sha256"]["dev_ranks.npz"]:
        raise ValueError("Reference DEV ranks changed")
    with np.load(reference_run / "dev_ranks.npz", allow_pickle=False) as previous:
        if previous["query_ids"].tolist() != signals["query_ids"] or not np.array_equal(previous["fold_of"], fold_of):
            raise ValueError("Reference folds or query order differ")
        reference = previous["U50_stack"]
    return {"plan": plan, "dataset": dataset, "dev": dev, "query_ids": signals["query_ids"], "candidates": candidates,
            "features": union_features(ce, rr, dense, position), "gold": gold, "labels": labels_for(candidates, gold),
            "fold_of": fold_of, "method": next(m for m in bound["reference"]["methods"] if m["id"] == "U50_stack"),
            "reference": reference, "reference_run": reference_run, "score_sha256": signals["score_sha256"]}


def fit(context, features, names):
    scores, models = base.fit_folds(context["method"], features, context["labels"], context["fold_of"], tuple(names))
    ranks, _ = ordered_ranks(scores, context["candidates"], context["gold"], context["candidates"].shape[1] + 1)
    return scores, ranks, [int(model.best_iteration) for model in models]


def reproduce(context):
    scores, ranks, iterations = fit(context, context["features"], STACK_FEATURES)
    if not np.array_equal(ranks, context["reference"]):
        raise ValueError("U50 DEV ranks do not reproduce the 2026-11-07 record")
    return scores, ranks, iterations


def read_features(path, context):
    with np.load(path, allow_pickle=False) as saved:
        if saved["query_ids"].tolist() != context["query_ids"]:
            raise ValueError(f"{path}: query order differs from DEV")
        if not np.array_equal(saved["candidates"], context["candidates"]):
            raise ValueError(f"{path}: candidates differ from the U50 candidates")
        features = saved["features"].astype(np.float32)
        raw_names = saved["names"]
        if raw_names.ndim != 1 or raw_names.dtype.kind != "U":
            raise ValueError(f"{path}: names must be a one-dimensional string array")
        names = raw_names.tolist()
    if features.ndim != 3 or features.shape[:2] != context["candidates"].shape or features.shape[2] != len(names):
        raise ValueError(f"{path}: features must be queries x candidates x len(names)")
    if np.isinf(features).any():
        raise ValueError(f"{path}: infinite feature values")
    if not names or any(not name.isidentifier() for name in names):
        raise ValueError(f"{path}: provide at least one feature with an identifier name")
    return features, names


def group_counts(new, old, mask):
    return {"queries": int(mask.sum()), "hits_new": int(new[mask].sum()), "hits_u50": int(old[mask].sum()),
            "wins": int((new & ~old & mask).sum()), "losses": int((~new & old & mask).sum())}


def record_inputs(context, args, extra=None):
    return {"data": context["dataset"].manifest(), "plan_sha256": sha256_file(args.plan), "operation_sha256": sha256_file(__file__),
            "source": source_fingerprint()["sha256"], "reference_dev_ranks_sha256": sha256_file(context["reference_run"] / "dev_ranks.npz"),
            "dev_ce_scores_sha256": context["score_sha256"], "environment": {**environment_snapshot(), "lightgbm": lightgbm.__version__}, **(extra or {})}


def run_baseline(args):
    started = time.perf_counter()
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=False)
    context = load_u50(args.data_dir, args.baseline, args.plan)
    scores, ranks, iterations = reproduce(context)
    width = context["candidates"].shape[1]
    np.savez(output / "u50_dev.npz", query_ids=np.asarray(context["query_ids"]), fold_of=context["fold_of"],
             candidates=context["candidates"].astype(np.int32), gold=context["gold"].astype(np.int32), scores=scores, ranks=ranks,
             features=context["features"], feature_names=np.asarray(STACK_FEATURES))
    summary = {"reproduces_recorded_u50": True, "dev": rank_summary(ranks, width), "best_iterations": iterations,
               "outcomes": {"hit": int((ranks <= 10).sum()), "rank_fail": int(((ranks > 10) & (ranks <= width)).sum()), "outside": int((ranks > width).sum())},
               "u50_dev_npz_sha256": sha256_file(output / "u50_dev.npz"), "inputs": record_inputs(context, args),
               "scope": "Reused DEV, out-of-fold over 5 folds. No test output, no Kaggle submission, no LLM API call.",
               "elapsed_seconds": round(time.perf_counter() - started, 1)}
    write_json(output / "summary.json", summary)
    print(f"U50 reproduced: {summary['dev']['hits_at_10']}/{len(ranks)} hits@10, outcomes {summary['outcomes']}, {summary['elapsed_seconds']}s", flush=True)


def run_compare(args):
    started = time.perf_counter()
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=False)
    context = load_u50(args.data_dir, args.baseline, args.plan)
    fold_of, k = context["fold_of"], int(context["fold_of"].max()) + 1
    inspected = sorted(set(args.inspected_folds))
    if any(fold < 0 or fold >= k for fold in inspected):
        raise ValueError("Inspected folds are outside the DEV folds")
    parts, names = [], []
    for path in args.features:
        features, part_names = read_features(path, context)
        parts.append(features)
        names.extend(part_names)
    if len(set(names)) != len(names) or set(names) & set(STACK_FEATURES):
        raise ValueError("Feature names must be unique and differ from the 8 U50 features")
    _, u50_ranks, _ = reproduce(context)
    features = np.concatenate([context["features"], *parts], axis=2)
    _, ranks, iterations = fit(context, features, STACK_FEATURES + tuple(names))
    selection = context["plan"]["selection"]
    new, old = ranks <= 10, u50_ranks <= 10
    paired = paired_bootstrap(new, old, selection["resamples"], selection["seed"])
    seen = np.isin(fold_of, inspected)
    summary = {"id": args.id, "added_features": names, "dev": rank_summary(ranks, context["candidates"].shape[1]),
               "u50_hits_at_10": int(old.sum()), "paired_vs_u50": paired, "passes": paired["ci95"][0] > 0,
               "approximate_half_width": float(1.96 * np.sqrt(paired["wins"] + paired["losses"]) / len(ranks)),
               "by_fold": [group_counts(new, old, fold_of == fold) for fold in range(k)],
               "inspected_folds": inspected,
               "inspected": group_counts(new, old, seen) if inspected else None,
               "not_inspected": group_counts(new, old, ~seen) if inspected else None,
               "missing_share": {name: float(np.isnan(features[:, :, len(STACK_FEATURES) + i]).mean()) for i, name in enumerate(names)},
               "best_iterations": iterations,
               "inputs": record_inputs(context, args, {"feature_files_sha256": {str(path): sha256_file(path) for path in args.features}}),
               "scope": "Reused DEV, same 150 candidates and folds as U50. A pass is a selection on reused DEV. No test output, no submission.",
               "elapsed_seconds": round(time.perf_counter() - started, 1)}
    np.savez(output / "dev_ranks.npz", query_ids=np.asarray(context["query_ids"]), fold_of=fold_of, U50_stack=u50_ranks, **{args.id: ranks})
    summary["dev_ranks_npz_sha256"] = sha256_file(output / "dev_ranks.npz")
    write_json(output / "summary.json", summary)
    print(f"{args.id}: {int(new.sum())}/{len(ranks)} (U50 {int(old.sum())}), wins {paired['wins']} losses {paired['losses']}, "
          f"ci95 {[round(100 * value, 3) for value in paired['ci95']]}%p, pass {summary['passes']}", flush=True)
    if inspected:
        print(f"inspected folds {inspected}: {summary['inspected']}; other folds: {summary['not_inspected']}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("baseline", "compare"):
        command = commands.add_parser(name)
        for option in ("data-dir", "baseline", "plan", "output"):
            command.add_argument("--" + option, required=True)
        if name == "compare":
            command.add_argument("--features", nargs="+", required=True, help="One or more feature .npz files")
            command.add_argument("--id", required=True, help="Name of this feature set (letters, digits, underscore)")
            command.add_argument("--inspected-folds", nargs="*", type=int, default=[], help="Folds whose cases were read while designing the features")
    args = parser.parse_args()
    if args.command == "compare" and (not args.id.isidentifier() or args.id in {"U50_stack", "query_ids", "fold_of", "file"}):
        raise SystemExit("--id must be an identifier other than U50_stack, query_ids, fold_of or file")
    (run_baseline if args.command == "baseline" else run_compare)(args)


if __name__ == "__main__":
    main()
