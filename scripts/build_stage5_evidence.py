"""Aggregate a completed Stage 5 v2 run into a commit-safe evidence file (numbers and hashes only)."""

import argparse
import hashlib
import json
from pathlib import Path


RECORDS = ("summary.json", "selection.json", "dev_evaluation.json", "diagnostics.json", "error_slices.json", "inputs.json", "inner_split.json", "folds.json")


def load(run, name):
    return json.loads((run / name).read_text(encoding="utf-8"))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def top_importance(importance, count=10):
    total = sum(importance.values()) or 1.0
    ranked = sorted(importance.items(), key=lambda pair: -pair[1])[:count]
    return [{"feature": name, "gain_share": value / total} for name, value in ranked]


def build(run, limits):
    summary = load(run, "summary.json")
    if summary.get("state") != "complete":
        raise SystemExit("The run is not complete")
    selection = load(run, "selection.json")
    inputs = load(run, "inputs.json")
    trials = [{key: trial[key] for key in ("id", "role", "features", "objective", "configuration", "best_iteration", "inner_holdout", "seconds")}
              | {"top_gain_importance": top_importance(trial["gain_importance"])} for trial in selection["trials"]]
    return {
        "stage": summary["stage"],
        "run_directory": run.name,
        "plan": inputs["plan"],
        "plan_sha256": inputs["plan_sha256"],
        "source_fingerprint_sha256": inputs["source"]["sha256"],
        "environment": inputs["environment"],
        "stage1_candidates_sha256": inputs["stage1_candidates_sha256"],
        "signals": {"text_space": selection["text_space"], "category": selection["category"], "projection": selection["projection"]},
        "selection": {"rule": selection["rule"], "selected": selection["selected"], "stage1_order_inner_holdout": selection["stage1_order_inner_holdout"], "trials": trials},
        "dev_evaluation": load(run, "dev_evaluation.json"),
        "diagnostics": load(run, "diagnostics.json"),
        "error_slices_dev": load(run, "error_slices.json"),
        "summary": summary,
        "run_record_sha256": {name: digest(run / name) for name in RECORDS},
        "limits": limits,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--limits", required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise SystemExit("Refusing to overwrite existing evidence")
    evidence = build(args.run, args.limits)
    args.output.write_text(json.dumps(evidence, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
