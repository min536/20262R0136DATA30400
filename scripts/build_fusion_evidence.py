"""Aggregate a completed Stage 5 dense-fusion run into a commit-safe evidence file (numbers and hashes only)."""

import argparse
import hashlib
import json
from pathlib import Path


RECORDS = ("summary.json", "dev_evaluation.json", "error_slices.json", "inputs.json", "folds.json")


def load(run, name):
    return json.loads((run / name).read_text(encoding="utf-8"))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build(run, limits):
    summary = load(run, "summary.json")
    if summary.get("state") != "complete":
        raise SystemExit("The run is not complete")
    inputs = load(run, "inputs.json")
    return {
        "stage": summary["stage"],
        "run_directory": run.name,
        "plan": inputs["plan"],
        "plan_sha256": inputs["plan_sha256"],
        "source_fingerprint_sha256": inputs["source"]["sha256"],
        "environment": inputs["environment"],
        "candidate_scores_sha256": inputs["candidate_scores_sha256"],
        "dense": inputs["dense"],
        "dev_evaluation": load(run, "dev_evaluation.json"),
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
