import argparse
import hashlib
import json
from pathlib import Path


RECORDS = ("summary.json", "selection.json", "dev_evaluation.json", "error_slices.json", "export_check.json", "anchor.json", "inputs.json", "phase1.json", "phase2.json", "plan.json")
METRIC_KEYS = ("hits_at_1", "hits_at_5", "hits_at_10", "hits_at_100", "hits_at_200", "recall_at_10", "recall_at_100", "recall_at_200", "mrr_at_10", "median_rank")


def load(run, name):
    return json.loads((run / name).read_text(encoding="utf-8"))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def brief(result):
    return {"id": result["id"], "setting": result["setting"], "metrics": {key: result["metrics"][key] for key in METRIC_KEYS}}


def order(results):
    return sorted(results, key=lambda result: (-result["metrics"]["hits_at_10"], -result["metrics"]["hits_at_100"]))


def best_by_factor(results):
    factors = {
        "normalization": lambda setting: setting["normalization"],
        "query_mode": lambda setting: setting["query_mode"],
        "k1": lambda setting: setting["k1"],
        "b": lambda setting: setting["b"],
        "title_weight": lambda setting: setting["field_weights"]["title"],
        "description_weight": lambda setting: setting["field_weights"]["description"],
        "store_weight": lambda setting: setting["field_weights"]["store"],
        "features_weight": lambda setting: setting["field_weights"]["features"],
    }
    table = {}
    for name, key in factors.items():
        groups = {}
        for result in results:
            groups.setdefault(str(key(result["setting"])), []).append(result)
        table[name] = {
            value: {"settings": len(members), "best_id": order(members)[0]["id"], "best_hits_at_10": order(members)[0]["metrics"]["hits_at_10"], "best_hits_at_100": order(members)[0]["metrics"]["hits_at_100"]}
            for value, members in sorted(groups.items())
        }
    return table


def build(run):
    summary = load(run, "summary.json")
    if summary.get("state") != "complete":
        raise SystemExit("The run is not complete")
    selection = load(run, "selection.json")
    dev = load(run, "dev_evaluation.json")
    exports = load(run, "export_check.json")
    inputs = load(run, "inputs.json")
    phase1 = load(run, "phase1.json")["results"]
    phase2 = load(run, "phase2.json")
    plan = load(run, "plan.json")
    every = phase1 + phase2["results"]
    return {
        "stage": summary["stage"],
        "run_directory": run.name,
        "plan": {"sha256": summary["plan_sha256"], "hypotheses": plan["plan"]["hypotheses"], "selection": plan["plan"]["selection"]},
        "source_fingerprint_sha256": inputs["source"]["sha256"],
        "environment": {key: inputs["environment"][key] for key in ("python", "system", "machine", "packages")},
        "data_sha256": {name: value["sha256"] for name, value in inputs["data"]["files"].items()},
        "split_sha256": inputs["split_sha256"],
        "workers": inputs["workers"],
        "anchor": load(run, "anchor.json"),
        "selection_set": {"queries": inputs["selection_queries"], "role": "training partition of the frozen split; BM25 fits no parameters to labels"},
        "evaluated_settings": summary["evaluated_settings"],
        "phase1_top5": [brief(result) for result in order(phase1)[:5]],
        "phase1_bottom3": [brief(result) for result in order(phase1)[-3:]],
        "phase2_field_settings": phase2["field_settings"],
        "best_by_factor_on_selection_set": best_by_factor(every),
        "selection_top10": [brief(result) for result in selection["top10"]],
        "selected": brief(selection["selected"]),
        "dev": {
            "queries": inputs["dev_queries"],
            "role": dev["role"],
            "results": {role: brief(result) for role, result in dev["results"].items()},
            "paired_bootstrap": dev["paired_bootstrap_vs_reference"],
        },
        "error_slices_dev": load(run, "error_slices.json"),
        "candidate_recall": {key: value for key, value in exports.items() if "candidate" in key},
        "validation_csv_metrics": exports["validation_csv_metrics"],
        "artifact_sha256": exports["artifact_sha256"],
        "run_record_sha256": {name: digest(run / name) for name in RECORDS},
        "elapsed_seconds": summary["elapsed_seconds"],
        "kaggle_submitted": summary["kaggle_submitted"],
        "runtime_llm_api_calls": summary["runtime_llm_api_calls"],
        "limits": "Local CPU results. Settings were selected on the 16,000 training-partition queries; the 4,000-query DEV is a reused selection set evaluated once after selection, not an independent confirmation. No Kaggle score. Full 50,000-product catalog; training products are not excluded. Candidate files and CSVs stay local and are not committed.",
    }


def main():
    parser = argparse.ArgumentParser(description="Write aggregate-only Stage 1 evidence (no review text, no candidate lists) from a completed run directory")
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise SystemExit("The evidence file already exists; choose a new path")
    evidence = build(args.run.resolve())
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(evidence, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
