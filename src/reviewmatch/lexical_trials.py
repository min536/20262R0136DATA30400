import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import multiprocessing
from pathlib import Path
import shutil
import time

import numpy as np
from scipy import sparse

from .artifacts import environment_snapshot, read_json, seed_everything, source_fingerprint, write_json
from .bm25 import BM25Index
from .data import sha256_file
from .field_bm25 import FIELDS, QUERY_MODES, FieldCounts, query_matrix, rank_metrics, rank_queries, validate_setting
from .metrics import evaluate_retrieval
from .predictions import read_predictions, write_predictions
from .preparation import load_frozen
from .text import combine_reviews, tokenize


BASELINE = validate_setting({"normalization": "joint", "field_weights": {field: 1.0 for field in FIELDS}, "k1": 1.2, "b": 0.75, "query_mode": "raw"})
PLAN_KEYS = {"schema_version", "stage", "hypotheses", "selection", "phase1", "phase2", "dev_evaluation", "bootstrap", "export"}
DEV_ROLES = ["A1_baseline", "A1_previous_dev_best", "S1_selected", "S1_fields_only", "S1_query_and_saturation_only"]
_STATE = {}


def setting_id(setting):
    setting = validate_setting(setting)
    weights = "_".join(f"{field[0]}{setting['field_weights'][field]:g}" for field in FIELDS)
    return f"{setting['normalization']}_{weights}_k{setting['k1']:g}_b{setting['b']:g}_{setting['query_mode']}"


def field_key(setting):
    return setting["normalization"], tuple(setting["field_weights"][field] for field in FIELDS)


def load_plan(path):
    plan = read_json(path)
    if not isinstance(plan, dict) or set(plan) != PLAN_KEYS or plan["schema_version"] != 1:
        raise ValueError("Unsupported stage 1 plan")
    if plan["dev_evaluation"]["settings"] != DEV_ROLES:
        raise ValueError("Stage 1 plan DEV settings differ from the implemented roles")
    if plan["selection"]["metric"] != "hits_at_10" or plan["selection"]["ties"] != ["hits_at_100", "grid_order"]:
        raise ValueError("Stage 1 plan selection rule differs from the implemented rule")
    return plan


def phase1_settings(plan):
    grid = plan["phase1"]
    settings = []
    for normalization in grid["normalization"]:
        for title in grid["title"]:
            for description in grid["description"]:
                for store in grid["store"]:
                    for features in grid["features"]:
                        weights = {"title": title, "store": store, "features": features, "description": description}
                        settings.append(validate_setting({"normalization": normalization, "field_weights": weights, **grid["fixed"]}))
    return settings


def phase2_settings(plan, field_settings):
    grid = plan["phase2"]
    settings = []
    for normalization, weights in field_settings:
        for k1 in grid["k1"]:
            for b in grid["b"]:
                for mode in grid["query_mode"]:
                    settings.append(validate_setting({"normalization": normalization, "field_weights": dict(zip(FIELDS, weights)), "k1": k1, "b": b, "query_mode": mode}))
    return settings


def ranked(results):
    order = sorted(range(len(results)), key=lambda i: (-results[i]["metrics"]["hits_at_10"], -results[i]["metrics"]["hits_at_100"], i))
    return [results[i] for i in order]


def _init_worker(cache):
    cache = Path(cache)
    _STATE["counts"] = FieldCounts.load(cache / "catalog")
    _STATE["gold"] = np.load(cache / "selection_gold.npy")
    _STATE["queries"] = {mode: sparse.load_npz(cache / f"selection_{mode}.npz").tocsr() for mode in QUERY_MODES}


def _evaluate(setting):
    start = time.perf_counter()
    counts = _STATE["counts"]
    ranks, _ = rank_queries(_STATE["queries"][setting["query_mode"]], counts.weights(setting), counts.tie_rank, _STATE["gold"])
    return {"id": setting_id(setting), "setting": setting, "metrics": rank_metrics(ranks), "seconds": round(time.perf_counter() - start, 3)}


def evaluate_all(pool, settings, label):
    futures = {pool.submit(_evaluate, setting): position for position, setting in enumerate(settings)}
    results = [None] * len(settings)
    for done, future in enumerate(as_completed(futures), 1):
        results[futures[future]] = future.result()
        if done % 8 == 0 or done == len(settings):
            print(f"{label}: {done}/{len(settings)} settings", flush=True)
    return results


def paired_bootstrap(candidate, reference, resamples, seed):
    candidate = np.asarray(candidate, dtype=bool)
    reference = np.asarray(reference, dtype=bool)
    difference = candidate.astype(np.float64) - reference.astype(np.float64)
    rng = np.random.default_rng(seed)
    samples = np.empty(resamples, dtype=np.float64)
    for start in range(0, resamples, 500):
        rows = rng.integers(0, len(difference), size=(min(500, resamples - start), len(difference)))
        samples[start : start + len(rows)] = difference[rows].mean(axis=1)
    return {
        "recall_at_10_difference": float(difference.mean()),
        "ci95": [float(np.quantile(samples, 0.025)), float(np.quantile(samples, 0.975))],
        "wins": int((candidate & ~reference).sum()),
        "losses": int((~candidate & reference).sum()),
        "resamples": resamples,
        "seed": seed,
    }


def _bucket(value, edges):
    lower = 0
    for edge in edges:
        if value < edge:
            return f"{lower}_{edge - 1}"
        lower = edge
    return f"{lower}_plus"


def error_slices(validation, catalog_by_id, metadata_lengths, ranks_by_role):
    groups = {}

    def add(family, bucket, position):
        groups.setdefault(family, {}).setdefault(bucket, []).append(position)

    for position, row in enumerate(validation):
        item = catalog_by_id[row["item_id"]]
        tokens = tokenize(combine_reviews(row))
        title = set(tokenize(item.get("title") or ""))
        add("top_level_category", row["category_path"].split(" > ")[0], position)
        add("gold_description", "present" if item.get("description") else "empty", position)
        add("gold_features", "present" if item.get("features") else "empty", position)
        add("gold_metadata_tokens", _bucket(metadata_lengths[row["item_id"]], (64, 128, 256, 512)), position)
        add("review_tokens", _bucket(len(tokens), (128, 256, 512)), position)
        if not title:
            add("gold_title_word_overlap", "no_title_tokens", position)
        else:
            share = len(title & set(tokens)) / len(title)
            add("gold_title_word_overlap", "none" if share == 0 else "under_25pct" if share < 0.25 else "25_50pct" if share < 0.5 else "50pct_plus", position)
    report = {}
    for family, buckets in groups.items():
        report[family] = {}
        for bucket, positions in sorted(buckets.items()):
            positions = np.asarray(positions)
            entry = {"n": int(len(positions))}
            for role, ranks in ranks_by_role.items():
                selected = ranks[positions]
                entry[role] = {"hits_at_10": int((selected <= 10).sum()), "recall_at_10": float((selected <= 10).mean()), "hits_at_100": int((selected <= 100).sum()), "recall_at_100": float((selected <= 100).mean())}
            report[family][bucket] = entry
    report["gold_rank"] = {}
    for role, ranks in ranks_by_role.items():
        report["gold_rank"][role] = {
            "1_10": int((ranks <= 10).sum()),
            "11_100": int(((ranks > 10) & (ranks <= 100)).sum()),
            "101_1000": int(((ranks > 100) & (ranks <= 1000)).sum()),
            "1001_plus": int((ranks > 1000).sum()),
        }
    return report


def run(args):
    started = time.perf_counter()
    plan = load_plan(args.plan)
    dataset, split, training, validation = load_frozen(args.data_dir, args.baseline)
    output = Path(args.output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    status = {"state": "running", "stage": "prepare"}
    write_json(output / "status.json", status)
    cache = output / ".cache"
    try:
        write_json(output / "plan.json", {"plan": plan, "sha256": sha256_file(args.plan)})
        write_json(output / "inputs.json", {
            "data": dataset.manifest(),
            "split_sha256": sha256_file(Path(args.baseline) / "split.json"),
            "baseline_index_sha256": {name: sha256_file(Path(args.baseline) / "index" / name) for name in ("metadata.json", "weights.npz")},
            "source": source_fingerprint(),
            "environment": environment_snapshot(),
            "seeding": seed_everything(42),
            "workers": args.workers,
            "selection_queries": len(training),
            "dev_queries": len(validation),
            "test_queries": len(dataset.test),
            "candidate_catalog": len(dataset.catalog),
        })
        counts = FieldCounts(dataset.catalog)
        positions = {item_id: index for index, item_id in enumerate(counts.item_ids)}
        counts.save(cache / "catalog")
        np.save(cache / "selection_gold.npy", np.asarray([positions[row["item_id"]] for row in training], dtype=np.int64))
        for mode in QUERY_MODES:
            sparse.save_npz(cache / f"selection_{mode}.npz", query_matrix(training, counts.vocabulary, mode), compressed=False)
        dev_gold = np.asarray([positions[row["item_id"]] for row in validation], dtype=np.int64)
        dev_queries = {mode: query_matrix(validation, counts.vocabulary, mode) for mode in QUERY_MODES}

        status["stage"] = "anchor"
        write_json(output / "status.json", status)
        frozen = BM25Index.load(Path(args.baseline) / "index")
        own = counts.weights(BASELINE)
        identical = frozen.item_ids == counts.item_ids and list(frozen.vocabulary) == list(counts.vocabulary) and own.shape == frozen.weights.shape and (own != frozen.weights).nnz == 0
        _, anchor_top = rank_queries(dev_queries["raw"], frozen.weights, counts.tie_rank, top_k=10)
        _, saved_ids, saved_rows = read_predictions(Path(args.baseline) / "validation_predictions.csv")
        same_rows = saved_ids == [row["query_id"] for row in validation] and [[counts.item_ids[i] for i in row] for row in anchor_top] == saved_rows
        anchor = {"baseline_weights_identical": bool(identical), "baseline_validation_csv_reproduced": bool(same_rows), "baseline_validation_rows": len(saved_rows)}
        write_json(output / "anchor.json", anchor)
        if not (identical and same_rows):
            raise ValueError("Stage 1 pipeline does not reproduce the frozen baseline")
        print("Anchor: frozen baseline weights and validation CSV reproduced", flush=True)

        context = multiprocessing.get_context("spawn")
        with ProcessPoolExecutor(max_workers=args.workers, mp_context=context, initializer=_init_worker, initargs=(str(cache),)) as pool:
            status["stage"] = "phase1"
            write_json(output / "status.json", status)
            results1 = evaluate_all(pool, phase1_settings(plan), "phase1")
            write_json(output / "phase1.json", {"results": results1})
            carried = []
            for result in ranked(results1):
                key = field_key(result["setting"])
                if key not in carried:
                    carried.append(key)
                if len(carried) == plan["phase2"]["carry_top_field_settings"]:
                    break
            field_settings = list(dict.fromkeys(([field_key(BASELINE)] if plan["phase2"]["include_baseline_fields"] else []) + carried))
            seen = {result["id"] for result in results1}
            settings2 = [setting for setting in phase2_settings(plan, field_settings) if setting_id(setting) not in seen]
            status["stage"] = "phase2"
            write_json(output / "status.json", status)
            results2 = evaluate_all(pool, settings2, "phase2")
            write_json(output / "phase2.json", {"field_settings": [list(key) for key in field_settings], "results": results2})
        leaderboard = ranked(results1 + results2)
        selected = leaderboard[0]["setting"]
        write_json(output / "selection.json", {"rule": plan["selection"], "selected": leaderboard[0], "top10": leaderboard[:10], "evaluated_settings": len(leaderboard)})
        print(f"Selected on training queries: {leaderboard[0]['id']} hits@10={leaderboard[0]['metrics']['hits_at_10']}/{len(training)}", flush=True)

        status["stage"] = "dev_evaluation"
        write_json(output / "status.json", status)
        roles = {
            "A1_baseline": BASELINE,
            "A1_previous_dev_best": {**BASELINE, "k1": 1.8},
            "S1_selected": selected,
            "S1_fields_only": {**selected, "k1": BASELINE["k1"], "b": BASELINE["b"], "query_mode": BASELINE["query_mode"]},
            "S1_query_and_saturation_only": {**BASELINE, "k1": selected["k1"], "b": selected["b"], "query_mode": selected["query_mode"]},
        }
        dev_ranks, dev_results, by_id = {}, {}, {}
        for role in DEV_ROLES:
            setting = validate_setting(roles[role])
            key = setting_id(setting)
            if key not in by_id:
                by_id[key] = rank_queries(dev_queries[setting["query_mode"]], counts.weights(setting), counts.tie_rank, dev_gold)[0]
            dev_ranks[role] = by_id[key]
            dev_results[role] = {"id": key, "setting": setting, "metrics": rank_metrics(by_id[key])}
        frozen_metrics = read_json(Path(args.baseline) / "validation_metrics.json")
        if dev_results["A1_baseline"]["metrics"]["hits_at_10"] != frozen_metrics["hits_at_10"]:
            raise ValueError("DEV baseline hits differ from the frozen baseline metrics")
        previous = {(trial["k1"], trial["b"]): trial["metrics"]["hits_at_10"] for trial in read_json(args.previous_trials)["trials"]}
        if dev_results["A1_previous_dev_best"]["metrics"]["hits_at_10"] != previous[(1.8, 0.75)]:
            raise ValueError("DEV previous-best hits differ from the recorded CPU trial")
        reference = dev_ranks[plan["bootstrap"]["reference"]] <= 10
        comparisons = {
            role: paired_bootstrap(dev_ranks[role] <= 10, reference, plan["bootstrap"]["resamples"], plan["bootstrap"]["seed"])
            for role in DEV_ROLES if role != plan["bootstrap"]["reference"]
        }
        comparisons["S1_selected_vs_A1_previous_dev_best"] = paired_bootstrap(dev_ranks["S1_selected"] <= 10, dev_ranks["A1_previous_dev_best"] <= 10, plan["bootstrap"]["resamples"], plan["bootstrap"]["seed"])
        write_json(output / "dev_evaluation.json", {"role": plan["dev_evaluation"]["role"], "results": dev_results, "paired_bootstrap_vs_reference": comparisons})
        np.savez(output / "dev_ranks.npz", query_ids=np.asarray([row["query_id"] for row in validation]), **{role: ranks for role, ranks in dev_ranks.items()})
        catalog_by_id = {item["item_id"]: item for item in dataset.catalog}
        metadata_lengths = {item_id: int(sum(counts.lengths[field][index] for field in FIELDS)) for index, item_id in enumerate(counts.item_ids)}
        slices = error_slices(validation, catalog_by_id, metadata_lengths, {"A1_baseline": dev_ranks["A1_baseline"], "S1_selected": dev_ranks["S1_selected"]})
        write_json(output / "error_slices.json", slices)

        status["stage"] = "export"
        write_json(output / "status.json", status)
        weights = counts.weights(selected)
        mode = selected["query_mode"]
        top_k = plan["export"]["top_k"]
        exports = {}
        for name, instances in (("train", training), ("validation", validation), ("test", dataset.test)):
            queries = dev_queries[mode] if name == "validation" else query_matrix(instances, counts.vocabulary, mode)
            _, top = rank_queries(queries, weights, counts.tie_rank, top_k=top_k)
            np.save(output / f"candidates_top{top_k}_{name}.npy", top, allow_pickle=False)
            write_json(output / f"candidates_{name}_query_ids.json", [row["query_id"] for row in instances])
            if name != "test":
                gold = np.asarray([positions[row["item_id"]] for row in instances])
                hits = int((top == gold[:, None]).any(axis=1).sum())
                exports[f"{name}_candidate_hits_at_{top_k}"] = hits
                exports[f"{name}_candidate_recall_at_{top_k}"] = hits / len(instances)
            if name != "train":
                write_predictions(output / f"{name}_predictions.csv", [row["query_id"] for row in instances], [[counts.item_ids[i] for i in row[:10]] for row in top], counts.item_ids)
            print(f"Exported {name}: {len(instances)} queries", flush=True)
        _, _, csv_rows = read_predictions(output / "validation_predictions.csv")
        csv_metrics = evaluate_retrieval(csv_rows, [row["item_id"] for row in validation])
        if csv_metrics["hits_at_10"] != dev_results["S1_selected"]["metrics"]["hits_at_10"]:
            raise ValueError("Validation CSV does not reproduce the rank-based DEV result")
        if exports[f"validation_candidate_hits_at_{top_k}"] != dev_results["S1_selected"]["metrics"][f"hits_at_{top_k}"]:
            raise ValueError("Exported validation candidates do not match the rank-based recall")
        exports["validation_csv_metrics"] = csv_metrics
        artifacts = sorted(path.name for path in output.iterdir() if path.is_file() and path.suffix in {".csv", ".npy", ".npz"})
        exports["artifact_sha256"] = {name: sha256_file(output / name) for name in artifacts}
        write_json(output / "export_check.json", exports)
        shutil.rmtree(cache)
        summary = {
            "state": "complete",
            "stage": plan["stage"],
            "plan_sha256": sha256_file(args.plan),
            "evaluated_settings": len(leaderboard),
            "selected": leaderboard[0]["id"],
            "selection_metrics": leaderboard[0]["metrics"],
            "dev_metrics": {role: result["metrics"] for role, result in dev_results.items()},
            "dev_comparisons": comparisons,
            "candidate_recall": {key: value for key, value in exports.items() if key.endswith(f"recall_at_{top_k}")},
            "elapsed_seconds": round(time.perf_counter() - started, 1),
            "kaggle_submitted": False,
            "runtime_llm_api_calls": 0,
        }
        write_json(output / "summary.json", summary)
        write_json(output / "status.json", {"state": "complete", "stage": "complete"})
        print(f"Complete in {summary['elapsed_seconds']} s", flush=True)
    except Exception as error:
        write_json(output / "status.json", {"state": "failed", "stage": status["stage"], "error_type": type(error).__name__})
        raise


def main():
    parser = argparse.ArgumentParser(prog="reviewmatch.lexical_trials")
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--previous-trials", type=Path, required=True)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if not 1 <= args.workers <= 8:
        raise SystemExit("workers must be between 1 and 8")
    run(args)


if __name__ == "__main__":
    main()
