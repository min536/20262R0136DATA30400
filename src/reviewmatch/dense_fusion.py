"""Stage 5 dense fusion: the Stage 5 v2 LambdaMART order combined with the AWS fine-tuned BERT cosine.

Both signals score the same Stage 1 top-200 pool. The encoder never saw DEV or test reviews, but it did see every
training-partition query, so there is no out-of-sample dense score to fit a fusion on the training partition. Each
fusion is therefore fitted on four DEV folds and applied to the fifth; the out-of-fold DEV ranks are the result.
"""

import argparse
from pathlib import Path
import time

import numpy as np

from .artifacts import environment_snapshot, read_json, seed_everything, source_fingerprint, write_json
from .data import sha256_file
from .field_bm25 import FIELDS, FieldCounts
from .lexical_rerank import gold_rank_buckets, labels_for, predict, rank_summary, ranks_of, rerank, train_ranker
from .lexical_trials import error_slices, paired_bootstrap
from .metrics import evaluate_retrieval
from .predictions import read_predictions, validate_prediction_file, write_predictions
from .preparation import load_frozen


PLAN_KEYS = {"schema_version", "stage", "question", "hypothesis", "inputs", "dev_folds", "methods", "selection", "limits", "bootstrap"}
METHOD_TYPES = ("reference", "rrf", "zscore_linear", "stacked_lambdamart")
STACK_FEATURES = ("rr_score", "rr_rank", "rr_gap_to_top", "dense_cosine", "dense_rank", "dense_gap_to_top", "s1_rank")


def load_plan(path):
    plan = read_json(path)
    if set(plan) != PLAN_KEYS:
        raise ValueError("Fusion plan keys differ from the expected schema")
    types = [method["type"] for method in plan["methods"]]
    if types[0] != "reference" or any(kind not in METHOD_TYPES for kind in types) or len({m["id"] for m in plan["methods"]}) != len(types):
        raise ValueError("Fusion methods must start with the reference and use known, unique ids")
    for method in plan["methods"]:
        if method["type"] == "stacked_lambdamart" and tuple(method["features"]) != STACK_FEATURES:
            raise ValueError("Stacked features differ from the implemented feature list")
    return plan


def pool_ranks(scores):
    """1-based rank of every pool column under descending score; ties keep pool (Stage 1) order, as in rerank."""
    order = np.lexsort((np.broadcast_to(np.arange(scores.shape[1]), scores.shape), -scores), axis=1)
    ranks = np.empty(order.shape, dtype=np.int64)
    np.put_along_axis(ranks, order, np.broadcast_to(np.arange(1, scores.shape[1] + 1), order.shape), axis=1)
    return ranks


def zscore(values):
    mean = values.mean(axis=1, keepdims=True)
    spread = values.std(axis=1, keepdims=True)
    return np.divide(values - mean, spread, out=np.zeros_like(values, dtype=np.float64), where=spread > 0)


def rrf_scores(rerank_scores, dense_scores, weight, constant):
    return weight / (constant + pool_ranks(rerank_scores)) + (1.0 - weight) / (constant + pool_ranks(dense_scores))


def zlinear_scores(rerank_scores, dense_scores, weight):
    return zscore(rerank_scores) + weight * zscore(dense_scores)


def grid(method):
    if method["type"] == "rrf":
        return [{"rerank_weight": w} for w in method["rerank_weights"]]
    if method["type"] == "zscore_linear":
        return [{"dense_weight": w} for w in method["dense_weights"]]
    raise ValueError("Only grid methods have parameters")


def grid_scores(method, parameter, rerank_scores, dense_scores):
    if method["type"] == "rrf":
        return rrf_scores(rerank_scores, dense_scores, parameter["rerank_weight"], method["constant"])
    return zlinear_scores(rerank_scores, dense_scores, parameter["dense_weight"])


def stack_features(rerank_scores, dense_scores):
    pool = np.broadcast_to(np.arange(1, rerank_scores.shape[1] + 1, dtype=np.float64), rerank_scores.shape)
    columns = (rerank_scores, pool_ranks(rerank_scores), rerank_scores - rerank_scores.max(axis=1, keepdims=True),
               dense_scores, pool_ranks(dense_scores), dense_scores - dense_scores.max(axis=1, keepdims=True), pool)
    return np.stack([np.asarray(column, dtype=np.float64) for column in columns], axis=2).astype(np.float32)


def dev_folds(n, k, seed):
    fold_of = np.empty(n, dtype=np.int64)
    fold_of[np.random.default_rng(seed).permutation(n)] = np.arange(n) % k
    return fold_of


def hit_key(ranks):
    return (int((ranks <= 10).sum()), float(np.where(ranks <= 10, 1.0 / ranks, 0.0).sum()))


def cross_select(ranks_by_parameter, fold_of):
    """Per held fold, the parameter with the most hits@10 (then MRR@10, then grid order) on the other folds."""
    chosen = []
    oof = np.empty(len(fold_of), dtype=np.int64)
    for fold in range(int(fold_of.max()) + 1):
        fit, held = fold_of != fold, fold_of == fold
        best = sorted(range(len(ranks_by_parameter)), key=lambda i: (tuple(-v for v in hit_key(ranks_by_parameter[i][fit])), i))[0]
        chosen.append(best)
        oof[held] = ranks_by_parameter[best][held]
    return oof, chosen


def best_parameter(ranks_by_parameter):
    return sorted(range(len(ranks_by_parameter)), key=lambda i: (tuple(-v for v in hit_key(ranks_by_parameter[i])), i))[0]


def stacked_cross_fit(lightgbm, method, features, labels, fold_of):
    scores = np.empty(labels.shape, dtype=np.float64)
    models, records = [], []
    for fold in range(int(fold_of.max()) + 1):
        fit = np.flatnonzero(fold_of != fold)
        held = fold_of == fold
        shuffled = np.random.default_rng(method["ranker"]["seed"] + fold).permutation(fit)
        stop_count = int(round(method["early_stopping_fraction"] * len(fit)))
        stop, train = np.sort(shuffled[:stop_count]), np.sort(shuffled[stop_count:])
        begin = time.perf_counter()
        model = train_ranker(lightgbm, method["configuration"], method["ranker"], features[train], labels[train], features[stop], labels[stop], feature_names=STACK_FEATURES)
        scores[held] = predict(model, features[held])
        importance = model.feature_importance(importance_type="gain")
        total = float(importance.sum()) or 1.0
        records.append({"fold": fold, "train_queries": int(len(train)), "early_stopping_queries": int(len(stop)), "best_iteration": int(model.best_iteration),
                        "gain_share": {name: float(value) / total for name, value in zip(STACK_FEATURES, importance)}, "seconds": round(time.perf_counter() - begin, 1)})
        models.append(model)
    return scores, models, records


def dense_cosines(query_vectors, item_vectors, candidates, batch_size=256):
    result = np.empty(candidates.shape, dtype=np.float64)
    for start in range(0, len(candidates), batch_size):
        block = candidates[start : start + batch_size]
        result[start : start + batch_size] = np.einsum("qd,qcd->qc", query_vectors[start : start + batch_size], item_vectors[block])
    return result


def load_dense(plan, item_ids, query_ids_by_split):
    inputs = plan["inputs"]
    run = Path(inputs["dense_run"])
    complete = read_json(run / "complete.json")
    if not complete["complete"]:
        raise ValueError("Dense feature run is incomplete")
    pooling = inputs["pooling"]
    hashes = {}
    for group in ("catalog", "queries"):
        name = f"features/{group}/{pooling}.npy"
        observed = sha256_file(run / name)
        if observed != complete["artifact_sha256"][name]:
            raise ValueError(f"Dense feature checksum differs: {name}")
        hashes[name] = observed
    dense_ids = read_json(inputs["dense_catalog_ids"])
    if dense_ids != sorted(dense_ids) or set(dense_ids) != set(item_ids) or len(dense_ids) != len(item_ids):
        raise ValueError("Dense catalog rows do not cover the catalog in sorted ID order")
    row_of = {item_id: row for row, item_id in enumerate(dense_ids)}
    catalog = np.load(run / f"features/catalog/{pooling}.npy", allow_pickle=False).astype(np.float32)[[row_of[item_id] for item_id in item_ids]]
    query_ids_path = run / "features/queries/query_ids.json"
    if sha256_file(query_ids_path) != complete["artifact_sha256"]["features/queries/query_ids.json"]:
        raise ValueError("Dense query row order checksum differs")
    query_ids = read_json(query_ids_path)
    query_row = {query_id: row for row, query_id in enumerate(query_ids)}
    matrix = np.load(run / f"features/queries/{pooling}.npy", mmap_mode="r", allow_pickle=False)
    if len(query_ids) != len(matrix) or len(query_row) != len(query_ids):
        raise ValueError("Dense query IDs must identify every embedding exactly once")
    queries = {name: np.asarray(matrix[[query_row[q] for q in ids]], dtype=np.float32) for name, ids in query_ids_by_split.items()}
    return catalog, queries, {"feature_sha256": hashes, "complete_sha256": sha256_file(run / "complete.json"), "query_rows": len(query_ids)}


def full_catalog_hits(query_vectors, item_vectors, gold, batch_size=512):
    hits = 0
    for start in range(0, len(gold), batch_size):
        scores = query_vectors[start : start + batch_size] @ item_vectors.T
        block = gold[start : start + batch_size]
        rank = (scores > scores[np.arange(len(block)), block][:, None]).sum(axis=1) + 1
        hits += int((rank <= 10).sum())
    return hits


def run(args):
    import lightgbm

    started = time.perf_counter()
    plan = load_plan(args.plan)
    inputs = plan["inputs"]
    dataset, split, training, validation = load_frozen(args.data_dir, args.baseline)
    rerank_run, reference_run = Path(inputs["rerank_run"]), Path(inputs["reference_rerank_run"])
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "status.json", {"state": "running"})
    try:
        rerank_summary, reference_summary = read_json(rerank_run / "summary.json"), read_json(reference_run / "summary.json")
        for name in ("validation_predictions.csv", "test_predictions.csv"):
            if rerank_summary["artifact_sha256"][name] != reference_summary["artifact_sha256"][name]:
                raise ValueError(f"Score run does not reproduce the reference Stage 5 {name}")
        saved = np.load(rerank_run / "candidate_scores.npz", allow_pickle=False)
        if sha256_file(rerank_run / "candidate_scores.npz") != rerank_summary["artifact_sha256"]["candidate_scores.npz"]:
            raise ValueError("Candidate score file checksum differs from its run summary")
        item_ids = [item["item_id"] for item in dataset.catalog]
        if list(saved["item_ids"]) != item_ids:
            raise ValueError("Candidate positions use a different catalog order")
        sets = {"validation": validation, "test": dataset.test}
        query_ids = {name: [row["query_id"] for row in rows] for name, rows in sets.items()}
        for name in sets:
            if list(saved[f"{name}_query_ids"]) != query_ids[name]:
                raise ValueError(f"Saved {name} query order differs from the frozen split")
        candidates = {name: saved[f"{name}_candidates"].astype(np.int64) for name in sets}
        rerank_scores = {name: saved[f"{name}_scores"].astype(np.float64) for name in sets}
        depth = candidates["validation"].shape[1]

        catalog_vectors, query_vectors, dense_record = load_dense(plan, item_ids, query_ids)
        write_json(output / "inputs.json", {
            "plan": plan, "plan_sha256": sha256_file(args.plan), "data": dataset.manifest(), "split_sha256": sha256_file(Path(args.baseline) / "split.json"),
            "rerank_summary_sha256": sha256_file(rerank_run / "summary.json"), "reference_rerank_summary_sha256": sha256_file(reference_run / "summary.json"),
            "candidate_scores_sha256": rerank_summary["artifact_sha256"]["candidate_scores.npz"], "dense": dense_record,
            "source": source_fingerprint(), "environment": {**environment_snapshot(), "lightgbm": lightgbm.__version__}, "seeding": seed_everything(42),
        })
        positions = {item_id: index for index, item_id in enumerate(item_ids)}
        gold = np.asarray([positions[row["item_id"]] for row in validation])
        dense_hits = full_catalog_hits(query_vectors["validation"], catalog_vectors, gold)
        if dense_hits != inputs["dense_reference_dev_hits_at_10"]:
            raise ValueError(f"Dense embeddings give {dense_hits} DEV hits@10, not the AWS record")
        dense_scores = {name: dense_cosines(query_vectors[name], catalog_vectors, candidates[name]) for name in sets}
        print(f"Dense DEV full-catalog hits@10 {dense_hits}; pool {depth}", flush=True)

        fold_of = dev_folds(len(validation), plan["dev_folds"]["k"], plan["dev_folds"]["seed"])
        write_json(output / "folds.json", {"query_ids_by_fold": [[query_ids["validation"][i] for i in np.flatnonzero(fold_of == k)] for k in range(plan["dev_folds"]["k"])]})
        missing = depth + 1
        val_r, val_d, val_c = rerank_scores["validation"], dense_scores["validation"], candidates["validation"]
        results, oof_ranks, oof_scores, test_scores = {}, {}, {}, {}
        for method in plan["methods"]:
            begin = time.perf_counter()
            if method["type"] == "reference":
                scores = val_r
                ranks = ranks_of(rerank(scores, val_c), gold, missing)
                if int((ranks <= 10).sum()) != reference_summary["dev_selected"]["hits_at_10"]:
                    raise ValueError("Saved scores do not reproduce the Stage 5 v2 DEV result")
                record = {"parameters": None}
                test_scores[method["id"]] = rerank_scores["test"]
            elif method["type"] in ("rrf", "zscore_linear"):
                parameters = grid(method)
                scored = [grid_scores(method, p, val_r, val_d) for p in parameters]
                ranks_by = [ranks_of(rerank(s, val_c), gold, missing) for s in scored]
                ranks, chosen = cross_select(ranks_by, fold_of)
                scores = np.empty_like(val_r)
                for fold, index in enumerate(chosen):
                    scores[fold_of == fold] = scored[index][fold_of == fold]
                full = best_parameter(ranks_by)
                record = {"cross_selected_by_fold": [parameters[i] for i in chosen], "test_parameter": parameters[full],
                          "in_sample_grid": [{"parameter": p, "hits_at_10": int((r <= 10).sum())} for p, r in zip(parameters, ranks_by)]}
                test_scores[method["id"]] = grid_scores(method, parameters[full], rerank_scores["test"], dense_scores["test"])
            else:
                features = stack_features(val_r, val_d)
                scores, models, folds_record = stacked_cross_fit(lightgbm, method, features, labels_for(val_c, gold), fold_of)
                ranks = ranks_of(rerank(scores, val_c), gold, missing)
                test_features = stack_features(rerank_scores["test"], dense_scores["test"])
                test_scores[method["id"]] = np.mean([predict(model, test_features) for model in models], axis=0)
                record = {"folds": folds_record}
            oof_ranks[method["id"]], oof_scores[method["id"]] = ranks, scores
            results[method["id"]] = {"type": method["type"], "dev_out_of_fold": rank_summary(ranks, depth), "seconds": round(time.perf_counter() - begin, 1), **record}
            print(f"{method['id']}: out-of-fold DEV hits@10 {results[method['id']]['dev_out_of_fold']['hits_at_10']}", flush=True)

        order = [method["id"] for method in plan["methods"]]
        selected = sorted(order, key=lambda m: (-results[m]["dev_out_of_fold"]["hits_at_10"], -results[m]["dev_out_of_fold"]["mrr_at_10"], order.index(m)))[0]
        anchor = order[0]
        resamples, seed = plan["bootstrap"]["resamples"], plan["bootstrap"]["seed"]
        comparisons = {f"{m}_vs_{anchor}": paired_bootstrap(oof_ranks[m] <= 10, oof_ranks[anchor] <= 10, resamples, seed) for m in order if m != anchor}
        stage1_ranks = ranks_of(val_c, gold, missing)
        comparisons["selected_vs_stage1"] = paired_bootstrap(oof_ranks[selected] <= 10, stage1_ranks <= 10, resamples, seed)
        dense_pool_ranks = ranks_of(rerank(val_d, val_c), gold, missing)
        write_json(output / "dev_evaluation.json", {
            "role": "out-of-fold DEV; " + plan["limits"], "selected": selected, "methods": results, "paired_bootstrap": comparisons,
            "references": {"stage1_order": rank_summary(stage1_ranks, depth), "dense_only_pool_order": rank_summary(dense_pool_ranks, depth),
                           "dense_full_catalog_hits_at_10": dense_hits},
            "gold_rank": {m: gold_rank_buckets(oof_ranks[m], depth) for m in order},
            "rescued_vs_anchor": {m: {"gained": int(((oof_ranks[m] <= 10) & (oof_ranks[anchor] > 10)).sum()), "lost": int(((oof_ranks[m] > 10) & (oof_ranks[anchor] <= 10)).sum())} for m in order if m != anchor},
        })
        counts = FieldCounts(dataset.catalog)
        metadata_lengths = {item_id: int(sum(counts.lengths[field][index] for field in FIELDS)) for index, item_id in enumerate(counts.item_ids)}
        catalog_by_id = {item["item_id"]: item for item in dataset.catalog}
        write_json(output / "error_slices.json", error_slices(validation, catalog_by_id, metadata_lengths, {"stage1_order": stage1_ranks, anchor: oof_ranks[anchor], "selected": oof_ranks[selected]}))
        np.savez(output / "dev_ranks.npz", query_ids=np.asarray(query_ids["validation"]), fold_of=fold_of, stage1_order=stage1_ranks, **oof_ranks)

        orderings = {"validation": rerank(oof_scores[selected], val_c), "test": rerank(test_scores[selected], candidates["test"])}
        for name, ordered in orderings.items():
            write_predictions(output / f"{name}_predictions.csv", query_ids[name], [[item_ids[i] for i in row[:10]] for row in ordered], item_ids)
        _, _, rows = read_predictions(output / "validation_predictions.csv")
        csv_metrics = evaluate_retrieval(rows, [row["item_id"] for row in validation])
        if csv_metrics["hits_at_10"] != results[selected]["dev_out_of_fold"]["hits_at_10"]:
            raise ValueError("Validation CSV does not reproduce the out-of-fold result")
        test_check = validate_prediction_file(output / "test_predictions.csv", query_ids["test"], item_ids)
        artifacts = {name: sha256_file(output / name) for name in ("validation_predictions.csv", "test_predictions.csv", "dev_ranks.npz")}
        summary = {
            "state": "complete", "stage": plan["stage"], "plan_sha256": sha256_file(args.plan), "selected": selected,
            "selected_test_parameter": results[selected].get("test_parameter"), "dev_anchor": results[anchor]["dev_out_of_fold"],
            "dev_selected_out_of_fold": results[selected]["dev_out_of_fold"], "selected_vs_anchor": comparisons.get(f"{selected}_vs_{anchor}"),
            "validation_csv_metrics": csv_metrics, "test_csv_check": test_check, "artifact_sha256": artifacts,
            "elapsed_seconds": round(time.perf_counter() - started, 1), "kaggle_submitted": False, "runtime_llm_api_calls": 0,
        }
        write_json(output / "summary.json", summary)
        write_json(output / "status.json", {"state": "complete"})
        print(f"Complete in {summary['elapsed_seconds']} s: DEV hits@10 {anchor} {results[anchor]['dev_out_of_fold']['hits_at_10']} -> {selected} "
              f"{results[selected]['dev_out_of_fold']['hits_at_10']} (out-of-fold)", flush=True)
    except Exception as error:
        write_json(output / "status.json", {"state": "failed", "error_type": type(error).__name__})
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--baseline", required=True)
    parser.add_argument("--plan", required=True)
    parser.add_argument("--output", required=True)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
