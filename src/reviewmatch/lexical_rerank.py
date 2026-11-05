import argparse
from pathlib import Path
import time

import numpy as np
from scipy import sparse

from .artifacts import environment_snapshot, read_json, seed_everything, source_fingerprint, write_json
from .data import sha256_file
from .field_bm25 import FIELDS, FieldCounts, query_matrix, validate_setting
from .lexical_trials import BASELINE, error_slices, paired_bootstrap, setting_id
from .metrics import evaluate_retrieval
from .predictions import read_predictions, write_predictions
from .preparation import load_frozen
from .text import tokenize


FEATURES = (
    "s1_score", "s1_rank", "s1_ratio_to_top", "bm25_title", "bm25_store", "bm25_features", "bm25_description", "bm25_baseline_raw",
    "title_matched", "title_coverage", "title_idf_matched", "title_idf_coverage", "reviews_with_title_hit", "store_matched", "store_coverage",
    "title_length", "store_length", "features_length", "description_length", "query_unique_terms",
)
PLAN_KEYS = {"schema_version", "stage", "question", "candidates", "lexical_setting", "inner_split", "ranker", "selection", "dev_evaluation", "bootstrap"}


def load_plan(path):
    plan = read_json(path)
    if not isinstance(plan, dict) or set(plan) != PLAN_KEYS or plan["schema_version"] != 1:
        raise ValueError("Unsupported stage 5 plan")
    if plan["selection"]["metric"] != "hits_at_10" or plan["selection"]["ties"] != ["hits_at_100", "configuration_order"]:
        raise ValueError("Stage 5 selection rule differs from the implemented rule")
    validate_setting(plan["lexical_setting"])
    return plan


def review_matrices(instances, vocabulary):
    matrices = []
    for review in range(5):
        rows, columns = [], []
        for row, instance in enumerate(instances):
            for term in set(tokenize(instance["reviews"][review]["text"])):
                column = vocabulary.get(term)
                if column is not None:
                    rows.append(row)
                    columns.append(column)
        matrix = sparse.csr_matrix((np.ones(len(rows)), (rows, columns)), shape=(len(instances), len(vocabulary)))
        matrix.sum_duplicates()
        matrices.append(matrix)
    return matrices


class ItemSide:
    def __init__(self, counts, setting):
        setting = validate_setting(setting)
        self.counts = counts
        self.weights = {"s1": counts.weights(setting), "baseline": counts.weights(BASELINE)}
        for field in FIELDS:
            single = {name: (1.0 if name == field else 0.0) for name in FIELDS}
            self.weights[field] = counts.weights({**setting, "field_weights": single})
        presence = sum((counts.counts[field] > 0).astype(np.float64) for field in FIELDS)
        document_frequency = np.asarray((presence > 0).sum(axis=0)).ravel()
        n_items = len(counts.item_ids)
        idf = np.log1p((n_items - document_frequency + 0.5) / (document_frequency + 0.5))
        title = (counts.counts["title"] > 0).astype(np.float64)
        store = (counts.counts["store"] > 0).astype(np.float64)
        self.title = title.transpose().tocsr()
        self.title_idf = (title @ sparse.diags(idf)).transpose().tocsr()
        self.store = store.transpose().tocsr()
        self.title_unique = np.asarray(title.sum(axis=1)).ravel()
        self.title_idf_total = np.asarray((title @ sparse.diags(idf)).sum(axis=1)).ravel()
        self.store_unique = np.asarray(store.sum(axis=1)).ravel()
        self.lengths = counts.lengths


def gather(queries, matrix, candidates, batch_size=512):
    result = np.empty(candidates.shape, dtype=np.float64)
    for start in range(0, queries.shape[0], batch_size):
        dense = (queries[start : start + batch_size] @ matrix).toarray()
        result[start : start + batch_size] = np.take_along_axis(dense, candidates[start : start + batch_size], axis=1)
    return result


def build_features(instances, candidates, items, vocabulary):
    candidates = np.asarray(candidates, dtype=np.int64)
    binary = query_matrix(instances, vocabulary, "binary")
    raw = query_matrix(instances, vocabulary, "raw")
    columns = {}
    columns["s1_score"] = gather(binary, items.weights["s1"], candidates)
    columns["s1_rank"] = np.broadcast_to(np.arange(1, candidates.shape[1] + 1, dtype=np.float64), candidates.shape).copy()
    top = columns["s1_score"].max(axis=1, keepdims=True)
    columns["s1_ratio_to_top"] = np.divide(columns["s1_score"], top, out=np.zeros_like(columns["s1_score"]), where=top > 0)
    for field in FIELDS:
        columns[f"bm25_{field}"] = gather(binary, items.weights[field], candidates)
    columns["bm25_baseline_raw"] = gather(raw, items.weights["baseline"], candidates)
    columns["title_matched"] = gather(binary, items.title, candidates)
    title_unique = items.title_unique[candidates]
    columns["title_coverage"] = np.divide(columns["title_matched"], title_unique, out=np.zeros_like(title_unique), where=title_unique > 0)
    columns["title_idf_matched"] = gather(binary, items.title_idf, candidates)
    idf_total = items.title_idf_total[candidates]
    columns["title_idf_coverage"] = np.divide(columns["title_idf_matched"], idf_total, out=np.zeros_like(idf_total), where=idf_total > 0)
    columns["reviews_with_title_hit"] = sum((gather(review, items.title, candidates) > 0).astype(np.float64) for review in review_matrices(instances, vocabulary))
    columns["store_matched"] = gather(binary, items.store, candidates)
    store_unique = items.store_unique[candidates]
    columns["store_coverage"] = np.divide(columns["store_matched"], store_unique, out=np.zeros_like(store_unique), where=store_unique > 0)
    for field in FIELDS:
        columns[f"{field}_length"] = items.lengths[field][candidates]
    unique_terms = np.diff(binary.indptr).astype(np.float64)
    columns["query_unique_terms"] = np.broadcast_to(unique_terms[:, None], candidates.shape).copy()
    return np.stack([columns[name] for name in FEATURES], axis=2).astype(np.float32)


def labels_for(candidates, gold):
    return (np.asarray(candidates) == np.asarray(gold)[:, None]).astype(np.float32)


def rerank(scores, candidates):
    order = np.lexsort((np.broadcast_to(np.arange(candidates.shape[1]), candidates.shape), -scores), axis=1)
    return np.take_along_axis(candidates, order, axis=1)


def ranks_of(ordered, gold, missing):
    match = ordered == np.asarray(gold)[:, None]
    found = match.any(axis=1)
    return np.where(found, match.argmax(axis=1) + 1, missing)


def rank_summary(ranks, depth):
    ranks = np.asarray(ranks)
    result = {"n_queries": int(len(ranks))}
    for cutoff in (1, 5, 10, 20, 50, 100, depth):
        hits = int((ranks <= cutoff).sum())
        result[f"hits_at_{cutoff}"] = hits
        result[f"recall_at_{cutoff}"] = hits / len(ranks)
    result["mrr_at_10"] = float(np.where(ranks <= 10, 1.0 / ranks, 0.0).mean())
    return result


def train_ranker(lightgbm, config, ranker, train_x, train_y, valid_x, valid_y, feature_names=FEATURES):
    def dataset(x, y):
        keep = y.max(axis=1) > 0
        x, y = x[keep], y[keep]
        return lightgbm.Dataset(x.reshape(-1, x.shape[2]), label=y.reshape(-1), group=[x.shape[1]] * len(x), feature_name=list(feature_names), free_raw_data=False)

    params = {
        "objective": ranker["objective"], "metric": ranker["metric"], "eval_at": ranker["eval_at"], "learning_rate": ranker["learning_rate"],
        "seed": ranker["seed"], "deterministic": True, "force_row_wise": True, "num_threads": ranker["num_threads"], "verbosity": -1,
        **{key: value for key, value in config.items() if key != "id"},
    }
    train_set = dataset(train_x, train_y)
    valid_set = dataset(valid_x, valid_y)
    model = lightgbm.train(params, train_set, num_boost_round=ranker["max_rounds"], valid_sets=[valid_set], valid_names=["inner"],
                           callbacks=[lightgbm.early_stopping(ranker["early_stopping_rounds"], verbose=False)])
    return model


def predict(model, x):
    return model.predict(x.reshape(-1, x.shape[2]), num_iteration=model.best_iteration).reshape(x.shape[:2])


def gold_rank_buckets(ranks, depth):
    return {
        "1_10": int((ranks <= 10).sum()),
        "11_50": int(((ranks > 10) & (ranks <= 50)).sum()),
        "51_100": int(((ranks > 50) & (ranks <= 100)).sum()),
        f"101_{depth}": int(((ranks > 100) & (ranks <= depth)).sum()),
        "not_in_candidates": int((ranks > depth).sum()),
    }


def run(args):
    import lightgbm

    started = time.perf_counter()
    plan = load_plan(args.plan)
    dataset, split, training, validation = load_frozen(args.data_dir, args.baseline)
    stage1 = Path(plan["candidates"]["stage1_run"])
    if read_json(stage1 / "summary.json")["selected"] != setting_id(plan["lexical_setting"]):
        raise ValueError("Stage 1 run does not match the planned lexical setting")
    depth = plan["candidates"]["depth"]
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "status.json", {"state": "running"})
    try:
        write_json(output / "inputs.json", {
            "plan": plan, "plan_sha256": sha256_file(args.plan), "data": dataset.manifest(), "split_sha256": sha256_file(Path(args.baseline) / "split.json"),
            "stage1_candidates_sha256": {name: sha256_file(stage1 / f"candidates_top200_{name}.npy") for name in ("train", "validation", "test")},
            "source": source_fingerprint(), "environment": {**environment_snapshot(), "lightgbm": lightgbm.__version__}, "seeding": seed_everything(42),
        })
        counts = FieldCounts(dataset.catalog)
        positions = {item_id: index for index, item_id in enumerate(counts.item_ids)}
        items = ItemSide(counts, plan["lexical_setting"])
        sets = {"train": training, "validation": validation, "test": dataset.test}
        features, candidates = {}, {}
        for name, instances in sets.items():
            ids = read_json(stage1 / f"candidates_{name}_query_ids.json")
            if ids != [row["query_id"] for row in instances]:
                raise ValueError(f"Stage 1 {name} candidate order differs from the frozen split")
            candidates[name] = np.load(stage1 / f"candidates_top200_{name}.npy", allow_pickle=False)[:, :depth].astype(np.int64)
            features[name] = build_features(instances, candidates[name], items, counts.vocabulary)
            print(f"Features {name}: {features[name].shape}", flush=True)
        gold = {name: np.asarray([positions[row["item_id"]] for row in sets[name]]) for name in ("train", "validation")}
        labels = {name: labels_for(candidates[name], gold[name]) for name in gold}

        rng = np.random.default_rng(plan["inner_split"]["seed"])
        order = rng.permutation(len(training))
        holdout = np.sort(order[: plan["inner_split"]["holdout_queries"]])
        fit = np.sort(order[plan["inner_split"]["holdout_queries"] :])
        write_json(output / "inner_split.json", {"fit_query_ids": [training[i]["query_id"] for i in fit], "holdout_query_ids": [training[i]["query_id"] for i in holdout]})

        trials = []
        models = {}
        for config in plan["ranker"]["configurations"]:
            begin = time.perf_counter()
            model = train_ranker(lightgbm, config, plan["ranker"], features["train"][fit], labels["train"][fit], features["train"][holdout], labels["train"][holdout])
            ordered = rerank(predict(model, features["train"][holdout]), candidates["train"][holdout])
            metrics = rank_summary(ranks_of(ordered, gold["train"][holdout], depth + 1), depth)
            models[config["id"]] = model
            trials.append({"id": config["id"], "best_iteration": int(model.best_iteration), "inner_holdout": metrics, "seconds": round(time.perf_counter() - begin, 1)})
            print(f"Trial {config['id']}: inner hits@10={metrics['hits_at_10']}/{len(holdout)} rounds={model.best_iteration}", flush=True)
        stage1_inner = rank_summary(ranks_of(candidates["train"][holdout], gold["train"][holdout], depth + 1), depth)
        chosen = sorted(range(len(trials)), key=lambda i: (-trials[i]["inner_holdout"]["hits_at_10"], -trials[i]["inner_holdout"]["hits_at_100"], i))[0]
        selected = trials[chosen]["id"]
        model = models[selected]
        model.save_model(str(output / "ranker.txt"), num_iteration=model.best_iteration)
        importance = dict(zip(FEATURES, (float(value) for value in model.feature_importance(importance_type="gain", iteration=model.best_iteration))))
        write_json(output / "selection.json", {"rule": plan["selection"], "selected": selected, "trials": trials, "stage1_order_inner_holdout": stage1_inner, "gain_importance": importance})
        print(f"Selected {selected}", flush=True)

        dev_ordered = rerank(predict(model, features["validation"]), candidates["validation"])
        rerank_ranks = ranks_of(dev_ordered, gold["validation"], depth + 1)
        stage1_ranks = ranks_of(candidates["validation"], gold["validation"], depth + 1)
        dev = {"stage1_order": rank_summary(stage1_ranks, depth), "reranked": rank_summary(rerank_ranks, depth)}
        if dev["stage1_order"]["hits_at_10"] != read_json(stage1 / "summary.json")["dev_metrics"]["S1_selected"]["hits_at_10"]:
            raise ValueError("Stage 1 candidate order does not reproduce the Stage 1 DEV result")
        comparison = paired_bootstrap(rerank_ranks <= 10, stage1_ranks <= 10, plan["bootstrap"]["resamples"], plan["bootstrap"]["seed"])
        write_json(output / "dev_evaluation.json", {"role": plan["dev_evaluation"]["role"], "results": dev, "paired_bootstrap_vs_stage1": comparison,
                                                   "gold_rank": {"stage1_order": gold_rank_buckets(stage1_ranks, depth), "reranked": gold_rank_buckets(rerank_ranks, depth)}})
        catalog_by_id = {item["item_id"]: item for item in dataset.catalog}
        metadata_lengths = {item_id: int(sum(counts.lengths[field][index] for field in FIELDS)) for index, item_id in enumerate(counts.item_ids)}
        slices = error_slices(validation, catalog_by_id, metadata_lengths, {"stage1_order": stage1_ranks, "reranked": rerank_ranks})
        slices["gold_rank"] = {"note": "rank depth+1 means the gold product is outside the Stage 1 candidates", **{role: gold_rank_buckets(r, depth) for role, r in (("stage1_order", stage1_ranks), ("reranked", rerank_ranks))}}
        write_json(output / "error_slices.json", slices)
        np.savez(output / "dev_ranks.npz", query_ids=np.asarray([row["query_id"] for row in validation]), stage1_order=stage1_ranks, reranked=rerank_ranks)

        for name in ("validation", "test"):
            ordered = dev_ordered if name == "validation" else rerank(predict(model, features["test"]), candidates["test"])
            write_predictions(output / f"{name}_predictions.csv", [row["query_id"] for row in sets[name]], [[counts.item_ids[i] for i in row[:10]] for row in ordered], counts.item_ids)
        _, _, rows = read_predictions(output / "validation_predictions.csv")
        csv_metrics = evaluate_retrieval(rows, [row["item_id"] for row in validation])
        if csv_metrics["hits_at_10"] != dev["reranked"]["hits_at_10"]:
            raise ValueError("Validation CSV does not reproduce the rank-based result")
        artifacts = {name: sha256_file(output / name) for name in ("ranker.txt", "validation_predictions.csv", "test_predictions.csv", "dev_ranks.npz")}
        summary = {
            "state": "complete", "stage": plan["stage"], "plan_sha256": sha256_file(args.plan), "selected": selected, "features": list(FEATURES),
            "dev": dev, "dev_comparison": comparison, "validation_csv_metrics": csv_metrics, "artifact_sha256": artifacts,
            "elapsed_seconds": round(time.perf_counter() - started, 1), "kaggle_submitted": False, "runtime_llm_api_calls": 0,
        }
        write_json(output / "summary.json", summary)
        write_json(output / "status.json", {"state": "complete"})
        print(f"Complete in {summary['elapsed_seconds']} s: DEV hits@10 {dev['stage1_order']['hits_at_10']} -> {dev['reranked']['hits_at_10']}", flush=True)
    except Exception as error:
        write_json(output / "status.json", {"state": "failed", "error_type": type(error).__name__})
        raise


def main():
    parser = argparse.ArgumentParser(prog="reviewmatch.lexical_rerank")
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
