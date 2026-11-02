import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import time

import numpy as np

from .artifacts import read_json, write_json
from .bm25 import BM25Index
from .cli import _ordered_validation
from .data import load_dataset, sha256_file
from .metrics import evaluate_retrieval
from .predictions import read_predictions
from .text import combine_metadata, combine_reviews, tokenize


def digest_object(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def quantiles(values):
    values = np.asarray(values)
    return {str(q): float(np.quantile(values, q)) for q in (0, 0.25, 0.5, 0.75, 0.9, 0.95, 0.99, 1)}


def load_frozen(data_dir, baseline):
    dataset = load_dataset(data_dir)
    manifest = read_json(Path(baseline) / "manifest.json")
    if dataset.manifest() != manifest["dataset"]:
        raise ValueError("Current data differs from frozen baseline data")
    split = read_json(Path(baseline) / "split.json")
    validation = _ordered_validation(dataset, split)
    training_ids = set(split["train_query_ids"])
    training = [row for row in dataset.train if row["query_id"] in training_ids]
    return dataset, split, training, validation


def audit(dataset, split, baseline, output):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    val_ids = set(split["validation_query_ids"])
    train_ids = set(split["train_query_ids"])
    review_groups = defaultdict(set)
    lengths = defaultdict(list)
    duplicate_within = 0
    empty = 0
    rows_by_id = {}
    for role, instances in (("labeled", dataset.train), ("test", dataset.test)):
        for row in instances:
            subset = "validation" if row["query_id"] in val_ids else "train" if row["query_id"] in train_ids else "test"
            hashes = []
            total = 0
            for review in row["reviews"]:
                tokens = tokenize(review["text"])
                count = len(tokens)
                total += count
                lengths[f"{subset}_review"].append(count)
                empty += int(not tokens)
                digest = hashlib.sha256(" ".join(tokens).encode()).hexdigest()
                hashes.append(digest)
                if tokens:
                    review_groups[digest].add((subset, row["query_id"]))
            duplicate_within += int(len(set(hashes)) < 5)
            lengths[f"{subset}_group"].append(total)
            rows_by_id[row["query_id"]] = (row, total)
    metadata_hashes = Counter()
    for item in dataset.catalog:
        tokens = tokenize(combine_metadata(item))
        lengths["catalog"].append(len(tokens))
        metadata_hashes[hashlib.sha256(" ".join(tokens).encode()).hexdigest()] += 1
    overlap = Counter()
    for groups in review_groups.values():
        roles = {role for role, _ in groups}
        for left, right in (("train", "validation"), ("train", "test"), ("validation", "test")):
            overlap[f"{left}_{right}"] += int(left in roles and right in roles)
    _, prediction_ids, predictions = read_predictions(Path(baseline) / "validation_predictions.csv")
    gold = [rows_by_id[qid][0]["item_id"] for qid in prediction_ids]
    shuffled = np.random.default_rng(42).permutation(len(predictions))
    controls = {
        "normal": evaluate_retrieval(predictions, gold),
        "shuffled_query_prediction_assignment": evaluate_retrieval([predictions[i] for i in shuffled], gold),
        "interpretation": "Association control only; not evidence of semantic grounding or an independent holdout",
    }
    slices = defaultdict(lambda: {"n": 0, "hits": 0})
    for qid, candidates, target in zip(prediction_ids, predictions, gold):
        row, count = rows_by_id[qid]
        bucket = "0_127" if count < 128 else "128_255" if count < 256 else "256_511" if count < 512 else "512_plus"
        for key in ("length:" + bucket, "category:" + row["category_path"]):
            slices[key]["n"] += 1
            slices[key]["hits"] += int(target in candidates)
    result = {
        "data": dataset.manifest(),
        "all_queries_scanned": len(dataset.train) + len(dataset.test),
        "review_token_count_definition": "baseline word tokenizer, not BERT WordPiece",
        "length_quantiles": {key: quantiles(value) for key, value in lengths.items()},
        "empty_review_count": empty,
        "groups_with_repeated_normalized_reviews": duplicate_within,
        "exact_normalized_review_hash_overlap": dict(overlap),
        "duplicate_metadata_groups": sum(count > 1 for count in metadata_hashes.values()),
        "duplicate_metadata_products": sum(count for count in metadata_hashes.values() if count > 1),
        "limits": "Repeated reviews/metadata can be legitimate; no rows are removed. Test product overlap is unknown without hidden labels.",
    }
    write_json(output / "data_profile.json", result)
    write_json(output / "controls.json", controls)
    write_json(output / "error_slices.json", {key: {**value, "recall_at_10": value["hits"] / value["n"]} for key, value in slices.items()})
    return result


def bm25_candidates(dataset, instances, index, destination, top_k=100, binary=False):
    destination = Path(destination)
    if destination.exists():
        raise FileExistsError("Candidate destination exists")
    indices = np.empty((len(instances), top_k), dtype=np.int32)
    for start in range(0, len(instances), 32):
        queries = [combine_reviews(row) for row in instances[start:start + 32]]
        if binary:
            queries = [" ".join(dict.fromkeys(tokenize(query))) for query in queries]
        indices[start:start + len(queries)] = index.search(queries, top_k=top_k, batch_size=32)[0]
    np.save(destination, indices, allow_pickle=False)
    return indices


def prepare(args):
    dataset, split, training, validation = load_frozen(args.data_dir, args.baseline)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "data_manifest.json", dataset.manifest())
    write_json(output / "split.json", split)
    audit(dataset, split, args.baseline, output / "audit")
    all_queries = dataset.train + dataset.test
    write_json(output / "query_ids.json", [row["query_id"] for row in all_queries])
    write_json(output / "catalog_ids.json", [row["item_id"] for row in dataset.catalog])
    write_json(output / "validation_gold.json", {row["query_id"]: row["item_id"] for row in validation})
    index = BM25Index.load(Path(args.baseline) / "index")
    candidates = bm25_candidates(dataset, all_queries, index, output / "bm25_top100.npy", min(100, len(dataset.catalog)))
    query_positions = {row["query_id"]: i for i, row in enumerate(all_queries)}
    item_positions = {row["item_id"]: i for i, row in enumerate(dataset.catalog)}
    training_pairs = []
    for row in training:
        query = query_positions[row["query_id"]]
        positive = item_positions[row["item_id"]]
        negative = next(int(value) for value in candidates[query] if value != positive)
        training_pairs.append((query, positive, negative))
    np.save(output / "train_pairs.npy", np.asarray(training_pairs, dtype=np.int32), allow_pickle=False)
    positions = [query_positions[row["query_id"]] for row in validation]
    gold = [row["item_id"] for row in validation]
    catalog_ids = [row["item_id"] for row in dataset.catalog]
    top100_recall = np.mean([item_positions[row["item_id"]] in candidates[query_positions[row["query_id"]]] for row in validation])
    trials = []
    for k1, b in ((1.2, 0.75), (1.8, 0.75), (1.2, 0.25), (1.8, 0.25)):
        start = time.perf_counter()
        if (k1, b) == (1.2, 0.75):
            rows = candidates[positions, :10]
        else:
            trial = BM25Index(k1, b).fit([combine_metadata(item) for item in dataset.catalog], catalog_ids)
            rows = np.concatenate([trial.search([combine_reviews(row) for row in validation[s:s + 32]], 10, 32)[0] for s in range(0, len(validation), 32)])
        metrics = evaluate_retrieval([[catalog_ids[i] for i in row] for row in rows], gold)
        np.save(output / f"cpu_trial_{k1}_{b}.npy", rows, allow_pickle=False)
        trials.append({"k1": k1, "b": b, "metrics": metrics, "seconds": time.perf_counter() - start})
    write_json(output / "cpu_trials.json", {"trials": trials, "role": "reused_selection_dev", "baseline_candidate_recall_at_100": float(top100_recall), "note": "Exploratory DEV tuning; no claim of independent confirmation or official score"})
    checksums = {path.name: sha256_file(path) for path in output.iterdir() if path.is_file()}
    write_json(output / "preparation_manifest.json", {"complete": True, "data": dataset.manifest(), "artifact_sha256": checksums, "train_pairs": len(training_pairs), "all_queries": len(all_queries), "candidate_k": candidates.shape[1]})
    print(json.dumps({"complete": True, "train_pairs": len(training_pairs), "candidate_recall_at_100": float(top100_recall), "cpu_trial_recall_at_10": [row["metrics"]["recall_at_10"] for row in trials]}), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    prepare(parser.parse_args())


if __name__ == "__main__":
    main()
