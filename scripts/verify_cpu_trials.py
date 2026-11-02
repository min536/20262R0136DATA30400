import argparse
from pathlib import Path
import time

import numpy as np

from reviewmatch.artifacts import read_json, write_json
from reviewmatch.bm25 import BM25Index
from reviewmatch.data import sha256_file
from reviewmatch.preparation import load_frozen
from reviewmatch.predictions import write_predictions
from reviewmatch.text import combine_metadata, combine_reviews


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--preparation", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    dataset, split, training, validation = load_frozen(args.data_dir, args.baseline)
    args.output.mkdir(parents=True, exist_ok=False)
    catalog_ids = [row["item_id"] for row in dataset.catalog]
    expected = read_json(args.preparation / "cpu_trials.json")["trials"]
    verified = []
    for trial in expected:
        start = time.perf_counter()
        index = BM25Index(trial["k1"], trial["b"]).fit([combine_metadata(row) for row in dataset.catalog], catalog_ids)
        arrays = []
        for offset in range(0, len(validation), 32):
            arrays.append(index.search([combine_reviews(row) for row in validation[offset:offset + 32]], 10, 32)[0])
        arrays = np.concatenate(arrays)
        rows = [[catalog_ids[i] for i in values] for values in arrays]
        hits = sum(record["item_id"] in values for record, values in zip(validation, rows))
        recall = hits / len(validation)
        if recall != trial["metrics"]["recall_at_10"]:
            raise ValueError("Repeated CPU trial does not match original score")
        path = args.output / f"k1_{trial['k1']}_b_{trial['b']}.csv"
        write_predictions(path, [row["query_id"] for row in validation], rows, catalog_ids)
        verified.append({"k1": trial["k1"], "b": trial["b"], "queries": len(validation), "hits": hits, "recall_at_10": recall, "prediction_sha256": sha256_file(path), "seconds": time.perf_counter() - start})
    write_json(args.output / "verification.json", {"valid": True, "trials": verified, "data": dataset.manifest(), "split_sha256": sha256_file(args.baseline / "split.json"), "role": "reused_selection_dev"})
    print("CPU trials independently recomputed and saved:", len(verified), flush=True)


if __name__ == "__main__":
    main()
