import csv
import os
from pathlib import Path
import tempfile


def _validate_rows(query_ids, ranked_item_ids, catalog_ids, top_k):
    if not isinstance(top_k, int) or isinstance(top_k, bool) or top_k < 1:
        raise ValueError("top_k must be a positive integer")
    if len(query_ids) != len(ranked_item_ids) or not len(query_ids):
        raise ValueError("Prediction row count does not match queries")
    if len(set(query_ids)) != len(query_ids) or any(not isinstance(qid, str) or not qid for qid in query_ids):
        raise ValueError("Invalid or duplicate query IDs")
    catalog = set(catalog_ids)
    for row in ranked_item_ids:
        if len(row) != top_k or len(set(row)) != top_k:
            raise ValueError("Candidate IDs must have the required count and be distinct")
        if any(item_id not in catalog for item_id in row):
            raise ValueError("Prediction contains an ID outside the catalog")


def write_predictions(path, query_ids, ranked_item_ids, catalog_ids, top_k=10):
    path = Path(path)
    if path.exists():
        raise FileExistsError("Prediction output already exists; use a fresh run directory")
    _validate_rows(query_ids, ranked_item_ids, catalog_ids, top_k)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = None
    try:
        with tempfile.NamedTemporaryFile("w", newline="", encoding="utf-8", dir=path.parent, delete=False) as stream:
            temporary_path = Path(stream.name)
            writer = csv.writer(stream, lineterminator="\n")
            writer.writerow(["query_id"] + [f"item_id_{rank}" for rank in range(1, top_k + 1)])
            writer.writerows([query_id, *row] for query_id, row in zip(query_ids, ranked_item_ids))
        os.replace(temporary_path, path)
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)
    return validate_prediction_file(path, query_ids, catalog_ids, top_k=top_k)


def read_predictions(path):
    with Path(path).open("r", newline="", encoding="utf-8") as stream:
        rows = list(csv.reader(stream))
    if not rows:
        raise ValueError("Prediction file is empty")
    return rows[0], [row[0] if row else "" for row in rows[1:]], [row[1:] for row in rows[1:]]


def validate_prediction_file(path, expected_query_ids, catalog_ids, top_k=10):
    header, query_ids, ranked_item_ids = read_predictions(path)
    expected_header = ["query_id"] + [f"item_id_{rank}" for rank in range(1, top_k + 1)]
    if header != expected_header:
        raise ValueError("Prediction CSV header does not match required columns")
    if query_ids != list(expected_query_ids):
        raise ValueError("Prediction query IDs/order do not match the expected queries")
    _validate_rows(query_ids, ranked_item_ids, catalog_ids, top_k)
    return {"valid": True, "n_queries": len(query_ids), "top_k": top_k, "columns": len(header)}
