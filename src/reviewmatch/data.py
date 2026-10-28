from dataclasses import dataclass
import hashlib
import json
from pathlib import Path


DATA_FILES = ("catalog.json", "train_gold.json", "test_queries.json", "category_taxonomy.txt")


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _unique_ids(records, key, label):
    values = [record.get(key) for record in records]
    if any(not isinstance(value, str) or not value.strip() for value in values):
        raise ValueError(f"{label}: missing or invalid {key}")
    if len(values) != len(set(values)):
        raise ValueError(f"{label}: duplicate {key}")
    return set(values)


@dataclass
class Dataset:
    catalog: list
    train: list
    test: list
    taxonomy: list
    source_dir: Path

    def validate(self, expected_counts=True):
        if not all(isinstance(rows, list) and rows for rows in (self.catalog, self.train, self.test, self.taxonomy)):
            raise ValueError("Data files must contain nonempty lists")
        if not all(isinstance(row, dict) for row in self.catalog + self.train + self.test):
            raise ValueError("Data records must be objects")
        catalog_ids = _unique_ids(self.catalog, "item_id", "catalog")
        train_ids = _unique_ids(self.train, "query_id", "train")
        test_ids = _unique_ids(self.test, "query_id", "test")
        if train_ids & test_ids:
            raise ValueError("Train and test query IDs overlap")
        if any(not isinstance(value, str) or not value.strip() for value in self.taxonomy):
            raise ValueError("Invalid taxonomy paths")
        if len(set(self.taxonomy)) != len(self.taxonomy):
            raise ValueError("Duplicate taxonomy paths")
        for item in self.catalog:
            for field in ("title", "store", "features", "description"):
                value = item.get(field)
                if value is not None and not isinstance(value, str):
                    raise ValueError(f"Catalog field {field} must be text or null")
        taxonomy = set(self.taxonomy)
        item_categories = {}
        for label, records in (("train", self.train), ("test", self.test)):
            for record in records:
                reviews = record.get("reviews")
                if not isinstance(reviews, list) or len(reviews) != 5:
                    raise ValueError(f"{label}: each query must have five reviews")
                if any(not isinstance(review, dict) or not isinstance(review.get("text"), str) for review in reviews):
                    raise ValueError(f"{label}: review text must be a string")
                if label == "train":
                    item_id = record.get("item_id")
                    category = record.get("category_path")
                    if item_id not in catalog_ids:
                        raise ValueError("Training item ID is missing from catalog")
                    if category not in taxonomy:
                        raise ValueError("Training category is missing from taxonomy")
                    if item_id in item_categories and item_categories[item_id] != category:
                        raise ValueError("A training item has conflicting categories")
                    item_categories[item_id] = category
                elif "item_id" in record or "category_path" in record:
                    raise ValueError("Test queries must not contain target labels")
        counts = (len(self.catalog), len(self.train), len(self.test), len(self.taxonomy))
        if expected_counts and counts != (50000, 20000, 19858, 500):
            raise ValueError("Dataset counts do not match the official release")
        return {"catalog": counts[0], "train": counts[1], "test": counts[2], "taxonomy": counts[3]}

    def manifest(self):
        return {
            "files": {
                name: {"sha256": sha256_file(self.source_dir / name), "bytes": (self.source_dir / name).stat().st_size}
                for name in DATA_FILES
            },
            "counts": {"catalog": len(self.catalog), "train": len(self.train), "test": len(self.test), "taxonomy": len(self.taxonomy)},
            "empty_metadata_fields": {
                field: sum(not item.get(field) for item in self.catalog)
                for field in ("title", "store", "features", "description")
            },
        }


def load_dataset(path, expected_counts=True):
    source_dir = Path(path).resolve()
    if not all((source_dir / name).is_file() for name in DATA_FILES):
        raise ValueError("The data directory must contain all four release data files")
    try:
        contents = [json.loads((source_dir / name).read_text(encoding="utf-8")) for name in DATA_FILES[:3]]
        taxonomy = (source_dir / DATA_FILES[3]).read_text(encoding="utf-8").splitlines()
    except (json.JSONDecodeError, UnicodeError):
        raise ValueError("A data file is not valid UTF-8 JSON/text") from None
    dataset = Dataset(*contents, taxonomy, source_dir)
    dataset.validate(expected_counts=expected_counts)
    return dataset
