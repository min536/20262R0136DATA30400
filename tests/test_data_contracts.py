import csv
import json
import tempfile
import unittest
from pathlib import Path

from reviewmatch.data import load_dataset
from reviewmatch.metrics import evaluate_retrieval
from reviewmatch.predictions import validate_prediction_file, write_predictions
from reviewmatch.split import make_split


def review(text):
    return {"text": text, "rating": 4.0, "helpful_vote": 0, "verified_purchase": True, "timestamp": 1}


def dataset_fixture():
    catalog = [{"item_id": f"item-{number:02}", "title": f"synthetic object {number}", "store": "", "features": "", "description": ""} for number in range(20)]
    train = [{"query_id": f"train-{number:02}", "item_id": f"item-{number:02}", "reviews": [review(f"synthetic training token {part}") for part in range(5)], "category_path": "Home > A" if number < 10 else "Home > B"} for number in range(20)]
    test = [{"query_id": f"test-{number:02}", "reviews": [review(f"synthetic test token {part}") for part in range(5)]} for number in range(3)]
    return {"catalog.json": catalog, "train_gold.json": train, "test_queries.json": test, "category_taxonomy.txt": ["Home > A", "Home > B"]}


def write_fixture(path, contents):
    for name, data in contents.items():
        if name.endswith(".json"):
            (path / name).write_text(json.dumps(data), encoding="utf-8")
        else:
            (path / name).write_text("\n".join(data) + "\n", encoding="utf-8")


class DatasetTests(unittest.TestCase):
    def test_valid_fixture_loads_without_official_count_assertion(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            write_fixture(path, dataset_fixture())
            data = load_dataset(path, expected_counts=False)
            data.validate(expected_counts=False)
            self.assertEqual(len(data.catalog), 20)
            self.assertEqual(len(data.train), 20)
            self.assertEqual(len(data.test), 3)
            self.assertEqual(len(data.taxonomy), 2)
            manifest = json.dumps(data.manifest())
            self.assertNotIn("synthetic training token", manifest)
            self.assertNotIn("synthetic test token", manifest)

    def test_official_counts_reject_small_fixture(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            write_fixture(path, dataset_fixture())
            with self.assertRaises(ValueError):
                load_dataset(path)

    def assert_invalid_fixture(self, mutate):
        fixture = dataset_fixture()
        mutate(fixture)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            write_fixture(path, fixture)
            with self.assertRaises(ValueError):
                load_dataset(path, expected_counts=False)

    def test_duplicate_catalog_id_rejected(self):
        self.assert_invalid_fixture(lambda data: data["catalog.json"][1].update(item_id="item-00"))

    def test_missing_gold_item_rejected(self):
        self.assert_invalid_fixture(lambda data: data["train_gold.json"][0].update(item_id="unknown-item"))

    def test_bad_review_count_rejected(self):
        self.assert_invalid_fixture(lambda data: data["test_queries.json"][0]["reviews"].pop())

    def test_unknown_category_rejected(self):
        self.assert_invalid_fixture(lambda data: data["train_gold.json"][0].update(category_path="Home > Unknown"))

    def test_overlapping_query_id_rejected(self):
        self.assert_invalid_fixture(lambda data: data["test_queries.json"][0].update(query_id="train-00"))

    def test_duplicate_query_id_rejected(self):
        self.assert_invalid_fixture(lambda data: data["train_gold.json"][1].update(query_id="train-00"))


class SplitTests(unittest.TestCase):
    def setUp(self):
        self.train = dataset_fixture()["train_gold.json"]

    def test_split_is_disjoint_complete_and_category_stratified(self):
        split = make_split(self.train, seed=42, validation_fraction=0.2)
        training = set(split["train_query_ids"])
        validation = set(split["validation_query_ids"])
        self.assertFalse(training & validation)
        self.assertEqual(training | validation, {row["query_id"] for row in self.train})
        self.assertEqual(len(validation), 4)
        self.assertEqual(sum(row["query_id"] in validation for row in self.train[:10]), 2)
        self.assertEqual(sum(row["query_id"] in validation for row in self.train[10:]), 2)
        self.assertEqual(split["seed"], 42)
        self.assertAlmostEqual(split["validation_fraction"], 0.2)
        self.assertTrue(split["method"])

    def test_split_seed_is_reproducible_and_changes_holdout(self):
        first = make_split(self.train, seed=42, validation_fraction=0.2)
        repeated = make_split(self.train, seed=42, validation_fraction=0.2)
        different = make_split(self.train, seed=43, validation_fraction=0.2)
        self.assertEqual(first["train_query_ids"], repeated["train_query_ids"])
        self.assertEqual(first["validation_query_ids"], repeated["validation_query_ids"])
        self.assertNotEqual(first["validation_query_ids"], different["validation_query_ids"])

    def test_multiple_queries_for_same_item_stay_in_one_split(self):
        extended = self.train + [{**row, "query_id": row["query_id"] + "-second"} for row in self.train]
        split = make_split(extended, seed=42, validation_fraction=0.2)
        training_queries = set(split["train_query_ids"])
        validation_queries = set(split["validation_query_ids"])
        training_items = {row["item_id"] for row in extended if row["query_id"] in training_queries}
        validation_items = {row["item_id"] for row in extended if row["query_id"] in validation_queries}
        self.assertFalse(training_items & validation_items)
        self.assertEqual(len(validation_queries), 8)

    def test_input_order_does_not_change_split(self):
        first = make_split(self.train, seed=42, validation_fraction=0.2)
        reverse = make_split(list(reversed(self.train)), seed=42, validation_fraction=0.2)
        self.assertEqual(first, reverse)

    def test_invalid_split_fraction_rejected(self):
        for fraction in [-0.1, 0.0, 1.0, 1.1, float("nan")]:
            with self.subTest(fraction=fraction):
                with self.assertRaises(ValueError):
                    make_split(self.train, validation_fraction=fraction)


class MetricTests(unittest.TestCase):
    def test_metrics_from_known_rank_positions(self):
        candidates = [[f"item-{number:02}" for number in range(10)] for _ in range(4)]
        gold = ["item-00", "item-04", "item-09", "missing-item"]
        metrics = evaluate_retrieval(candidates, gold)
        self.assertEqual(metrics["n_queries"], 4)
        self.assertEqual(metrics["hits_at_10"], 3)
        self.assertAlmostEqual(metrics["recall_at_1"], 0.25)
        self.assertAlmostEqual(metrics["recall_at_5"], 0.5)
        self.assertAlmostEqual(metrics["recall_at_10"], 0.75)
        self.assertAlmostEqual(metrics["mrr_at_10"], (1.0 + 0.2 + 0.1) / 4.0)

    def test_mismatched_lengths_rejected(self):
        with self.assertRaises(ValueError):
            evaluate_retrieval([["a"]], ["a", "b"])


class PredictionTests(unittest.TestCase):
    def setUp(self):
        self.catalog_ids = [f"item-{number:02}" for number in range(20)]
        self.query_ids = ["test-00", "test-01"]
        self.ranked = [self.catalog_ids[:10], list(reversed(self.catalog_ids[10:]))]

    def test_csv_roundtrip_preserves_header_order_and_rows(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "predictions.csv"
            write_predictions(path, self.query_ids, self.ranked, self.catalog_ids)
            validate_prediction_file(path, self.query_ids, self.catalog_ids)
            with path.open(encoding="utf-8", newline="") as stream:
                rows = list(csv.reader(stream))
            self.assertEqual(rows[0], ["query_id"] + [f"item_id_{rank}" for rank in range(1, 11)])
            self.assertEqual(len(rows), 3)
            self.assertEqual(rows[1], [self.query_ids[0]] + self.ranked[0])
            self.assertEqual(rows[2], [self.query_ids[1]] + self.ranked[1])

    def test_reordered_rows_are_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "predictions.csv"
            write_predictions(path, self.query_ids, self.ranked, self.catalog_ids)
            lines = path.read_text(encoding="utf-8").splitlines()
            path.write_text("\n".join([lines[0], lines[2], lines[1]]) + "\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                validate_prediction_file(path, self.query_ids, self.catalog_ids)

    def test_duplicate_product_id_rejected(self):
        invalid = [self.ranked[0][:9] + [self.ranked[0][0]], self.ranked[1]]
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(ValueError):
                write_predictions(Path(directory) / "predictions.csv", self.query_ids, invalid, self.catalog_ids)

    def test_unknown_product_id_rejected(self):
        invalid = [self.ranked[0][:9] + ["unknown-item"], self.ranked[1]]
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(ValueError):
                write_predictions(Path(directory) / "predictions.csv", self.query_ids, invalid, self.catalog_ids)

    def test_missing_rows_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(ValueError):
                write_predictions(Path(directory) / "predictions.csv", self.query_ids, self.ranked[:1], self.catalog_ids)


if __name__ == "__main__":
    unittest.main()
