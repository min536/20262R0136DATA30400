import math
import tempfile
import unittest
from pathlib import Path

import numpy as np

from reviewmatch.bm25 import BM25Index
from reviewmatch.field_bm25 import FIELDS, FieldCounts, query_matrix, rank_metrics, rank_queries, validate_setting
from reviewmatch.lexical_trials import BASELINE, DEV_ROLES, load_plan, paired_bootstrap, phase1_settings, phase2_settings, setting_id
from reviewmatch.artifacts import PROJECT_ROOT
from reviewmatch.text import combine_metadata, tokenize


CATALOG = [
    {"item_id": "synthetic-c", "title": "zebra mug", "store": "teal", "features": "large handle mug", "description": "dish safe zebra"},
    {"item_id": "synthetic-a", "title": "plate", "store": "teal", "features": "", "description": None},
    {"item_id": "synthetic-b", "title": "zebra plate set", "store": "north", "features": "four plates", "description": "plate plate plate"},
    {"item_id": "synthetic-d", "title": "saucer", "store": "", "features": "small", "description": "mug saucer"},
]


def instance(*texts):
    return {"reviews": [{"text": text} for text in texts]}


def setting(**changes):
    value = {"normalization": "joint", "field_weights": {field: 1.0 for field in FIELDS}, "k1": 1.2, "b": 0.75, "query_mode": "raw"}
    value.update(changes)
    return validate_setting(value)


class FieldBM25Tests(unittest.TestCase):
    def test_unit_joint_weights_equal_frozen_bm25_index(self):
        counts = FieldCounts(CATALOG)
        frozen = BM25Index().fit([combine_metadata(item) for item in CATALOG], [item["item_id"] for item in CATALOG])
        own = counts.weights(setting())
        self.assertEqual(list(counts.vocabulary), list(frozen.vocabulary))
        self.assertEqual(own.shape, frozen.weights.shape)
        self.assertEqual((own != frozen.weights).nnz, 0)

    def test_field_normalization_matches_scalar_formula(self):
        weights = {"title": 3.0, "store": 0.0, "features": 1.0, "description": 0.5}
        value = setting(normalization="field", field_weights=weights, k1=1.8, b=0.6)
        counts = FieldCounts(CATALOG)
        scores = (query_matrix([instance("zebra mug", "", "", "", "")], counts.vocabulary, "raw") @ counts.weights(value)).toarray()[0]
        tokens = {field: [tokenize(item.get(field) or "") for item in CATALOG] for field in FIELDS}
        averages = {field: sum(map(len, tokens[field])) / len(CATALOG) for field in FIELDS}
        active = [field for field in FIELDS if weights[field] > 0]
        for row in range(len(CATALOG)):
            expected = 0.0
            for term in ("zebra", "mug"):
                pseudo = 0.0
                for field in active:
                    length = len(tokens[field][row])
                    if length:
                        pseudo += weights[field] * tokens[field][row].count(term) / (1 - 0.6 + 0.6 * length / averages[field])
                df = sum(any(term in tokens[field][other] for field in active) for other in range(len(CATALOG)))
                idf = math.log(1 + (len(CATALOG) - df + 0.5) / (df + 0.5))
                expected += idf * pseudo * 2.8 / (pseudo + 1.8) if pseudo else 0.0
            self.assertAlmostEqual(scores[row], expected, places=9)

    def test_zero_weight_field_matches_removed_field(self):
        dropped = [{**item, "store": ""} for item in CATALOG]
        weights = {"title": 2.0, "store": 0.0, "features": 1.0, "description": 1.0}
        query = query_matrix([instance("teal zebra", "plate", "", "", "")], FieldCounts(CATALOG).vocabulary, "raw")
        with_zero = (query @ FieldCounts(CATALOG).weights(setting(field_weights=weights))).toarray()
        counts = FieldCounts(dropped)
        positions = [counts.vocabulary[term] for term in ("zebra", "plate")]
        terms = [FieldCounts(CATALOG).vocabulary[term] for term in ("zebra", "plate")]
        removed = counts.weights(setting(field_weights={**weights, "store": 1.0}))
        for own, other in zip(terms, positions):
            np.testing.assert_allclose(FieldCounts(CATALOG).weights(setting(field_weights=weights))[own].toarray(), removed[other].toarray())
        self.assertTrue(np.all(np.isfinite(with_zero)))

    def test_query_modes(self):
        counts = FieldCounts(CATALOG)
        query = instance("zebra zebra mug", "zebra", "plate", "", "zebra mug")
        raw = query_matrix([query], counts.vocabulary, "raw").toarray()[0]
        presence = query_matrix([query], counts.vocabulary, "presence").toarray()[0]
        binary = query_matrix([query], counts.vocabulary, "binary").toarray()[0]
        zebra, mug, plate = (counts.vocabulary[term] for term in ("zebra", "mug", "plate"))
        self.assertEqual((raw[zebra], raw[mug], raw[plate]), (4.0, 2.0, 1.0))
        self.assertEqual((presence[zebra], presence[mug], presence[plate]), (3.0, 2.0, 1.0))
        self.assertEqual((binary[zebra], binary[mug], binary[plate]), (1.0, 1.0, 1.0))

    def test_ranks_and_tops_follow_frozen_search_order(self):
        catalog = [{"item_id": f"item-{n:02}", "title": "mug" if n % 3 else "mug plate", "store": "", "features": "", "description": ""} for n in range(12, 0, -1)]
        counts = FieldCounts(catalog)
        frozen = BM25Index().fit([combine_metadata(item) for item in catalog], [item["item_id"] for item in catalog])
        queries = [instance("mug", "", "", "", ""), instance("plate mug", "", "", "", ""), instance("unknown", "", "", "", "")]
        matrix = query_matrix(queries, counts.vocabulary, "raw")
        expected, _ = frozen.search([" ".join(review["text"] for review in query["reviews"]) for query in queries], top_k=12)
        for gold in range(12):
            ranks, tops = rank_queries(matrix, counts.weights(setting()), counts.tie_rank, [gold] * 3, top_k=12, batch_size=2)
            for row in range(3):
                self.assertEqual(tops[row].tolist(), expected[row].tolist())
                self.assertEqual(int(ranks[row]), expected[row].tolist().index(gold) + 1)

    def test_rank_metrics(self):
        metrics = rank_metrics([1, 3, 11, 150, 2000])
        self.assertEqual(metrics["hits_at_10"], 2)
        self.assertEqual(metrics["hits_at_100"], 3)
        self.assertEqual(metrics["hits_at_200"], 4)
        self.assertAlmostEqual(metrics["mrr_at_10"], (1 + 1 / 3) / 5)

    def test_save_and_load_preserve_weights(self):
        counts = FieldCounts(CATALOG)
        with tempfile.TemporaryDirectory() as directory:
            counts.save(Path(directory) / "catalog")
            loaded = FieldCounts.load(Path(directory) / "catalog")
        value = setting(normalization="field", field_weights={"title": 2.0, "store": 1.0, "features": 1.0, "description": 0.5})
        self.assertEqual((counts.weights(value) != loaded.weights(value)).nnz, 0)
        self.assertEqual(loaded.tie_rank.tolist(), counts.tie_rank.tolist())

    def test_invalid_settings_rejected(self):
        bad = [
            {"normalization": "other"},
            {"query_mode": "other"},
            {"k1": -1.0},
            {"b": 1.5},
            {"field_weights": {field: 0.0 for field in FIELDS}},
            {"field_weights": {"title": 1.0}},
        ]
        for change in bad:
            with self.subTest(change=change):
                with self.assertRaises((ValueError, TypeError)):
                    setting(**change)


class StageOnePlanTests(unittest.TestCase):
    def test_shipped_plan_expands_to_preregistered_grid(self):
        plan = load_plan(PROJECT_ROOT / "configs" / "stage1_lexical.json")
        first = phase1_settings(plan)
        self.assertEqual(len(first), 32)
        self.assertIn(setting_id(BASELINE), {setting_id(value) for value in first})
        self.assertEqual(len({setting_id(value) for value in first}), 32)
        second = phase2_settings(plan, [("joint", (1.0, 1.0, 1.0, 1.0))])
        self.assertEqual(len(second), 45)
        self.assertEqual(plan["dev_evaluation"]["settings"], DEV_ROLES)

    def test_paired_bootstrap_counts(self):
        candidate = np.array([True, True, False, False, True])
        reference = np.array([True, False, True, False, False])
        result = paired_bootstrap(candidate, reference, 1000, 42)
        self.assertEqual((result["wins"], result["losses"]), (2, 1))
        self.assertAlmostEqual(result["recall_at_10_difference"], 0.2)
        self.assertLessEqual(result["ci95"][0], result["ci95"][1])


if __name__ == "__main__":
    unittest.main()
