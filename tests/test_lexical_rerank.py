import importlib.util
import unittest

import numpy as np

from reviewmatch.artifacts import PROJECT_ROOT
from reviewmatch.field_bm25 import FIELDS, FieldCounts, query_matrix, rank_queries
from reviewmatch.lexical_rerank import FEATURES, ItemSide, build_features, labels_for, load_plan, rank_summary, ranks_of, rerank


CATALOG = [
    {"item_id": "synthetic-a", "title": "zebra mug", "store": "teal", "features": "large handle mug", "description": "dish safe zebra"},
    {"item_id": "synthetic-b", "title": "plate", "store": "teal", "features": "", "description": None},
    {"item_id": "synthetic-c", "title": "zebra plate set", "store": "north", "features": "four plates", "description": "plate plate plate"},
    {"item_id": "synthetic-d", "title": "saucer", "store": "", "features": "small", "description": "mug saucer"},
]
SETTING = {"normalization": "field", "field_weights": {"title": 5.0, "store": 3.0, "features": 0.5, "description": 0.25}, "k1": 9.0, "b": 1.0, "query_mode": "binary"}


def instance(*texts):
    return {"reviews": [{"text": text} for text in texts]}


QUERIES = [instance("zebra mug from teal", "mug", "", "great", "zebra"), instance("plate set", "north plates", "", "", "")]


class LexicalRerankTests(unittest.TestCase):
    def setUp(self):
        self.counts = FieldCounts(CATALOG)
        self.items = ItemSide(self.counts, SETTING)
        binary = query_matrix(QUERIES, self.counts.vocabulary, "binary")
        _, self.candidates = rank_queries(binary, self.items.weights["s1"], self.counts.tie_rank, top_k=4)
        self.features = build_features(QUERIES, self.candidates, self.items, self.counts.vocabulary)

    def column(self, name):
        return self.features[:, :, FEATURES.index(name)]

    def test_shape_and_s1_order(self):
        self.assertEqual(self.features.shape, (2, 4, len(FEATURES)))
        scores = self.column("s1_score")
        self.assertTrue(np.all(np.diff(scores, axis=1) <= 1e-6))
        np.testing.assert_array_equal(self.column("s1_rank")[0], [1, 2, 3, 4])

    def test_title_and_store_overlap(self):
        first = {self.counts.item_ids[i]: position for position, i in enumerate(self.candidates[0])}
        a = first["synthetic-a"]
        self.assertEqual(self.column("title_matched")[0, a], 2)
        self.assertAlmostEqual(float(self.column("title_coverage")[0, a]), 1.0)
        self.assertEqual(self.column("reviews_with_title_hit")[0, a], 3)
        self.assertEqual(self.column("store_matched")[0, a], 1)
        self.assertEqual(self.column("title_length")[0, a], 2)

    def test_single_field_scores_match_direct_weights(self):
        binary = query_matrix(QUERIES, self.counts.vocabulary, "binary")
        for field in FIELDS:
            direct = (binary @ self.items.weights[field]).toarray()
            np.testing.assert_allclose(self.column(f"bm25_{field}"), np.take_along_axis(direct, self.candidates, axis=1), rtol=1e-6)

    def test_rerank_ranks_and_labels(self):
        candidates = np.array([[3, 1, 2], [0, 2, 1]])
        scores = np.array([[0.1, 0.9, 0.9], [0.5, 0.2, 0.1]])
        ordered = rerank(scores, candidates)
        np.testing.assert_array_equal(ordered, [[1, 2, 3], [0, 2, 1]])
        np.testing.assert_array_equal(ranks_of(ordered, [2, 5], 4), [2, 4])
        np.testing.assert_array_equal(labels_for(candidates, [2, 5]), [[0, 0, 1], [0, 0, 0]])
        summary = rank_summary(np.array([1, 4, 12]), 3)
        self.assertEqual(summary["hits_at_1"], 1)
        self.assertEqual(summary["hits_at_3"], 1)

    def test_shipped_plan_loads(self):
        plan = load_plan(PROJECT_ROOT / "configs" / "stage5_lexical_rerank.json")
        self.assertEqual(plan["candidates"]["depth"], 200)

    @unittest.skipUnless(importlib.util.find_spec("lightgbm"), "lightgbm is installed only in the rerank environment")
    def test_lightgbm_ranker_learns_synthetic_signal(self):
        import lightgbm
        from reviewmatch.lexical_rerank import predict, train_ranker

        rng = np.random.default_rng(0)
        x = rng.normal(size=(120, 10, len(FEATURES))).astype(np.float32)
        y = np.zeros((120, 10), dtype=np.float32)
        y[np.arange(120), rng.integers(0, 10, 120)] = 1
        x[..., 0] += 3 * y
        ranker = {"objective": "lambdarank", "metric": "ndcg", "eval_at": [3], "learning_rate": 0.1, "max_rounds": 50, "early_stopping_rounds": 10, "seed": 42, "num_threads": 1}
        model = train_ranker(lightgbm, {"id": "t", "num_leaves": 7, "min_data_in_leaf": 5}, ranker, x[:100], y[:100], x[100:], y[100:])
        top = predict(model, x[100:]).argmax(axis=1)
        self.assertGreaterEqual(float((y[100:][np.arange(20), top] == 1).mean()), 0.8)


if __name__ == "__main__":
    unittest.main()
