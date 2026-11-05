import importlib.util
import unittest

import numpy as np

from reviewmatch.artifacts import PROJECT_ROOT


HAS_SKLEARN = importlib.util.find_spec("sklearn") is not None
TAXONOMY = [
    "A > A1 > A11 > leaf-a", "A > A1 > A11 > leaf-b", "A > A2 > A21 > leaf-c", "B > B1 > B11 > leaf-d",
]


@unittest.skipUnless(HAS_SKLEARN, "scikit-learn is installed only in the rerank environment")
class RerankSignalTests(unittest.TestCase):
    def test_level_maps_and_category_agreement(self):
        from reviewmatch.rerank_signals import CATEGORY_FEATURES, category_features, level_maps

        maps = level_maps(TAXONOMY)
        self.assertEqual(maps[1].shape, (4, 2))
        self.assertEqual(maps[2].shape, (4, 3))
        query = np.array([[0.5, 0.5, 0.0, 0.0]], dtype=np.float32)
        items = np.array([[1, 0, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]], dtype=np.float32)
        columns = category_features(query, items, np.array([[0, 1, 2]]), maps)
        self.assertEqual(set(columns), set(CATEGORY_FEATURES))
        np.testing.assert_allclose(columns["cat_leaf_agree"][0], [0.5, 0.0, 0.0])
        np.testing.assert_allclose(columns["cat_l3_agree"][0], [1.0, 0.0, 0.0])
        np.testing.assert_allclose(columns["cat_l1_agree"][0], [1.0, 1.0, 0.0])
        np.testing.assert_allclose(columns["cat_leaf_ratio_to_max"][0], [1.0, 0.0, 0.0])
        np.testing.assert_allclose(columns["cat_query_confidence"][0], [0.5, 0.5, 0.5])

    def test_taxonomy_order_fills_absent_classes(self):
        from reviewmatch.rerank_signals import taxonomy_order

        probabilities = np.array([[0.25, 0.75]])
        ordered = taxonomy_order(probabilities, np.array([TAXONOMY[3], TAXONOMY[0]]), TAXONOMY)
        np.testing.assert_allclose(ordered, [[0.75, 0.0, 0.0, 0.25]])
        with self.assertRaises(ValueError):
            taxonomy_order(probabilities, np.array(["unknown", TAXONOMY[0]]), TAXONOMY)

    def test_text_space_cosines(self):
        from reviewmatch.lexical_rerank import gather
        from reviewmatch.rerank_signals import TextSpace, semantic_features

        items = ["zebra mug teal", "plate set north", "saucer small mug", "zebra plate"]
        reviews = ["zebra mug great", "plates from north"]
        space = TextSpace(items, reviews, {"min_df": 1, "sublinear_tf": True}, {"components": 3, "n_iter": 5, "seed": 0})
        counts = space.counts(["zebra mug teal"])
        candidates = np.array([[0, 1, 2]])
        lsa = space.lsa(counts)
        columns = semantic_features(space.query_tf(counts), lsa, lsa, space, candidates, gather)
        self.assertEqual(int(np.argmax(columns["tfidf_cosine"][0])), 0)
        self.assertAlmostEqual(float(columns["lsa_cosine"][0, 0]), 1.0, places=5)
        self.assertTrue(np.all(columns["tfidf_cosine"] >= 0))
        np.testing.assert_allclose(columns["proj_cosine"], columns["lsa_cosine"])

    def test_ridge_projection_and_dense_ranks(self):
        from reviewmatch.rerank_signals import out_of_fold_projection, rank_dense, ridge_map

        rng = np.random.default_rng(0)
        source = rng.normal(size=(200, 6))
        true = rng.normal(size=(6, 6))
        target = source @ true
        np.testing.assert_allclose(ridge_map(source, target, 1e-9), true, atol=1e-6)
        folds = [(np.arange(100, 200), np.arange(100)), (np.arange(100), np.arange(100, 200))]
        projected = out_of_fold_projection(source, target, folds, 1e-6)
        np.testing.assert_allclose(np.linalg.norm(projected, axis=1), 1.0, atol=1e-5)
        items = np.eye(3, dtype=np.float32)
        queries = np.array([[0.1, 0.9, 0.0], [0.5, 0.5, 0.0]], dtype=np.float32)
        ranks, tops = rank_dense(queries, items, np.array([2, 0, 1]), gold_positions=np.array([1, 0]), top_k=2)
        np.testing.assert_array_equal(ranks, [1, 2])
        np.testing.assert_array_equal(tops, [[1, 0], [1, 0]])

    def test_category_model_selection_runs_out_of_fold(self):
        from reviewmatch.rerank_signals import level_accuracy, level_maps, predict_categories, select_category_model
        from scipy import sparse

        rng = np.random.default_rng(1)
        labels = np.array([TAXONOMY[i % 4] for i in range(80)])
        dense = rng.poisson(0.2, size=(80, 12)).astype(np.float64)
        for row, label in enumerate(labels):
            dense[row, TAXONOMY.index(label)] += 3
        counts = sparse.csr_matrix(dense)
        fold_of = (np.arange(80) // 4) % 4
        folds = [(np.flatnonzero(fold_of != k), np.flatnonzero(fold_of == k)) for k in range(4)]
        config = {"alphas": [1e-3, 1e-4], "epochs": 10, "seed": 0, "n_jobs": 1}
        model, oof, record = select_category_model(counts, labels, folds, config, TAXONOMY)
        self.assertEqual(oof.shape, (80, 4))
        self.assertIn(record["selected_alpha"], config["alphas"])
        self.assertGreater(level_accuracy(oof, labels, TAXONOMY, level_maps(TAXONOMY))["leaf"], 0.8)
        np.testing.assert_allclose(predict_categories(model, counts, TAXONOMY).sum(axis=1), 1.0, atol=1e-5)


@unittest.skipUnless(HAS_SKLEARN, "scikit-learn is installed only in the rerank environment")
class SignalPlanTests(unittest.TestCase):
    def test_shipped_plan_loads_and_trials_resolve(self):
        from reviewmatch.lexical_rerank import FEATURES
        from reviewmatch.signal_rerank import ALL_FEATURES, load_plan, trial_features

        plan = load_plan(PROJECT_ROOT / "configs" / "stage5_rerank_v2.json")
        names, columns = trial_features(plan["trials"][0])
        self.assertEqual(tuple(names), FEATURES)
        np.testing.assert_array_equal(columns, np.arange(len(FEATURES)))
        names, columns = trial_features(plan["trials"][3])
        self.assertEqual(tuple(names), ALL_FEATURES)

    def test_union_plan_loads_with_pools(self):
        from reviewmatch.signal_rerank import candidate_pools, load_plan, trial_pool

        plan = load_plan(PROJECT_ROOT / "configs" / "stage5_rerank_v3.json")
        self.assertEqual([pool["projection_fill"] for pool in candidate_pools(plan)], [0, 100])
        self.assertEqual(trial_pool(plan, plan["trials"][1]), "s1_200_proj100")
        v2 = load_plan(PROJECT_ROOT / "configs" / "stage5_rerank_v2.json")
        self.assertEqual(trial_pool(v2, v2["trials"][0]), "s1_200")

    def test_pool_candidates_and_rank_cap(self):
        from reviewmatch.lexical_rerank import FEATURES
        from reviewmatch.signal_rerank import cap_stage1_rank, pool_candidates

        base = np.array([[5, 3, 1], [0, 2, 4]])
        extra = np.array([[3, 7, 5, 8, 9], [9, 0, 6, 2, 1]])
        pooled = pool_candidates(base, extra, 2)
        np.testing.assert_array_equal(pooled, [[5, 3, 1, 7, 8], [0, 2, 4, 9, 6]])
        self.assertIs(pool_candidates(base, None, 0), base)
        with self.assertRaises(ValueError):
            pool_candidates(base, extra[:, :2], 2)
        features = np.zeros((2, 5, len(FEATURES)), dtype=np.float32)
        features[:, :, FEATURES.index("s1_rank")] = np.arange(1, 6)
        capped = cap_stage1_rank(features, 3)
        np.testing.assert_array_equal(capped[0, :, FEATURES.index("s1_rank")], [1, 2, 3, 4, 4])


if __name__ == "__main__":
    unittest.main()
