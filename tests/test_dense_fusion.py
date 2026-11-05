import unittest

import numpy as np

from reviewmatch.artifacts import PROJECT_ROOT
from reviewmatch.dense_fusion import (
    STACK_FEATURES, cross_select, dev_folds, load_plan, pool_ranks, rrf_scores, stack_features, zlinear_scores, zscore,
)
from reviewmatch.lexical_rerank import rerank


class DenseFusionTests(unittest.TestCase):
    def test_pool_ranks_match_rerank_order_with_ties(self):
        scores = np.array([[0.2, 0.9, 0.2, 0.5]])
        ranks = pool_ranks(scores)
        np.testing.assert_array_equal(ranks, [[3, 1, 4, 2]])
        candidates = np.array([[10, 11, 12, 13]])
        np.testing.assert_array_equal(rerank(scores, candidates), [[11, 13, 10, 12]])

    def test_zscore_and_linear_fusion(self):
        values = np.array([[1.0, 2.0, 3.0], [5.0, 5.0, 5.0]])
        z = zscore(values)
        np.testing.assert_allclose(z[0], [-1.2247449, 0.0, 1.2247449], atol=1e-6)
        np.testing.assert_array_equal(z[1], [0.0, 0.0, 0.0])
        rerank_scores, dense_scores = np.array([[3.0, 2.0, 1.0]]), np.array([[0.0, 0.0, 9.0]])
        self.assertEqual(int(np.argmax(zlinear_scores(rerank_scores, dense_scores, 0.1)[0])), 0)
        self.assertEqual(int(np.argmax(zlinear_scores(rerank_scores, dense_scores, 2.0)[0])), 2)

    def test_rrf_weight_moves_between_signals(self):
        rerank_scores = np.array([[3.0, 2.0, 1.0]])
        dense_scores = np.array([[1.0, 2.0, 3.0]])
        self.assertEqual(int(np.argmax(rrf_scores(rerank_scores, dense_scores, 0.9, 60)[0])), 0)
        self.assertEqual(int(np.argmax(rrf_scores(rerank_scores, dense_scores, 0.1, 60)[0])), 2)

    def test_dev_folds_are_balanced_and_seeded(self):
        fold_of = dev_folds(4000, 5, 42)
        np.testing.assert_array_equal(np.bincount(fold_of), [800] * 5)
        np.testing.assert_array_equal(fold_of, dev_folds(4000, 5, 42))

    def test_cross_select_uses_only_other_folds(self):
        fold_of = np.array([0, 0, 1, 1])
        good_on_fold1 = np.array([50, 50, 1, 1])
        good_on_fold0 = np.array([1, 1, 50, 50])
        oof, chosen = cross_select([good_on_fold1, good_on_fold0], fold_of)
        self.assertEqual(chosen, [0, 1])
        np.testing.assert_array_equal(oof, [50, 50, 50, 50])

    def test_stack_features_layout(self):
        features = stack_features(np.array([[0.5, 1.5, 1.0]]), np.array([[0.3, 0.1, 0.2]]))
        self.assertEqual(features.shape, (1, 3, len(STACK_FEATURES)))
        column = {name: features[0, :, i] for i, name in enumerate(STACK_FEATURES)}
        np.testing.assert_array_equal(column["rr_rank"], [3, 1, 2])
        np.testing.assert_allclose(column["rr_gap_to_top"], [-1.0, 0.0, -0.5])
        np.testing.assert_array_equal(column["dense_rank"], [1, 3, 2])
        np.testing.assert_array_equal(column["s1_rank"], [1, 2, 3])

    def test_shipped_plan_loads(self):
        plan = load_plan(PROJECT_ROOT / "configs" / "stage5_dense_fusion.json")
        self.assertEqual([m["id"] for m in plan["methods"]], ["F0_v2", "F1_rrf", "F2_zlinear", "F3_stack"])


if __name__ == "__main__":
    unittest.main()
