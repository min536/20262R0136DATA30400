"""Small independent checks of selection, ranking, cross-query penalties and export."""
import tempfile
import unittest
from pathlib import Path

import numpy as np

import evaluate
import inputs as io
import neighbors
from scoring import Competitors, Labels, top


class RankTests(unittest.TestCase):
    def setUp(self):
        self.x = np.array([[1., -1., 2., 2.], [0., 50., 2., 0.], [1., 1., 0., -1.]])
        self.c = np.array([[1, 2, 3, 4], [3, 1, 0, 5], [5, 2, 4, 1]])

    def test_leave_one_out_hub(self):
        for k in [1, 2, 10]:
            actual = Competitors(self.x, self.c).hub(k)
            for q, j in np.ndindex(self.x.shape):
                v = [self.x[i, m] for i, m in np.ndindex(self.x.shape)
                     if q != i and self.c[i, m] == self.c[q, j]]
                v = sorted(v, reverse=True)[:k]
                v += [np.median(self.x)] * (k - len(v))
                self.assertAlmostEqual(actual[q, j], np.mean(v))

    def test_leave_one_out_rivals(self):
        for beta in (1.5, 3.):
            actual = Competitors(self.x, self.c).rival(beta)
            for q, j in np.ndindex(self.x.shape):
                claim = 0.
                for i, m in np.ndindex(self.x.shape):
                    if i != q and self.c[i, m] == self.c[q, j]:
                        x = np.exp(beta * self.x[i])
                        prob = x[m] / sum(x)
                        claim += prob / max(1 - prob, 1 / 16)
                self.assertAlmostEqual(actual[q, j], np.log1p(claim) / beta)

    def test_iterative_competition(self):
        from rival_search import steps
        v = self.x / 10
        beta, gamma = 3., 1.5
        s = np.exp(v * beta)
        p = np.zeros_like(s)
        for actual in steps(v, self.c, beta, gamma, 3):
            odds = np.empty_like(s)
            for i, j in np.ndindex(s.shape):
                alt = np.delete(s[i] * np.exp(-beta*p[i]), j)
                odds[i, j] = min(16, s[i, j] / alt.sum())
            for i, j in np.ndindex(s.shape):
                other = sum(odds[k, m] for k, m in np.ndindex(s.shape)
                            if i != k and self.c[i, j] == self.c[k, m])
                p[i, j] = gamma * np.log1p(other) / beta
            np.testing.assert_allclose(v - p, actual, atol=1e-10)

    def test_stable_ranks_and_absent(self):
        np.testing.assert_array_equal(Labels(self.c, np.array([4, 1, 9])).ranks(self.x), [2, 1, 5])
        np.testing.assert_array_equal(top(self.x, self.c)[0], [3, 4, 1, 2])

    def test_nearest_ties_and_zero(self):
        sim = np.array([[.7, .8, .7, .7, .9], [0., 0., 0., 0., 0.]])
        ix, w = neighbors.nearest(sim, 3)
        np.testing.assert_array_equal(ix, [[4, 1, 0], [0, 1, 2]])
        np.testing.assert_allclose(w[0], np.array([81, 64, 49])/194)
        self.assertEqual(w[1].sum(), 0.)

    def test_nearest_dates_days(self):
        q = np.arange(5)[None, :]
        nb = np.array([[[1, 1, 1, 1, 1], [0, 1, 2, 3, 4]]])
        np.testing.assert_allclose(neighbors.nearest_dates(q, nb), [[-np.log(2), 0]])

    def test_zscores_constant_and_clip(self):
        from bridge import feature
        v = np.zeros((2, 30))
        v[0, 0] = 10
        z = feature(v)
        self.assertEqual(z[0, 0], 3.)
        np.testing.assert_array_equal(z[1], 0.)
        self.assertTrue(np.isfinite(z).all())

    def test_intervals_match_literal_resamples(self):
        v = np.array([[0, 1], [-1, 0], [1, 0], [-1, 1], [0, -1], [1, 1], [1, 1]])
        rng = np.random.default_rng(42)
        draw = rng.integers(0, len(v), (10000, len(v)))
        expected = np.quantile(v[draw].sum(1), [.025, .975], axis=0)
        np.testing.assert_array_equal(evaluate.intervals(v), expected)

    def test_upper_first_then_tie_break(self):
        rows = [("z", 11, 11, 20.), ("a", 12, 9, 19.), ("b", 11, 10, 20.)]
        self.assertEqual(sorted(rows, key=lambda x: evaluate.preference(*x))[0][0], "b")

    def test_family_empty_days_and_equal_timestamps(self):
        from time_bank import time_features
        q = np.zeros((2, 5))
        nb = np.zeros((2, 3, 5))
        nb[1, :, :] = 180
        stats = time_features(q, nb)
        np.testing.assert_allclose(stats["time"], [[0.]*3, [-np.log(181)]*3])
        np.testing.assert_allclose(stats["sorted"], stats["time"])
        np.testing.assert_allclose(stats["density"][0], 1.)
        np.testing.assert_allclose(stats["density"][1], .5)

    def test_loss_gradient_matches_differences_and_omits_absent_gold(self):
        from families import objective, fit
        rng = np.random.default_rng(9)
        x = rng.normal(size=(9, 5, 3))
        y = np.arange(len(x)) % 5
        b = np.array([.8, -.1, .25])
        f = objective(x, y, .01)
        _, jac = f(b)
        step = np.eye(3) * 1e-5
        approx = np.array([(f(b+d)[0]-f(b-d)[0])/2e-5 for d in step])
        np.testing.assert_allclose(jac, approx, atol=1e-7)
        coef = fit(x, y, .01)
        self.assertGreater(coef[0], 0)
        np.testing.assert_allclose(coef, fit(np.concatenate([x, x[:2]]), np.r_[y,5,5], .01))

    def test_slot_permutation_invariants(self):
        from slots import reorder
        base = np.array([[.5, .8, .1, -.1], [1., 0., 0., .07]])
        mask = np.array([[True, False, False, True], [False, False, False, False]])
        extra = np.array([[0., 200., 500., 1.], [1., 2., 3., 4.]])
        new = reorder(base, mask, extra)
        np.testing.assert_array_equal(new, [[1, 3, 2, 0], [0, 3, 1, 2]])
        np.testing.assert_array_equal(reorder(base, mask, extra+22.), new)
        np.testing.assert_array_equal(reorder(base, mask, np.zeros_like(base)), np.argsort(-base, kind="stable"))

    def test_masked_standardization(self):
        from slot_data import normalize
        mask = np.array([[True, False, True], [False, False, False], [True, True, False]])
        v = np.array([[1., 3., 2.], [2., 1., 1.], [1., 1., 0.]])
        np.testing.assert_allclose(normalize(v, mask), [[-1., 0., 1.], [0., 0., 0.], [0., 0., 0.]])

    def test_mixed_similarity_missing_store_and_negative_dense(self):
        from wide_data import kernels
        lex = np.array([[.3, .7], [0., 0.]])
        dense = np.array([[1., -.2], [.5, .9]])
        a, b, c = kernels(lex, dense, np.array([0, 3]), np.array([0, 3]))
        np.testing.assert_array_equal(a, lex)
        np.testing.assert_allclose(b[0], [1., 0.])
        np.testing.assert_allclose(c, [[.525, .35], [.375*.5**4, .375*.9**4+.125]])

    def test_bad_csv_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            file = Path(folder) / "incorrect.csv"
            file.write_text("query_id," + ",".join(f"item_id_{i+1}" for i in range(10))
                            + "\nq," + ",".join(["p"]*10) + "\n")
            with self.assertRaisesRegex(ValueError, "bad CSV"):
                io.read_csv(file, ["p"], ["q"])


if __name__ == "__main__":
    unittest.main()
