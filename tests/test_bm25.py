import json
import math
import tempfile
import unittest
from pathlib import Path

import numpy as np

from reviewmatch.bm25 import BM25Index
from reviewmatch.text import combine_metadata, combine_reviews, tokenize


class TextTests(unittest.TestCase):
    def test_html_unicode_and_video_markers(self):
        tokens = tokenize("<b>CAFÉ</b> &amp; ＡＢＣ RG-1400 [[VIDEOID:private-example]]")
        self.assertIn("café", tokens)
        self.assertIn("abc", tokens)
        self.assertNotIn("videoid", tokens)
        self.assertNotIn("private", tokens)
        self.assertNotIn("example", tokens)
        self.assertTrue(any("1400" in token for token in tokens))

    def test_metadata_fields_and_empty_fields(self):
        item = {"item_id": "synthetic-a", "title": "ceramic mug", "store": "teal", "features": "large handle", "description": "dish safe"}
        text = combine_metadata(item)
        for word in ["ceramic", "teal", "handle", "dish"]:
            self.assertIn(word, text)
        self.assertNotIn("synthetic-a", text)
        self.assertIsInstance(combine_metadata({"title": "mug", "store": None, "features": "", "description": ""}), str)

    def test_review_text_only(self):
        instance = {"reviews": [{"text": "synthetic review one", "rating": 5.0}, {"text": "synthetic review two", "rating": 1.0}] + [{"text": "synthetic other", "rating": 3.0}] * 3}
        text = combine_reviews(instance)
        self.assertIn("synthetic review one", text)
        self.assertIn("synthetic review two", text)
        self.assertNotIn("rating", text)

    def test_review_group_size_must_be_five(self):
        with self.assertRaises(ValueError):
            combine_reviews({"reviews": [{"text": "synthetic review"}]})


class BM25Tests(unittest.TestCase):
    def setUp(self):
        self.documents = ["zebra zebra mug", "mug", "zebra plate plate plate plate", "saucer"]
        self.item_ids = ["synthetic-c", "synthetic-a", "synthetic-b", "synthetic-d"]

    def scalar_score(self, query, document, documents, k1=1.2, b=0.75):
        tokens = [tokenize(doc) for doc in documents]
        doc_tokens = tokenize(document)
        avgdl = sum(map(len, tokens)) / len(tokens)
        score = 0.0
        for token in tokenize(query):
            frequency = doc_tokens.count(token)
            if frequency:
                df = sum(token in row for row in tokens)
                idf = math.log(1.0 + (len(tokens) - df + 0.5) / (df + 0.5))
                score += idf * frequency * (k1 + 1.0) / (frequency + k1 * (1.0 - b + b * len(doc_tokens) / avgdl))
        return score

    def test_formula_matches_independent_scalar_calculation(self):
        index = BM25Index().fit(self.documents, self.item_ids)
        positions, scores = index.search(["zebra mug"], top_k=4)
        actual = dict(zip(positions[0].tolist(), scores[0].tolist()))
        for position, document in enumerate(self.documents):
            self.assertAlmostEqual(actual[position], self.scalar_score("zebra mug", document, self.documents), places=6)

    def test_repeated_query_terms_count(self):
        index = BM25Index().fit(self.documents, self.item_ids)
        first_positions, first_scores = index.search(["zebra"], top_k=4)
        twice_positions, twice_scores = index.search(["zebra zebra"], top_k=4)
        np.testing.assert_array_equal(first_positions, twice_positions)
        np.testing.assert_allclose(twice_scores, first_scores * 2.0, atol=1e-7, rtol=1e-6)

    def test_common_terms_have_positive_idf(self):
        index = BM25Index().fit(["mug", "mug mug", "mug plate"], ["a", "b", "c"])
        _, scores = index.search(["mug"], top_k=3)
        self.assertTrue(np.all(scores > 0))

    def test_length_normalization_penalizes_unrelated_length(self):
        documents = ["mug", "mug plate plate plate plate"]
        index = BM25Index(k1=1.2, b=0.75).fit(documents, ["short", "long"])
        positions, scores = index.search(["mug"], top_k=2)
        self.assertEqual(positions[0].tolist(), [0, 1])
        self.assertGreater(scores[0, 0], scores[0, 1])
        index = BM25Index(k1=1.2, b=0.0).fit(documents, ["short", "long"])
        _, scores = index.search(["mug"], top_k=2)
        self.assertAlmostEqual(float(scores[0, 0]), float(scores[0, 1]), places=7)

    def test_score_ties_follow_item_id(self):
        index = BM25Index().fit(["mug"] * 4, ["c", "a", "d", "b"])
        positions, _ = index.search(["mug"], top_k=4)
        self.assertEqual(positions[0].tolist(), [1, 3, 0, 2])

    def test_empty_and_oov_queries_return_unique_sorted_fallback(self):
        ids = [f"item-{n:02}" for n in range(12, 0, -1)]
        index = BM25Index().fit(["mug"] * 12, ids)
        positions, scores = index.search(["", "unknownword"], top_k=10)
        expected = sorted(range(12), key=lambda position: ids[position])[:10]
        self.assertEqual(positions.shape, (2, 10))
        for row in positions:
            self.assertEqual(row.tolist(), expected)
            self.assertEqual(len(set(row.tolist())), 10)
        self.assertTrue(np.all(scores == 0))

    def test_empty_documents_do_not_produce_nan(self):
        index = BM25Index().fit(["", "", ""], ["c", "a", "b"])
        positions, scores = index.search(["", "mug"], top_k=3)
        self.assertEqual(positions[0].tolist(), [1, 2, 0])
        self.assertTrue(np.all(np.isfinite(scores)))
        self.assertTrue(np.all(scores == 0))

    def test_batches_return_identical_results(self):
        queries = ["zebra", "mug", "plate", "", "new term"]
        index = BM25Index().fit(self.documents, self.item_ids)
        one = index.search(queries, top_k=4, batch_size=1)
        many = index.search(queries, top_k=4, batch_size=3)
        np.testing.assert_array_equal(one[0], many[0])
        np.testing.assert_array_equal(one[1], many[1])

    def test_save_reload_matches_search(self):
        index = BM25Index().fit(self.documents, self.item_ids)
        expected = index.search(["zebra mug", "", "plate"], top_k=4)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "index"
            index.save(path)
            loaded = BM25Index.load(path)
            actual = loaded.search(["zebra mug", "", "plate"], top_k=4)
        np.testing.assert_array_equal(expected[0], actual[0])
        np.testing.assert_array_equal(expected[1], actual[1])

    def test_invalid_parameters_rejected(self):
        for kwargs in [{"k1": -1.0}, {"k1": float("nan")}, {"k1": float("inf")}, {"k1": True}, {"b": -0.1}, {"b": 1.1}, {"b": float("nan")}, {"b": True}]:
            with self.subTest(kwargs=kwargs):
                with self.assertRaises(ValueError):
                    BM25Index(**kwargs)

    def test_invalid_fit_inputs_rejected(self):
        for documents, ids in [([], []), (["mug"], []), (["mug", "plate"], ["a", "a"])]:
            with self.subTest(documents=documents, ids=ids):
                with self.assertRaises(ValueError):
                    BM25Index().fit(documents, ids)

    def test_invalid_topk_and_batch_rejected(self):
        index = BM25Index().fit(self.documents, self.item_ids)
        for kwargs in [{"top_k": 0}, {"top_k": -1}, {"top_k": 5}, {"top_k": 1.5}, {"top_k": True}, {"top_k": 2, "batch_size": 0}, {"top_k": 2, "batch_size": True}]:
            with self.subTest(kwargs=kwargs):
                with self.assertRaises(ValueError):
                    index.search(["mug"], **kwargs)

    def test_persisted_weights_corruption_is_rejected(self):
        index = BM25Index().fit(self.documents, self.item_ids)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "index"
            index.save(path)
            weights = path / "weights.npz"
            weights.write_bytes(weights.read_bytes() + b"corrupt")
            with self.assertRaises(ValueError):
                BM25Index.load(path)

    def test_duplicate_persisted_ids_are_rejected(self):
        index = BM25Index().fit(self.documents, self.item_ids)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "index"
            index.save(path)
            metadata_path = path / "metadata.json"
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
            metadata["item_ids"][1] = metadata["item_ids"][0]
            metadata_path.write_text(json.dumps(metadata), encoding="utf-8")
            with self.assertRaises(ValueError):
                BM25Index.load(path)

    def test_existing_index_is_not_silently_overwritten(self):
        index = BM25Index().fit(self.documents, self.item_ids)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "index"
            index.save(path)
            original = (path / "metadata.json").read_bytes()
            with self.assertRaises(FileExistsError):
                index.save(path)
            self.assertEqual(original, (path / "metadata.json").read_bytes())


if __name__ == "__main__":
    unittest.main()
