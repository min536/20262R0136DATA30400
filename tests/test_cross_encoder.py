import importlib.util
from pathlib import Path
import tempfile
import unittest

import numpy as np

from reviewmatch.artifacts import PROJECT_ROOT, read_json, write_json


NEURAL = importlib.util.find_spec("torch") is not None and importlib.util.find_spec("transformers") is not None
SEP = 2
LAYOUT = {"query_tokens": 6, "product_tokens": 6, "max_pair_tokens": 11}
CONFIG = {"learning_rate": 0.001, "epochs": 1, "negatives": 2, "queries_per_update": 2, "microbatch_queries": 1, "warmup_fraction": 0.1, "weight_decay": 0.01, "dropout": 0.1}


def synthetic_tokens():
    rng = np.random.default_rng(0)
    rows, width = 12, 6
    tokens = np.zeros((rows, width), dtype=np.int32)
    lengths = rng.integers(3, width + 1, size=rows).astype(np.int32)
    for row, length in enumerate(lengths):
        tokens[row, 0] = 1
        tokens[row, 1 : length - 1] = rng.integers(3, 30, size=length - 2)
        tokens[row, length - 1] = SEP
    return {"query": tokens, "query_lengths": lengths, "product": tokens, "product_lengths": lengths}


@unittest.skipUnless(NEURAL, "torch/transformers are installed only in the neural environment")
class CrossEncoderTests(unittest.TestCase):
    def setUp(self):
        import torch
        from transformers import BertConfig, BertModel
        from reviewmatch.cross_encoder import CrossEncoder

        torch.manual_seed(0)
        config = BertConfig(vocab_size=40, hidden_size=16, num_hidden_layers=2, num_attention_heads=2, intermediate_size=32, max_position_embeddings=32)
        self.make = lambda: CrossEncoder(BertModel(config, add_pooling_layer=True), 0.1)
        self.device = torch.device("cpu")
        self.tokens = synthetic_tokens()
        self.groups = {"query_rows": np.arange(4), "gold_rows": np.arange(4, 8), "negative_pool": np.array([[8, 9, 10, -1], [9, 10, 11, -1], [8, 10, 11, -1], [8, 9, 11, -1]])}

    def test_pair_layout_segments_and_truncation(self):
        import torch
        from reviewmatch.cross_encoder import pair_inputs

        query = np.array([[1, 5, 6, 2, 0, 0]])
        product = np.array([[1, 7, 8, 9, 2, 0]])
        inputs = pair_inputs(query, np.array([4]), product, np.array([5]), [0], [0], LAYOUT, SEP, torch.device("cpu"), pad_multiple=1)
        np.testing.assert_array_equal(inputs["input_ids"].numpy(), [[1, 5, 6, 2, 7, 8, 9, 2]])
        np.testing.assert_array_equal(inputs["token_type_ids"].numpy(), [[0, 0, 0, 0, 1, 1, 1, 1]])
        short = {**LAYOUT, "product_tokens": 3}
        inputs = pair_inputs(query, np.array([4]), product, np.array([5]), [0], [0], short, SEP, torch.device("cpu"), pad_multiple=4)
        np.testing.assert_array_equal(inputs["input_ids"].numpy(), [[1, 5, 6, 2, 7, 2, 0, 0]])
        np.testing.assert_array_equal(inputs["attention_mask"].numpy(), [[1, 1, 1, 1, 1, 1, 0, 0]])
        with self.assertRaises(ValueError):
            pair_inputs(np.array([[1, 5, 6, 7]]), np.array([4]), product, np.array([5]), [0], [0], LAYOUT, SEP, torch.device("cpu"))

    def test_negative_sampling_is_seeded_and_skips_padding(self):
        from reviewmatch.cross_encoder import sample_negatives

        pool = np.array([8, 9, 10, -1])
        first = sample_negatives(pool, 3, 0, 2, 42)
        np.testing.assert_array_equal(first, sample_negatives(pool, 3, 0, 2, 42))
        self.assertTrue(set(first) <= {8, 9, 10})
        self.assertEqual(len(set(first)), 2)
        with self.assertRaises(ValueError):
            sample_negatives(pool, 3, 0, 4, 42)

    def test_training_continuous_and_resumed_are_exact(self):
        import torch
        from reviewmatch.cross_encoder import train_cross_encoder

        with tempfile.TemporaryDirectory() as directory:
            torch.manual_seed(1)
            first = self.make()
            first, a = train_cross_encoder(first, self.tokens, self.groups, CONFIG, LAYOUT, SEP, Path(directory) / "continuous", self.device, "synthetic")
            torch.manual_seed(1)
            second = self.make()
            train_cross_encoder(second, self.tokens, self.groups, CONFIG, LAYOUT, SEP, Path(directory) / "resumed", self.device, "synthetic", stop_after=1)
            torch.manual_seed(7)
            second = self.make()
            second, b = train_cross_encoder(second, self.tokens, self.groups, CONFIG, LAYOUT, SEP, Path(directory) / "resumed", self.device, "synthetic")
            self.assertTrue(a["complete"] and b["complete"])
            self.assertEqual(a["completed_steps"], 2)
            self.assertEqual(a["loss_history"], b["loss_history"])
            for key, value in first.state_dict().items():
                self.assertTrue(torch.equal(value, second.state_dict()[key]), key)
            with self.assertRaises(ValueError):
                train_cross_encoder(self.make(), self.tokens, self.groups, {**CONFIG, "learning_rate": 0.002}, LAYOUT, SEP, Path(directory) / "resumed", self.device, "synthetic")

    def test_scoring_matches_direct_forward_and_reuses_cache(self):
        import torch
        from reviewmatch.cross_encoder import pair_inputs, score_candidates

        model = self.make().eval()
        queries, candidates = np.arange(5), np.array([[5, 6, 7], [6, 7, 8], [7, 8, 9], [8, 9, 10], [9, 10, 11]])
        with tempfile.TemporaryDirectory() as directory:
            scores, manifest = score_candidates(model, self.tokens, queries, candidates, LAYOUT, SEP, Path(directory) / "s", "id", self.device, pairs_per_batch=4, shard_queries=2)
            self.assertEqual(scores.shape, (5, 3))
            self.assertEqual(manifest["pairs"], 15)
            with torch.inference_mode():
                direct = model(**pair_inputs(self.tokens["query"], self.tokens["query_lengths"], self.tokens["product"], self.tokens["product_lengths"], [3], [9], LAYOUT, SEP, self.device)).numpy()
            np.testing.assert_allclose(scores[3, 1], direct[0], rtol=1e-5, atol=1e-6)
            again, _ = score_candidates(model, self.tokens, queries, candidates, LAYOUT, SEP, Path(directory) / "s", "id", self.device, pairs_per_batch=4, shard_queries=2)
            np.testing.assert_array_equal(scores, again)
            with self.assertRaises(ValueError):
                score_candidates(model, self.tokens, queries, candidates, LAYOUT, SEP, Path(directory) / "s", "other", self.device)

    def test_partial_scoring_resume(self):
        from reviewmatch.cross_encoder import score_candidates

        model = self.make().eval()
        queries, candidates = np.arange(4), np.tile(np.array([[5, 6]]), (4, 1))
        with tempfile.TemporaryDirectory() as directory:
            full, _ = score_candidates(model, self.tokens, queries, candidates, LAYOUT, SEP, Path(directory) / "full", "id", self.device, shard_queries=1)
            partial = Path(directory) / "partial"
            with self.assertRaises(TimeoutError):
                score_candidates(model, self.tokens, queries, candidates, LAYOUT, SEP, partial, "id", self.device, shard_queries=1, stop_at=0)
            score_candidates(model, self.tokens, queries[:2], candidates[:2], LAYOUT, SEP, Path(directory) / "scratch", "id", self.device, shard_queries=1)
            for name in ("shard_00000000.npy", "shard_00000000.json", "shard_00000001.npy", "shard_00000001.json"):
                (partial / name).write_bytes((Path(directory) / "scratch" / name).read_bytes())
            resumed, _ = score_candidates(model, self.tokens, queries, candidates, LAYOUT, SEP, partial, "id", self.device, shard_queries=1)
            np.testing.assert_array_equal(full, resumed)

    def test_vectorized_pairs_match_reference(self):
        from reviewmatch.cross_encoder import pair_arrays

        def segment(tokens, length, limit, drop_first):
            sequence = np.asarray(tokens[: int(length)])
            sequence = sequence[1:] if drop_first else sequence
            return np.concatenate([sequence[: limit - 1], [SEP]]) if len(sequence) > limit else sequence

        rng = np.random.default_rng(3)
        for layout in (LAYOUT, {"query_tokens": 4, "product_tokens": 3, "max_pair_tokens": 6}):
            q, p = rng.integers(0, 12, 40), rng.integers(0, 12, 40)
            ids, mask, types = pair_arrays(self.tokens["query"], self.tokens["query_lengths"], self.tokens["product"], self.tokens["product_lengths"], q, p, layout, SEP, pad_multiple=1)
            pieces = [(segment(self.tokens["query"][a], self.tokens["query_lengths"][a], layout["query_tokens"], False),
                       segment(self.tokens["product"][b], self.tokens["product_lengths"][b], layout["product_tokens"] - 1, True)) for a, b in zip(q, p)]
            width = max(len(a) + len(b) for a, b in pieces)
            self.assertEqual(ids.shape, (40, width))
            for row, (a, b) in enumerate(pieces):
                expected = np.zeros(width, dtype=np.int64)
                expected[: len(a) + len(b)] = np.concatenate([a, b])
                np.testing.assert_array_equal(ids[row], expected)
                np.testing.assert_array_equal(mask[row], np.arange(width) < len(a) + len(b))
                np.testing.assert_array_equal(types[row], (np.arange(width) >= len(a)) & (np.arange(width) < len(a) + len(b)))

    def test_one_microbatch_equals_split_update(self):
        import torch
        from transformers import BertConfig, BertModel
        from reviewmatch.cross_encoder import CrossEncoder, train_cross_encoder

        config = BertConfig(vocab_size=40, hidden_size=16, num_hidden_layers=2, num_attention_heads=2, intermediate_size=32, max_position_embeddings=32,
                            hidden_dropout_prob=0.0, attention_probs_dropout_prob=0.0)
        results = []
        with tempfile.TemporaryDirectory() as directory:
            for micro in (1, 2):
                torch.manual_seed(5)
                model = CrossEncoder(BertModel(config, add_pooling_layer=True), 0.0)
                model, receipt = train_cross_encoder(model, self.tokens, self.groups, {**CONFIG, "dropout": 0.0, "microbatch_queries": micro, "checkpoint_seconds": 3600},
                                                     LAYOUT, SEP, Path(directory) / f"m{micro}", self.device, "synthetic", stop_after=1)
                results.append((model.state_dict(), receipt["loss_history"]))
        self.assertAlmostEqual(results[0][1][0], results[1][1][0], places=5)
        # Different padded widths give float-level gradient noise; Adam's first step moves every weight by about lr (1e-3),
        # so a wrong accumulation would differ by ~1e-3 while noise stays far below 1e-4.
        # head.bias is skipped: a shared shift of a group's logits leaves the softmax loss unchanged, so its gradient is
        # zero up to float noise, and Adam turns that noise into a full-size step of arbitrary sign.
        for key, value in results[0][0].items():
            if key != "head.bias":
                torch.testing.assert_close(value, results[1][0][key], rtol=0, atol=1e-4)

    def test_length_sorted_scores_match_pairwise_forward(self):
        import torch
        from reviewmatch.cross_encoder import pair_inputs, score_candidates

        model = self.make().eval()
        queries, candidates = np.arange(6), np.random.default_rng(1).integers(0, 12, (6, 4))
        seen = []
        with tempfile.TemporaryDirectory() as directory:
            scores, _ = score_candidates(model, self.tokens, queries, candidates, LAYOUT, SEP, Path(directory) / "s", "id", self.device, pairs_per_batch=3, shard_queries=4,
                                         progress=lambda done, total, rate: seen.append((done, total)))
        self.assertEqual(seen, [(4, 6), (6, 6)])
        with torch.inference_mode():
            for q in queries:
                for c in range(candidates.shape[1]):
                    direct = model(**pair_inputs(self.tokens["query"], self.tokens["query_lengths"], self.tokens["product"], self.tokens["product_lengths"], [q], [candidates[q, c]], LAYOUT, SEP, self.device)).numpy()
                    np.testing.assert_allclose(scores[q, c], direct[0], rtol=1e-5, atol=1e-6)

    def test_candidate_metrics_and_plan(self):
        from reviewmatch.ce_queue import candidate_metrics, validate_plan

        scores = np.array([[0.1, 0.9, 0.5], [0.3, 0.2, 0.1]])
        candidates = np.array([[10, 11, 12], [20, 21, 22]])
        summary, ranks = candidate_metrics(scores, candidates, np.array([12, 99]))
        np.testing.assert_array_equal(ranks, [2, 4])
        self.assertEqual(summary["cross_encoder"]["hits_at_1"], 0)
        self.assertEqual(summary["cross_encoder"]["hits_at_3"], 1)
        self.assertEqual(summary["candidate_order"]["hits_at_3"], 1)
        self.assertNotIn("hits_at_5", summary["candidate_order"])
        plan = read_json(PROJECT_ROOT / "configs" / "aws_cross_encoder.json")
        self.assertEqual([t["id"] for t in validate_plan(plan)], ["ce_full_e1"])
        self.assertEqual(len(validate_plan(plan, include_optional=True)), 2)
        with self.assertRaises(ValueError):
            validate_plan({**plan, "input": {**plan["input"], "max_pair_tokens": 256}})
        with self.assertRaises(ValueError):
            validate_plan({**plan, "trials": [{**plan["trials"][0], "microbatch_queries": 32}]})
        self.assertEqual(plan["trials"][0]["microbatch_queries"], plan["trials"][0]["queries_per_update"])


if __name__ == "__main__":
    unittest.main()
