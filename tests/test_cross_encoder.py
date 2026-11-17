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

    def test_alternate_inputs_are_seeded_and_only_change_the_chosen_rows(self):
        import torch
        from reviewmatch.cross_encoder import alternate_draws, train_cross_encoder

        rows = np.arange(50)
        np.testing.assert_array_equal(alternate_draws(rows, 0, 0.5, 42, 1), alternate_draws(rows, 0, 0.5, 42, 1))
        self.assertTrue(alternate_draws(rows, 0, 1.0, 42, 1).all() and not alternate_draws(rows, 0, 0.0, 42, 1).any())
        self.assertFalse(np.array_equal(alternate_draws(rows, 0, 0.5, 42, 1), alternate_draws(rows, 0, 0.5, 42, 2)))
        self.assertFalse(np.array_equal(alternate_draws(rows, 0, 0.5, 42, 1), alternate_draws(rows, 1, 0.5, 42, 1)))

        def losses(groups, config, tokens=None):
            torch.manual_seed(1)
            with tempfile.TemporaryDirectory() as directory:
                return train_cross_encoder(self.make(), tokens or self.tokens, groups, config, LAYOUT, SEP, Path(directory) / "run", self.device, "synthetic")[1]["loss_history"]

        plain = losses(self.groups, CONFIG)
        same_rows = {**self.groups, "alt_query_rows": self.groups["query_rows"]}
        self.assertEqual(losses(same_rows, {**CONFIG, "query_alt_probability": 1.0}), plain)  # the alternate of a query is the query itself
        other_rows = {**self.groups, "alt_query_rows": self.groups["query_rows"][::-1].copy()}
        self.assertNotEqual(losses(other_rows, {**CONFIG, "query_alt_probability": 1.0}), plain)
        self.assertEqual(losses(other_rows, CONFIG), plain)  # alternate rows present but not asked for
        doubled = {key: np.concatenate([value, value]) for key, value in self.tokens.items()}
        offset = {**self.groups, "product_alt_offset": len(self.tokens["product"])}
        self.assertEqual(losses(offset, {**CONFIG, "product_alt_probability": 1.0}, doubled), plain)  # row + offset holds the same tokens
        shifted = {**doubled, "product": np.concatenate([self.tokens["product"], self.tokens["product"][::-1]]),
                   "product_lengths": np.concatenate([self.tokens["product_lengths"], self.tokens["product_lengths"][::-1]])}
        self.assertNotEqual(losses(offset, {**CONFIG, "product_alt_probability": 1.0}, shifted), plain)
        for config in ({**CONFIG, "query_alt_probability": 0.5}, {**CONFIG, "product_alt_probability": 0.5}):
            with self.assertRaises(ValueError):
                losses(self.groups, config)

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

    def test_fp16_overflow_redoes_the_same_update(self):
        """A skipped fp16 step is recomputed with the same batch and dropout RNG: the trained weights equal a run without overflow."""
        from unittest import mock
        import torch
        from reviewmatch import cross_encoder

        class OverflowingScaler:
            """Stands in for GradScaler; the update() calls listed in `overflow` report an overflow (step skipped, scale halved)."""

            def __init__(self, overflow):
                self.overflow, self.calls, self.scale_value, self.steps = overflow, 0, 65536.0, 0

            def scale(self, loss):
                return loss

            def unscale_(self, optimizer):
                pass

            def get_scale(self):
                return self.scale_value

            def step(self, optimizer):
                if self.calls not in self.overflow:
                    optimizer.step()
                    self.steps += 1

            def update(self):
                if self.calls in self.overflow:
                    self.scale_value /= 2
                self.calls += 1

            def state_dict(self):
                return {"scale": self.scale_value}

            def load_state_dict(self, state):
                self.scale_value = state["scale"]

        results = []
        with tempfile.TemporaryDirectory() as directory:
            for name, overflow in (("plain", None), ("overflow", {0, 1, 3})):
                torch.manual_seed(7)
                model = self.make()
                fake = OverflowingScaler(overflow or set())
                patch = mock.patch.object(torch.amp, "GradScaler", lambda *args, **kwargs: fake)
                with patch:
                    model, receipt = cross_encoder.train_cross_encoder(model, self.tokens, self.groups, {**CONFIG, "checkpoint_seconds": 3600}, LAYOUT, SEP,
                                                                       Path(directory) / name, self.device, "synthetic", stop_after=2)
                results.append((model.state_dict(), receipt, fake))
        (plain, plain_receipt, plain_scaler), (retried, retried_receipt, retried_scaler) = results
        self.assertEqual((plain_receipt["amp_overflow_retries"], retried_receipt["amp_overflow_retries"]), (0, 3))
        self.assertEqual((plain_scaler.steps, retried_scaler.steps, retried_scaler.calls), (2, 2, 5))
        self.assertEqual(plain_receipt["loss_history"], retried_receipt["loss_history"])
        for key, value in plain.items():
            torch.testing.assert_close(value, retried[key], rtol=0, atol=0)

        fake = OverflowingScaler(set(range(100)))
        calls = []
        with self.assertRaises(RuntimeError):
            cross_encoder.apply_update(lambda attempt: calls.append(attempt) or 0.0, torch.optim.SGD(self.make().parameters(), lr=0.1), fake, self.make(), max_retries=3)
        self.assertEqual(calls, [0, 1, 2, 3])

    def test_native_bf16_needs_compute_capability_8(self):
        from unittest import mock
        import torch
        from reviewmatch import neural

        for capability, expected in (((7, 5), False), ((6, 0), False), ((8, 9), True)):
            with mock.patch.object(torch.cuda, "is_available", return_value=True), mock.patch.object(torch.cuda, "get_device_capability", return_value=capability):
                self.assertEqual(neural.native_bf16(), expected)
                self.assertEqual(neural.precision_name(torch.device("cuda")), "bf16" if expected else "fp16")
        self.assertEqual(neural.precision_name(torch.device("cpu")), "float32")

    def test_kaggle_plans_validate(self):
        from reviewmatch.ce_queue import validate_plan

        for tag, width in (("q128", 255), ("q256", 511)):
            plan = read_json(PROJECT_ROOT / "configs" / f"kaggle_ce_{tag}.json")
            self.assertEqual([t["id"] for t in validate_plan(plan)], [f"ce_e2_{tag}"])
            self.assertEqual((plan["input"]["max_pair_tokens"], plan["candidates"]["depth"], plan["trials"][0]["epochs"]), (width, 100, 2))
        for tag, trial in (("q256_w2", "ce_w2_q256"), ("q256_seed7", "ce_e2_q256_seed7")):
            plan = read_json(PROJECT_ROOT / "configs" / f"kaggle_ce_{tag}.json")
            self.assertEqual([t["id"] for t in validate_plan(plan)], [trial])
            base = read_json(PROJECT_ROOT / "configs" / "kaggle_ce_q256.json")
            same = {k: v for k, v in plan["trials"][0].items() if k not in ("id", "init_checkpoint", "skip_empty_queries")}
            self.assertEqual(same, {k: v for k, v in base["trials"][0].items() if k != "id"})
        self.assertEqual(read_json(PROJECT_ROOT / "configs" / "kaggle_ce_q256_seed7.json")["seed"], 7)
        self.assertEqual(read_json(PROJECT_ROOT / "configs" / "kaggle_ce_q256_w2.json")["trials"][0]["init_checkpoint"]["step"], 2000)
        window2 = read_json(PROJECT_ROOT / "configs" / "kaggle_ce_q256_w2.json")
        for part, columns in (("a", [0, 50]), ("b", [50, 100])):
            plan = read_json(PROJECT_ROOT / "configs" / f"kaggle_ce_q256_extra_{part}.json")
            self.assertEqual([t["id"] for t in validate_plan(plan)], [f"ce_x{part}_q256"])
            self.assertEqual((plan["candidates"]["columns"], plan["candidates"]["depth"]), (columns, 100))
            self.assertEqual(plan["trials"][0]["init_checkpoint"], window2["trials"][0]["init_checkpoint"])
            self.assertNotIn("query_variant", plan["input"])
            self.assertNotIn("skip_empty_queries", plan["trials"][0])


class ExtraScoreTests(unittest.TestCase):
    def test_skipped_queries_are_missing_features_and_restored_by_index(self):
        from reviewmatch.ce_fusion import ce_columns, load_ce_scores, stack_features, stack_names
        from reviewmatch.data import sha256_file

        ce = np.array([[3.0, 1.0, 2.0], [np.nan] * 3])
        score, rank, gap = ce_columns(ce)
        self.assertEqual(rank[0].tolist(), [1.0, 3.0, 2.0])
        self.assertEqual(gap[0].tolist(), [0.0, -2.0, -1.0])
        self.assertTrue(np.isnan(score[1]).all() and np.isnan(rank[1]).all() and np.isnan(gap[1]).all())
        with self.assertRaises(ValueError):
            ce_columns(np.array([[1.0, np.nan, 2.0]]))
        base = np.arange(6, dtype=np.float64).reshape(2, 3)
        self.assertTrue(np.array_equal(stack_features(base, base, base), stack_features(base, base, base, [])))
        self.assertEqual(stack_features(base, base, base, [ce]).shape, (2, 3, 11))
        self.assertEqual(stack_names(["w2"])[-3:], ("w2_score", "w2_rank", "w2_gap"))
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory) / "dev"
            folder.mkdir()
            np.save(folder / "scores.npy", np.array([[5.0, 4.0, 3.0]], dtype=np.float32), allow_pickle=False)
            write_json(folder / "manifest.json", {"scores_sha256": sha256_file(folder / "scores.npy")})
            np.save(folder / "query_index.npy", np.array([1], dtype=np.int64), allow_pickle=False)
            write_json(folder / "query_index.json", {"sha256": sha256_file(folder / "query_index.npy"), "queries_total": 2})
            full, _ = load_ce_scores(directory, "dev", (2, 3))
            self.assertTrue(np.isnan(full[0]).all())
            self.assertEqual(full[1].tolist(), [5.0, 4.0, 3.0])
            with self.assertRaises(ValueError):
                load_ce_scores(directory, "dev", (3, 3))
            np.save(folder / "query_index.npy", np.array([0], dtype=np.int64), allow_pickle=False)
            with self.assertRaises(ValueError):
                load_ce_scores(directory, "dev", (2, 3))

    @unittest.skipUnless(NEURAL, "torch is installed only in the neural environment")
    def test_query_subset_supplement_and_initial_weights(self):
        import torch
        from transformers import BertConfig, BertModel
        from reviewmatch.ce_queue import load_initial_model, query_subset, query_supplement
        from reviewmatch.cross_encoder import CrossEncoder
        from reviewmatch.data import sha256_file

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            index = query_subset(root / "dev", np.array([2, 0, 1]), np.array([6, 9, 7]), 6)
            self.assertEqual(index.tolist(), [0, 2])
            self.assertEqual(read_json(root / "dev" / "query_index.json")["queries_scored"], 2)
            with self.assertRaises(ValueError):
                query_subset(root / "dev", np.array([0, 1, 2]), np.array([6, 9, 7]), 6)
            layout = {"variant": "base", "query_variant": "base_w2"}
            (root / "base_w2").mkdir()
            np.save(root / "base_w2" / "queries.npy", np.zeros((2, 4), dtype=np.int32), allow_pickle=False)
            supplement = {"base_cache_identity": "cache", "base_variant": "base", "variant": "base_w2", "files": {"queries.npy": sha256_file(root / "base_w2" / "queries.npy")}}
            write_json(root / "base_w2" / "supplement.json", supplement)
            self.assertEqual(query_supplement(root, layout, {"cache_identity": "cache"})["variant"], "base_w2")
            self.assertIsNone(query_supplement(root, {"variant": "base"}, {"cache_identity": "cache"}))
            with self.assertRaises(ValueError):
                query_supplement(root, layout, {"cache_identity": "other"})
            torch.manual_seed(0)
            config = BertConfig(vocab_size=40, hidden_size=16, num_hidden_layers=1, num_attention_heads=2, intermediate_size=32, max_position_embeddings=32)
            trained, fresh = CrossEncoder(BertModel(config, add_pooling_layer=True), 0.1), CrossEncoder(BertModel(config, add_pooling_layer=True), 0.1)
            (root / "run" / "checkpoint").mkdir(parents=True)
            path = root / "run" / "checkpoint" / "state_00000005_1.pt"
            torch.save({"step": 5, "model": trained.state_dict()}, path)
            spec = {"glob": "**/checkpoint/state_00000005_*.pt", "sha256": sha256_file(path), "step": 5}
            receipt = load_initial_model(fresh, spec, root)
            self.assertTrue(receipt["score_only"] and receipt["complete"])
            self.assertTrue(all(torch.equal(a, b) for a, b in zip(trained.state_dict().values(), fresh.state_dict().values())))
            with self.assertRaises(FileNotFoundError):
                load_initial_model(fresh, {**spec, "sha256": "0" * 64}, root)
            with self.assertRaises(ValueError):
                load_initial_model(fresh, {**spec, "step": 6}, root)
            with self.assertRaises(ValueError):
                load_initial_model(fresh, spec, None)

    def test_bi_encoder_extras_skip_scored_candidates_and_break_ties_by_position(self):
        from reviewmatch.ce_fusion import bi_encoder_extras

        items = np.array([[1.0, 0.0], [0.9, 0.1], [0.9, 0.1], [0.0, 1.0], [0.5, 0.5], [0.2, 0.8]], dtype=np.float32)
        queries = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
        extras = bi_encoder_extras(queries, items, np.array([[0, 4], [3, 5]]), 3, batch_size=1)
        self.assertEqual(extras.tolist(), [[1, 2, 5], [4, 1, 2]])
        flat_items = np.zeros((256, 2), dtype=np.float32)
        tied = bi_encoder_extras(queries[:1], flat_items, np.array([[0, 2]]), 3)
        self.assertEqual(tied.tolist(), [[1, 3, 4]])
        with self.assertRaises(ValueError):
            bi_encoder_extras(queries, items, np.array([[0, 4], [3, 5]]), 5)

    def test_union_features_missing_pool_signals(self):
        from reviewmatch.ce_fusion import finite_ranks, pool_lookup, stack_features, union_features, union_signals

        values = finite_ranks(np.array([[3.0, np.nan, 1.0, 2.0]]))
        self.assertEqual([values[0, 0], values[0, 2], values[0, 3]], [1.0, 3.0, 2.0])
        self.assertTrue(np.isnan(values[0, 1]))
        rng = np.random.default_rng(0)
        ce, rr, dense = (rng.normal(size=(3, 5)) for _ in range(3))
        position = np.broadcast_to(np.arange(1, 6, dtype=np.float64), (3, 5))
        self.assertTrue(np.array_equal(union_features(ce, rr, dense, position), stack_features(ce, rr, dense)))
        looked = pool_lookup(np.array([[7, 8, 9]]), np.array([[0.1, 0.2, 0.3]]), np.array([[9, 5, 7]]))
        self.assertEqual([looked[0, 0], looked[0, 2]], [0.3, 0.1])
        self.assertTrue(np.isnan(looked[0, 1]))
        s = {"candidates": np.array([[1, 2]]), "ce": np.array([[0.5, 0.4]]), "rr": np.array([[2.0, 1.0]]), "dense": np.array([[0.3, 0.2]]),
             "union": {"candidates": np.array([[3, 4, 5]]), "ce": np.array([[0.9, 0.1, 0.0]]), "rr": np.array([[np.nan, 1.5, np.nan]]),
                       "dense": np.array([[0.4, 0.1, 0.0]]), "s5_position": np.array([[np.nan, 150.0, np.nan]])}}
        u = union_signals(s, 2)
        self.assertEqual(u["candidates"].tolist(), [[1, 2, 3, 4]])
        self.assertEqual([u["s5_position"][0, 0], u["s5_position"][0, 1], u["s5_position"][0, 3]], [1.0, 2.0, 150.0])
        features = union_features(u["ce"], u["rr"], u["dense"], u["s5_position"])
        self.assertEqual(features[0, :, 1].tolist(), [2.0, 3.0, 1.0, 4.0])
        rr_rank = features[0, :, 4]
        self.assertEqual([rr_rank[0], rr_rank[1], rr_rank[3]], [1.0, 3.0, 2.0])
        self.assertTrue(np.isnan(rr_rank[2]) and np.isnan(features[0, 2, 7]))

    def test_union_plan_keeps_the_c4_stack(self):
        union = read_json(PROJECT_ROOT / "configs" / "stage6_kaggle_ce_union.json")
        c4 = next(m for m in read_json(PROJECT_ROOT / "configs" / "stage6_kaggle_ce_s3.json")["methods"] if m["id"] == "C4_stack")
        methods = {m["id"]: m for m in union["methods"]}
        self.assertEqual(methods["C4_stack"], c4)
        same = ("ranker", "configuration", "early_stopping_fraction")
        self.assertEqual([m["id"] for m in union["methods"]], ["C0_s5_top50", "C1_ce_only", "C4_stack", "U25_stack", "U50_stack", "U100_stack"])
        for method_id, k in (("U25_stack", 25), ("U50_stack", 50), ("U100_stack", 100)):
            self.assertEqual({key: methods[method_id][key] for key in same}, {key: c4[key] for key in same})
            self.assertEqual((methods[method_id]["type"], methods[method_id]["extra_columns"]), ("stacked_union", k))
        self.assertEqual(union["bootstrap"]["references"], ["C4_stack", "U25_stack", "U50_stack"])
        self.assertEqual([p["columns"] for p in union["inputs"]["extra_candidates"]["scores"]], [[0, 50], [50, 100]])

    def test_selection_gate_can_keep_a_smaller_candidate_over_the_dev_maximum(self):
        from reviewmatch.ce_fusion import select_candidate

        union = read_json(PROJECT_ROOT / "configs" / "stage6_kaggle_ce_union.json")
        comparisons = {
            "U25_stack_vs_C4_stack": {"ci95": [-0.01, 0.02]},
            "U50_stack_vs_C4_stack": {"ci95": [0.01, 0.02]},
            "U100_stack_vs_C4_stack": {"ci95": [0.01, 0.03]},
            "U100_stack_vs_U50_stack": {"ci95": [-0.001, 0.01]},
        }
        order = ["U100_stack", "U50_stack", "U25_stack", "C4_stack"]
        self.assertEqual(select_candidate(union, order, order[0], comparisons), "U50_stack")
        multi = read_json(PROJECT_ROOT / "configs" / "stage6_kaggle_ce_s3.json")
        higher = "C5_stack_q128"
        self.assertEqual(select_candidate(multi, [higher, "C4_stack"], higher, {f"{higher}_vs_C4_stack": {"ci95": [-0.001, 0.01]}}), "C4_stack")

    def test_same_shape_scores_from_wrong_candidate_columns_are_rejected(self):
        from reviewmatch.ce_fusion import load_ce_scores, score_run_identity
        from reviewmatch.data import sha256_file
        from reviewmatch.preparation import digest_object

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            folder = root / "results" / "ce_extra"
            (folder / "dev").mkdir(parents=True)
            preparation = {"candidate_depth": 4}
            plan = {"candidates": {"depth": 4, "columns": [0, 2]}, "trials": [{"id": folder.name}], "input": {"variant": "balanced256"}}
            write_json(root / "session.json", {"binding": {"plan": plan, "preparation": digest_object(preparation), "tokens": "cache", "smoke": 0}})
            write_json(folder / "training.json", {"complete": True, "checkpoint_sha256": "checkpoint"})
            with self.assertRaises(ValueError):
                score_run_identity(folder, preparation, "cache", [2, 4])
            identity, _ = score_run_identity(folder, preparation, "cache", [0, 2])
            scores = folder / "dev" / "scores.npy"
            np.save(scores, np.array([[1.0, 0.0]]), allow_pickle=False)
            manifest = {"complete": True, "scores_sha256": sha256_file(scores), "binding": {"identity": f"{identity}:test"}}
            write_json(scores.with_name("manifest.json"), manifest)
            with self.assertRaises(ValueError):
                load_ce_scores(folder, "dev", (1, 2), identity)

    @unittest.skipUnless(NEURAL, "ce_queue imports torch, installed only in the neural environment")
    def test_candidate_columns_split_dev_and_test(self):
        from reviewmatch.ce_queue import candidate_columns

        arrays = {"dev_candidate_rows": np.arange(8).reshape(2, 4), "test_candidate_rows": np.arange(12).reshape(3, 4), "dev_query_rows": np.arange(2)}
        kept = candidate_columns(arrays, [1, 3], 4)
        self.assertEqual(kept["dev_candidate_rows"].tolist(), [[1, 2], [5, 6]])
        self.assertEqual(kept["test_candidate_rows"].tolist(), [[1, 2], [5, 6], [9, 10]])
        self.assertIs(kept["dev_query_rows"], arrays["dev_query_rows"])
        self.assertIs(candidate_columns(arrays, None, 4), arrays)
        for bad in ([2, 2], [0, 5], [-1, 2]):
            with self.assertRaises(ValueError):
                candidate_columns(arrays, bad, 4)


class KaggleKernelTests(unittest.TestCase):
    def test_job_flags_and_session_template(self):
        import importlib.util as util

        spec = util.spec_from_file_location("kaggle_ce_kernel", PROJECT_ROOT / "scripts" / "kaggle_ce_kernel.py")
        module = util.module_from_spec(spec)
        spec.loader.exec_module(module)
        job = module.parse_job("run_a:1:configs/kaggle_ce_q256.json:dev_only,smoke=2")
        self.assertEqual(job, {"name": "run_a", "gpu": 1, "plan": "configs/kaggle_ce_q256.json", "dev_only": True, "new_session": False, "restore_from": False, "smoke": 2})
        self.assertFalse(module.parse_job("run_b:0:configs/kaggle_ce_q128.json")["dev_only"])
        with self.assertRaises(ValueError):
            module.parse_job("run_c:0:plan.json:public")
        self.assertEqual((PROJECT_ROOT / "scripts" / "kaggle_ce_session.py").read_text().count("\nSESSION = {}\n"), 1)


if __name__ == "__main__":
    unittest.main()
