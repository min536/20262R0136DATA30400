import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from reviewmatch.batching import block_topk, length_batches, pack_reviews, reciprocal_rank_fusion

try:
    import torch
    from transformers import BertConfig, BertModel
    from reviewmatch.neural import batch_inputs, checkpoint_read, encode_sharded, finetune_encoder, train_projection
    NEURAL = True
except ImportError:
    NEURAL = False


class BatchingTests(unittest.TestCase):
    def test_encoder_cleaning_preserves_punctuation_without_markup(self):
        from reviewmatch.text import clean_for_encoder
        self.assertEqual(' '.join(clean_for_encoder('Ａ &amp; B<br>[[VIDEOID:synthetic]] works!').split()), 'A & B works!')

    def test_length_bucket_covers_rows_and_respects_padded_budget(self):
        lengths = np.array([3, 128, 50, 7, 100, 16, 9])
        batches = list(length_batches(lengths, token_budget=256, max_batch_size=4))
        self.assertEqual(sorted(np.concatenate(batches).tolist()), list(range(len(lengths))))
        for batch in batches:
            maximum = ((int(lengths[batch].max()) + 7) // 8) * 8
            self.assertLessEqual(len(batch) * maximum, 256)
            self.assertLessEqual(len(batch), 4)

    def test_balanced_packing_preserves_every_review_and_bound(self):
        reviews = [[10 + i] * 100 for i in range(5)]
        packed = pack_reviews(reviews, 32, 1, 2)
        self.assertEqual(len(packed), 32)
        self.assertEqual(packed[0], 1)
        self.assertEqual(packed.count(2), 5)
        self.assertTrue(all(token in packed for token in range(10, 15)))

    def test_balanced_reallocates_short_review_budget(self):
        reviews = [[], [10], [11] * 100, [], [12]]
        packed = pack_reviews(reviews, 32, 1, 2)
        self.assertEqual(len(packed), 32)
        self.assertEqual(packed.count(11), 24)

    def test_review_windows_continue_each_review(self):
        from reviewmatch.batching import review_window_tokens

        reviews = [[10] * 3, [11] * 20, [12] * 9, [13] * 2, [14] * 30]
        first = review_window_tokens(reviews, 32, 1, 2, 1)
        self.assertEqual(first, pack_reviews(reviews, 32, 1, 2))
        second = review_window_tokens(reviews, 32, 1, 2, 2)
        self.assertEqual([first.count(token) for token in range(10, 15)], [3, 7, 7, 2, 7])
        self.assertEqual([second.count(token) for token in range(10, 15)], [0, 12, 2, 0, 12])
        self.assertEqual(second.count(2), 5)
        short = [[10], [11], [], [12, 12], [13]]
        self.assertEqual(review_window_tokens(short, 32, 1, 2, 2), [1, 2, 2, 2, 2, 2])
        with self.assertRaises(ValueError):
            review_window_tokens(reviews, 32, 1, 2, 0)

    def test_block_search_matches_full_matrix_and_ties(self):
        rng = np.random.default_rng(12)
        queries, catalog = rng.normal(size=(7, 5)).astype('float32'), rng.normal(size=(31, 5)).astype('float32')
        catalog[5] = catalog[3]
        expected = np.lexsort((np.broadcast_to(np.arange(31), (7, 31)), -(queries @ catalog.T)), axis=1)[:, :10]
        actual = block_topk(queries, catalog, k=10, query_batch=3, catalog_batch=6)
        np.testing.assert_array_equal(actual, expected)
        zero = block_topk(np.zeros((1, 5)), catalog, k=10, catalog_batch=6)
        np.testing.assert_array_equal(zero, np.arange(10)[None])

    def test_rrf_and_invalid_inputs(self):
        first, second = np.array([[1, 2, 3]]), np.array([[3, 2, 1]])
        np.testing.assert_array_equal(reciprocal_rank_fusion(first, second, 1, k=3), first)
        with self.assertRaises(ValueError):
            list(length_batches([1024], token_budget=256))
        with self.assertRaises(ValueError):
            block_topk(np.zeros((1, 2)), np.zeros((4, 2)), k=5)


@unittest.skipUnless(NEURAL, "Optional neural dependencies are not installed in CPU BM25 environment")
class NeuralTests(unittest.TestCase):
    def assert_nested_equal(self, left, right):
        if isinstance(left, torch.Tensor):
            self.assertTrue(torch.equal(left, right))
        elif isinstance(left, np.ndarray):
            np.testing.assert_array_equal(left, right)
        elif isinstance(left, dict):
            self.assertEqual(set(left), set(right))
            for key in left:
                self.assert_nested_equal(left[key], right[key])
        elif isinstance(left, (list, tuple)):
            self.assertEqual(len(left), len(right))
            for a, b in zip(left, right):
                self.assert_nested_equal(a, b)
        else:
            self.assertEqual(left, right)

    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(42)
        config = BertConfig(vocab_size=40, hidden_size=16, num_hidden_layers=2, num_attention_heads=2, intermediate_size=32, max_position_embeddings=64, hidden_dropout_prob=0.1, attention_probs_dropout_prob=0.1)
        self.model = BertModel(config, add_pooling_layer=False)
        self.tokens = np.random.default_rng(5).integers(3, 39, size=(12, 16), dtype=np.int32)
        self.lengths = np.array([8, 16] * 6, dtype=np.int32)
        for i, length in enumerate(self.lengths):
            self.tokens[i, length:] = 0
        self.pairs = np.array([[i, i, (i + 1) % 12] for i in range(8)], dtype=np.int32)
        self.device = torch.device('cpu')

    def test_batch_mask_uses_lengths_including_interior_zero(self):
        self.tokens[0, 2] = 0
        inputs = batch_inputs(self.tokens, self.lengths, [0, 1], self.device)
        self.assertEqual(inputs['attention_mask'][0, 2], 1)
        self.assertEqual(inputs['attention_mask'][0, 8], 0)

    def test_encoding_reuses_completed_shards_and_checks_identity(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / 'features'
            first = encode_sharded(self.model, self.tokens, self.lengths, output, 'synthetic-v1', self.device, token_budget=64, max_batch_size=4, shard_rows=5)
            before = {p.name: p.stat().st_mtime_ns for p in output.glob('shard_*.npz')}
            second = encode_sharded(self.model, self.tokens, self.lengths, output, 'synthetic-v1', self.device, token_budget=64, max_batch_size=4, shard_rows=5)
            np.testing.assert_array_equal(first['mean'], second['mean'])
            self.assertEqual(before, {p.name: p.stat().st_mtime_ns for p in output.glob('shard_*.npz')})
            np.testing.assert_allclose(np.linalg.norm(first['cls'], axis=1), 1, atol=1e-6)
            with self.assertRaises(ValueError):
                encode_sharded(self.model, self.tokens, self.lengths, output, 'changed', self.device)

    def test_partial_shard_resume(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / 'features'
            encode_sharded(self.model, self.tokens, self.lengths, output, 'partial', self.device, shard_rows=5)
            expected = np.load(output / 'mean.npy').copy()
            for name in ('manifest.json', 'mean.npy', 'cls.npy', 'shard_00000010.json', 'shard_00000010.npz'):
                (output / name).unlink()
            resumed = encode_sharded(self.model, self.tokens, self.lengths, output, 'partial', self.device, shard_rows=5)
            np.testing.assert_allclose(expected, resumed['mean'], atol=1e-6)

    def test_inference_oom_fallback_preserves_row_order(self):
        original = self.model.forward
        def bounded_forward(*args, **kwargs):
            if len(kwargs['input_ids']) > 2:
                raise torch.cuda.OutOfMemoryError('synthetic capacity limit')
            return original(*args, **kwargs)
        with tempfile.TemporaryDirectory() as directory:
            reference = encode_sharded(self.model, self.tokens, self.lengths, Path(directory) / 'reference', 'reference', self.device, max_batch_size=2)
            with patch.object(self.model, 'forward', side_effect=bounded_forward):
                actual = encode_sharded(self.model, self.tokens, self.lengths, Path(directory) / 'fallback', 'fallback', self.device, max_batch_size=8)
            np.testing.assert_allclose(reference['mean'], actual['mean'], atol=1e-6)

    def test_training_oom_retries_before_optimizer_update(self):
        import reviewmatch.neural as neural
        original = neural.pooled
        def bounded_pooled(model, inputs):
            if len(inputs['input_ids']) > 2:
                raise torch.cuda.OutOfMemoryError('synthetic training capacity limit')
            return original(model, inputs)
        config = {'learning_rate': 0.001, 'epochs': 1, 'microbatch': 4, 'accumulation': 1, 'temperature': 0.1, 'unfreeze_last_layers': 1}
        with tempfile.TemporaryDirectory() as directory:
            reference = copy.deepcopy(self.model)
            reference, a = finetune_encoder(reference, self.tokens, self.lengths, self.tokens, self.lengths, self.pairs, {**config, 'microbatch': 1, 'accumulation': 4}, Path(directory) / 'reference', self.device, 'synthetic')
            actual = copy.deepcopy(self.model)
            with patch.object(neural, 'pooled', side_effect=bounded_pooled):
                actual, b = finetune_encoder(actual, self.tokens, self.lengths, self.tokens, self.lengths, self.pairs, config, Path(directory) / 'fallback', self.device, 'synthetic')
            self.assertEqual(b['microbatch'], 1)
            self.assertEqual(b['effective_optimizer_batch'], 4)
            self.assertEqual(a['loss_history'], b['loss_history'])
            for key, value in reference.state_dict().items():
                self.assertTrue(torch.equal(value, actual.state_dict()[key]), key)

    def test_projection_continuous_and_resumed_are_exact(self):
        rng = np.random.default_rng(10)
        query, products = rng.normal(size=(12, 16)).astype('float32'), rng.normal(size=(12, 16)).astype('float32')
        config = {'learning_rate': 0.001, 'steps': 8, 'batch_size': 4, 'temperature': 0.1}
        with tempfile.TemporaryDirectory() as directory:
            first, a = train_projection(query, products, self.pairs, config, Path(directory) / 'continuous', self.device)
            train_projection(query, products, self.pairs, config, Path(directory) / 'resumed', self.device, stop_after=3)
            second, b = train_projection(query, products, self.pairs, config, Path(directory) / 'resumed', self.device)
            self.assertEqual(a['loss_history'], b['loss_history'])
            for key, value in first.state_dict().items():
                self.assertTrue(torch.equal(value, second.state_dict()[key]))

    def test_bi_encoder_retries_skipped_fp16_update_with_same_rng(self):
        class FirstUpdateOverflow:
            def __init__(self):
                self.calls = 0

            def scale(self, loss):
                return loss

            def unscale_(self, optimizer):
                pass

            def get_scale(self):
                return 2.0 if self.calls == 0 else 1.0

            def step(self, optimizer):
                if self.calls:
                    optimizer.step()

            def update(self):
                self.calls += 1

            def state_dict(self):
                return {"calls": self.calls}

        config = {'learning_rate': 0.001, 'epochs': 1, 'microbatch': 2, 'accumulation': 2, 'temperature': 0.1, 'unfreeze_last_layers': 1}
        arguments = (self.tokens, self.lengths, self.tokens, self.lengths, self.pairs, config)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            plain, expected = finetune_encoder(copy.deepcopy(self.model), *arguments, root / "plain", self.device, "synthetic")
            scaler = FirstUpdateOverflow()
            with patch.object(torch.amp, "GradScaler", return_value=scaler):
                retried, actual = finetune_encoder(copy.deepcopy(self.model), *arguments, root / "retried", self.device, "synthetic")
            self.assertEqual(actual["amp_overflow_retries"], 1)
            self.assertEqual(actual["loss_history"], expected["loss_history"])
            self.assertEqual(scaler.calls, actual["completed_steps"] + 1)
            for key, value in plain.state_dict().items():
                self.assertTrue(torch.equal(value, retried.state_dict()[key]), key)

    def test_encoder_continuous_and_resumed_full_state(self):
        config = {'learning_rate': 0.001, 'epochs': 2, 'microbatch': 2, 'accumulation': 2, 'temperature': 0.1, 'unfreeze_last_layers': 1}
        initial = copy.deepcopy(self.model.state_dict())
        with tempfile.TemporaryDirectory() as directory:
            first = copy.deepcopy(self.model)
            first, a = finetune_encoder(first, self.tokens, self.lengths, self.tokens, self.lengths, self.pairs, config, Path(directory) / 'continuous', self.device, 'synthetic-input')
            second = copy.deepcopy(self.model)
            finetune_encoder(second, self.tokens, self.lengths, self.tokens, self.lengths, self.pairs, config, Path(directory) / 'resumed', self.device, 'synthetic-input', stop_after=1)
            second = copy.deepcopy(self.model)
            second, b = finetune_encoder(second, self.tokens, self.lengths, self.tokens, self.lengths, self.pairs, config, Path(directory) / 'resumed', self.device, 'synthetic-input')
            self.assertTrue(a['complete'] and b['complete'])
            self.assertEqual(a['loss_history'], b['loss_history'])
            for key, value in first.state_dict().items():
                self.assertTrue(torch.equal(value, second.state_dict()[key]), key)
            self.assertTrue(torch.equal(initial['embeddings.word_embeddings.weight'], second.embeddings.word_embeddings.weight))
            self.assertFalse(torch.equal(initial['encoder.layer.1.output.dense.weight'], second.encoder.layer[1].output.dense.weight))
            states = []
            for label in ('continuous', 'resumed'):
                folder = Path(directory) / label
                pointer = json.loads((folder / 'current.json').read_text())
                states.append(torch.load(folder / pointer['file'], map_location='cpu', weights_only=False))
            self.assert_nested_equal(states[0], states[1])

    def test_checkpoint_tamper_and_binding_rejected(self):
        config = {'learning_rate': 0.001, 'steps': 2, 'batch_size': 4, 'temperature': 0.1}
        query = np.ones((12, 16), dtype='float32')
        with tempfile.TemporaryDirectory() as directory:
            train_projection(query, query, self.pairs, config, directory, self.device)
            with self.assertRaises(ValueError):
                checkpoint_read(directory, 'wrong-binding')
            pointer = json.loads((Path(directory) / 'current.json').read_text())
            path = Path(directory) / pointer['file']
            with path.open('ab') as stream:
                stream.write(b'changed')
            with self.assertRaises(ValueError):
                checkpoint_read(directory, 'unused-binding')

    def test_full_synthetic_features_training_evaluation_and_receipts(self):
        from reviewmatch.aws_queue import commit_job, completed_job, evaluate_features, link_feature_cache
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            prep = root / 'prep'
            prep.mkdir()
            qids = [f'TR{i:05}' for i in range(12)]
            item_ids = [f'I{i:05}' for i in range(12)]
            (prep / 'query_ids.json').write_text(json.dumps(qids))
            (prep / 'catalog_ids.json').write_text(json.dumps(item_ids))
            (prep / 'split.json').write_text(json.dumps({'validation_query_ids': qids[8:]}))
            (prep / 'validation_gold.json').write_text(json.dumps(dict(zip(qids, item_ids))))
            np.save(prep / 'train_pairs.npy', self.pairs)
            np.save(prep / 'bm25_top100.npy', np.tile(np.arange(12), (12, 1)))
            features = encode_sharded(self.model, self.tokens, self.lengths, root / 'shared', 'synthetic', self.device)
            link_feature_cache(root / 'shared', root / 'alias')
            np.testing.assert_array_equal(np.load(root / 'alias/mean.npy'), features['mean'])
            metrics = evaluate_features(features['mean'], features['mean'], prep, root / 'result', 'synthetic')
            self.assertEqual(metrics['recall_at_1'], 1)
            commit_job(root / 'result', {'method': 'synthetic'}, metrics)
            self.assertTrue(completed_job(root / 'result', {'method': 'synthetic'}))
            with self.assertRaises(ValueError):
                completed_job(root / 'result', {'method': 'changed'})


if __name__ == '__main__':
    unittest.main()
