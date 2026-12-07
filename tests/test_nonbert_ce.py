import importlib.util
from pathlib import Path
import tempfile
import unittest

import numpy as np

from reviewmatch.text import combine_metadata, combine_metadata_structured
from reviewmatch.token_cache import MODEL_SPECS, REVIEWED, model_files_for, tokenizer_files_for


NEURAL = importlib.util.find_spec("torch") is not None and importlib.util.find_spec("transformers") is not None


class NonBertMetadataAndRegistryTests(unittest.TestCase):
    def test_structured_metadata_preserves_field_boundaries(self):
        item = {"title": "Blue Mug", "store": "Acme", "features": "  Dishwasher safe ", "description": None}
        self.assertEqual(combine_metadata_structured(item), "Title: Blue Mug | Store: Acme | Features: Dishwasher safe")
        self.assertEqual(combine_metadata(item), "Blue Mug\nAcme\n  Dishwasher safe ")
        self.assertEqual(combine_metadata_structured({"title": "", "store": None}), "")
        with self.assertRaises(TypeError):
            combine_metadata_structured({"title": 123})

    def test_reviewed_registry_and_file_specs(self):
        self.assertIn("FacebookAI/roberta-large", REVIEWED)
        self.assertIn("microsoft/deberta-v3-large", REVIEWED)
        self.assertIn("google/electra-large-discriminator", REVIEWED)
        self.assertIn("FacebookAI/xlm-roberta-large", REVIEWED)
        self.assertEqual(tokenizer_files_for("FacebookAI/roberta-large"), ("tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt"))
        self.assertEqual(tokenizer_files_for("microsoft/deberta-v3-large"), ("spm.model", "tokenizer_config.json"))
        self.assertEqual(tokenizer_files_for("google/electra-large-discriminator"), ("tokenizer.json", "tokenizer_config.json", "vocab.txt"))
        self.assertEqual(tokenizer_files_for("FacebookAI/xlm-roberta-large"), ("sentencepiece.bpe.model", "tokenizer.json", "tokenizer_config.json"))
        self.assertIn("model.safetensors", model_files_for("FacebookAI/roberta-large"))
        self.assertIn("pytorch_model.bin", model_files_for("microsoft/deberta-v3-large"))
        self.assertIn("pytorch_model.bin", model_files_for("google/electra-large-discriminator"))
        self.assertIn("model.safetensors", model_files_for("FacebookAI/xlm-roberta-large"))
        self.assertNotIn("pytorch_model.bin", model_files_for("microsoft/deberta-v3-large", weights=False))
        self.assertNotIn("pytorch_model.bin", model_files_for("google/electra-large-discriminator", weights=False))
        for model_id, spec in MODEL_SPECS.items():
            self.assertEqual(len(spec["revision"]), 40, model_id)
            self.assertTrue(spec["training_corpus"], model_id)


@unittest.skipUnless(NEURAL, "torch/transformers are installed only in the neural environment")
class NonBertCrossEncoderTests(unittest.TestCase):
    def _synthetic_roberta_tokens(self, rows=12, width=8, cls_id=0, pad_id=1, sep_id=2):
        rng = np.random.default_rng(7)
        tokens = np.full((rows, width), pad_id, dtype=np.int32)
        lengths = rng.integers(3, width + 1, size=rows).astype(np.int32)
        for row, length in enumerate(lengths):
            tokens[row, 0] = cls_id
            tokens[row, 1 : length - 1] = rng.integers(3, 35, size=length - 2)
            tokens[row, length - 1] = sep_id
        return {"query": tokens, "query_lengths": lengths, "product": tokens, "product_lengths": lengths}

    def test_roberta_double_sep_and_pad_id_one(self):
        import torch
        from reviewmatch.cross_encoder import pair_inputs

        layout = {"query_tokens": 6, "product_tokens": 6, "max_pair_tokens": 12}
        query = np.array([[0, 5, 6, 2, 1, 1]])
        product = np.array([[0, 7, 8, 9, 2, 1]])
        inputs = pair_inputs(query, np.array([4]), product, np.array([5]), [0], [0], layout, sep_id=2, device=torch.device("cpu"), pad_multiple=4, pad_id=1, double_sep=True)
        # <s> 5 6 </s> </s> 7 8 9 </s> <pad> <pad> <pad>
        np.testing.assert_array_equal(inputs["input_ids"].numpy(), [[0, 5, 6, 2, 2, 7, 8, 9, 2, 1, 1, 1]])
        np.testing.assert_array_equal(inputs["attention_mask"].numpy(), [[1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0]])
        # Truncation keeps double </s> between truncated query and product
        short = {"query_tokens": 3, "product_tokens": 3, "max_pair_tokens": 6}
        inputs = pair_inputs(query, np.array([4]), product, np.array([5]), [0], [0], short, sep_id=2, device=torch.device("cpu"), pad_multiple=4, pad_id=1, double_sep=True)
        np.testing.assert_array_equal(inputs["input_ids"].numpy(), [[0, 5, 2, 2, 7, 2, 1, 1]])
        np.testing.assert_array_equal(inputs["attention_mask"].numpy(), [[1, 1, 1, 1, 1, 1, 0, 0]])

    def test_load_encoder_and_forward_across_bert_roberta_deberta(self):
        import torch
        from transformers import BertConfig, BertModel, DebertaV2Config, DebertaV2Model, RobertaConfig, RobertaModel
        from reviewmatch.cross_encoder import CrossEncoder, load_encoder

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            # 1. BERT: keeps pretrained pooler, no pooler_dense, uses token_type_ids
            bert_dir = root / "bert"
            BertModel(BertConfig(vocab_size=40, hidden_size=16, num_hidden_layers=2, num_attention_heads=2, intermediate_size=32, max_position_embeddings=32)).save_pretrained(bert_dir)
            bert_enc = load_encoder(bert_dir)
            bert_ce = CrossEncoder(bert_enc, 0.1)
            self.assertIsNone(bert_ce.pooler_dense)
            self.assertTrue(bert_ce.use_token_type_ids)
            out = bert_ce(torch.tensor([[1, 5, 2, 7, 2]]), torch.ones(1, 5, dtype=torch.long), torch.tensor([[0, 0, 0, 1, 1]]))
            self.assertEqual(out.shape, (1,))

            # 2. RoBERTa (real config: type_vocab_size=1, pad_token_id=1, max_pos=514 -> usable 512)
            rob_dir = root / "roberta"
            RobertaModel(RobertaConfig(vocab_size=40, hidden_size=16, num_hidden_layers=2, num_attention_heads=2, intermediate_size=32, max_position_embeddings=514, pad_token_id=1, type_vocab_size=1), add_pooling_layer=False).save_pretrained(rob_dir)
            rob_enc = load_encoder(rob_dir)
            rob_ce = CrossEncoder(rob_enc, 0.1)
            self.assertIsNotNone(rob_ce.pooler_dense)
            self.assertFalse(rob_ce.use_token_type_ids)
            ids_512 = torch.full((1, 512), 5, dtype=torch.long)
            ids_512[0, 0] = 0
            ids_512[0, -1] = 2
            # Passing token_type_ids with 1s must NOT crash RoBERTa (type_vocab_size=1)
            out_rob = rob_ce(ids_512, torch.ones(1, 512, dtype=torch.long), torch.ones(1, 512, dtype=torch.long))
            self.assertEqual(out_rob.shape, (1,))
            self.assertTrue(torch.isfinite(out_rob).all())

            # 3. DeBERTa-v2/v3 (no pooler, no sdpa, no add_pooling_layer, type_vocab_size=0, grad_ckpt=True)
            deb_dir = root / "deberta"
            DebertaV2Model(DebertaV2Config(vocab_size=40, hidden_size=16, num_hidden_layers=2, num_attention_heads=2, intermediate_size=32, max_position_embeddings=64, type_vocab_size=0)).save_pretrained(deb_dir)
            deb_enc = load_encoder(deb_dir)
            deb_ce = CrossEncoder(deb_enc, 0.1, gradient_checkpointing=True)
            self.assertIsNotNone(deb_ce.pooler_dense)
            self.assertFalse(deb_ce.use_token_type_ids)
            deb_ce.train()
            out_deb = deb_ce(torch.tensor([[1, 5, 2, 7, 2]]), torch.ones(1, 5, dtype=torch.long), torch.tensor([[0, 0, 0, 1, 1]]))
            out_deb.sum().backward()
            grads = [p.grad for p in deb_ce.parameters() if p.requires_grad and p.grad is not None]
            self.assertTrue(len(grads) > 0 and all(torch.isfinite(g).all() for g in grads))

    def test_llrd_param_groups_monotonic_and_weights_only_export(self):
        import torch
        from transformers import RobertaConfig, RobertaModel
        from reviewmatch.cross_encoder import CrossEncoder, build_optimizer_groups, score_candidates, train_cross_encoder
        from reviewmatch.neural import load_weights_only

        cfg = RobertaConfig(vocab_size=40, hidden_size=16, num_hidden_layers=2, num_attention_heads=2, intermediate_size=32, max_position_embeddings=64, pad_token_id=1, type_vocab_size=1)
        make = lambda: CrossEncoder(RobertaModel(cfg, add_pooling_layer=False), 0.1)
        model = make()
        groups = build_optimizer_groups(model, learning_rate=1e-3, weight_decay=0.01, layer_decay=0.8)
        lrs = sorted({round(g["lr"], 8) for g in groups}, reverse=True)
        # depth 0 (head/pooler_dense), depth 1 (layer 1), depth 2 (layer 0), depth 3 (embeddings)
        self.assertEqual(lrs, [round(1e-3 * (0.8 ** d), 8) for d in range(4)])

        tokens = self._synthetic_roberta_tokens()
        layout = {"query_tokens": 8, "product_tokens": 8, "max_pair_tokens": 16}
        train_groups = {"query_rows": np.arange(4), "gold_rows": np.arange(4, 8), "negative_pool": np.array([[8, 9, 10], [9, 10, 11], [8, 10, 11], [8, 9, 11]])}
        train_cfg = {"learning_rate": 1e-3, "epochs": 2, "negatives": 2, "queries_per_update": 2, "microbatch_queries": 1,
                     "warmup_fraction": 0.1, "weight_decay": 0.01, "dropout": 0.1, "layer_decay": 0.9, "keep_checkpoints": 1,
                     "weights_only_dtype": "bf16"}
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            torch.manual_seed(3)
            trained, receipt = train_cross_encoder(make(), tokens, train_groups, train_cfg, layout, sep_id=2, output=root / "ckpt", device=torch.device("cpu"), binding="rob", pad_id=1, double_sep=True)
            self.assertTrue(receipt["complete"])
            # keep_checkpoints=1 retains only 1 state_*.pt file across 2 epochs
            state_files = list((root / "ckpt").glob("state_*.pt"))
            self.assertEqual(len(state_files), 1)
            # weights_only.pt exists, has no optimizer, and reloads cleanly
            w_path = root / "ckpt" / "weights_only.pt"
            self.assertTrue(w_path.exists())
            self.assertEqual(receipt["weights_only"]["dtype"], "bf16")
            self.assertLess(w_path.stat().st_size, state_files[0].stat().st_size)
            reloaded = make().eval()
            w_state = load_weights_only(w_path, reloaded)
            self.assertTrue(w_state["weights_only"] and "optimizer" not in w_state)
            scores_orig, _ = score_candidates(trained.eval(), tokens, np.arange(3), np.array([[5, 6], [6, 7], [7, 8]]), layout, sep_id=2, output=root / "s1", identity="s1", device=torch.device("cpu"), pad_id=1, double_sep=True)
            scores_reloaded, _ = score_candidates(reloaded, tokens, np.arange(3), np.array([[5, 6], [6, 7], [7, 8]]), layout, sep_id=2, output=root / "s2", identity="s2", device=torch.device("cpu"), pad_id=1, double_sep=True)
            np.testing.assert_allclose(scores_orig, scores_reloaded, rtol=2e-2, atol=2e-2)

    def test_deberta_training_and_resume_exact_with_grad_ckpt(self):
        import torch
        from transformers import DebertaV2Config, DebertaV2Model
        from reviewmatch.cross_encoder import CrossEncoder, train_cross_encoder

        cfg = DebertaV2Config(vocab_size=40, hidden_size=16, num_hidden_layers=2, num_attention_heads=2, intermediate_size=32, max_position_embeddings=64, type_vocab_size=0)
        make = lambda: CrossEncoder(DebertaV2Model(cfg), 0.1, gradient_checkpointing=True)
        tokens = self._synthetic_roberta_tokens(cls_id=1, pad_id=0, sep_id=2)
        layout = {"query_tokens": 8, "product_tokens": 8, "max_pair_tokens": 15}
        train_groups = {"query_rows": np.arange(4), "gold_rows": np.arange(4, 8), "negative_pool": np.array([[8, 9, 10], [9, 10, 11], [8, 10, 11], [8, 9, 11]])}
        train_cfg = {"learning_rate": 1e-3, "epochs": 1, "negatives": 2, "queries_per_update": 2, "microbatch_queries": 1,
                     "warmup_fraction": 0.1, "weight_decay": 0.01, "dropout": 0.1, "layer_decay": 0.9, "keep_checkpoints": 1,
                     "deterministic_warn_only": True}
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            torch.manual_seed(1)
            first, a = train_cross_encoder(make(), tokens, train_groups, train_cfg, layout, sep_id=2, output=root / "cont", device=torch.device("cpu"), binding="deb")
            torch.manual_seed(1)
            train_cross_encoder(make(), tokens, train_groups, train_cfg, layout, sep_id=2, output=root / "res", device=torch.device("cpu"), binding="deb", stop_after=1)
            torch.manual_seed(9)
            second, b = train_cross_encoder(make(), tokens, train_groups, train_cfg, layout, sep_id=2, output=root / "res", device=torch.device("cpu"), binding="deb")
            self.assertEqual(a["loss_history"], b["loss_history"])
            for k, v in first.state_dict().items():
                self.assertTrue(torch.equal(v, second.state_dict()[k]), k)

    def test_validate_plan_supports_double_sep_and_nonbert_fields(self):
        from reviewmatch.ce_queue import validate_plan

        base_trial = {"id": "p3_roberta", "tier": "core", "learning_rate": 1.5e-5, "epochs": 2, "negatives": 7,
                      "queries_per_update": 16, "microbatch_queries": 4, "warmup_fraction": 0.1, "weight_decay": 0.01,
                      "dropout": 0.1, "layer_decay": 0.9, "keep_checkpoints": 1, "gradient_checkpointing": False}
        rob_plan = {"model_id": "FacebookAI/roberta-large", "revision": REVIEWED["FacebookAI/roberta-large"],
                    "max_session_seconds": 3600, "reserve_seconds": 300,
                    "input": {"variant": "balanced256", "query_tokens": 256, "product_tokens": 256, "max_pair_tokens": 512, "double_sep": True},
                    "trials": [base_trial]}
        self.assertEqual(len(validate_plan(rob_plan)), 1)
        deb_plan = {**rob_plan, "model_id": "microsoft/deberta-v3-large", "revision": REVIEWED["microsoft/deberta-v3-large"],
                    "input": {"variant": "balanced256", "query_tokens": 256, "product_tokens": 256, "max_pair_tokens": 511, "double_sep": False}}
        self.assertEqual(len(validate_plan(deb_plan)), 1)
        bad_len = {**rob_plan, "input": {**rob_plan["input"], "max_pair_tokens": 511}}
        with self.assertRaises(ValueError):
            validate_plan(bad_len)
        bad_llrd = {**rob_plan, "trials": [{**base_trial, "layer_decay": 1.2}]}
        with self.assertRaises(ValueError):
            validate_plan(bad_llrd)

    def test_dynamic_token_budget_batching_and_sorted_microbatch_training(self):
        import torch
        from transformers import RobertaConfig, RobertaModel
        from reviewmatch.cross_encoder import CrossEncoder, dynamic_pair_batches, score_candidates, train_cross_encoder

        # Longest-first token_budget packs more short pairs into a single batch than long pairs
        lengths = np.array([500, 500, 120, 120, 120, 120, 120, 120])
        batches = dynamic_pair_batches(lengths, max_pairs=8, token_budget=1024, pad_multiple=8)
        self.assertEqual(len(batches), 2)
        self.assertEqual(len(batches[0]), 2)  # 2 * 504 = 1008 <= 1024
        self.assertEqual(len(batches[1]), 6)  # 6 * 120 = 720 <= 1024

        cfg = RobertaConfig(vocab_size=40, hidden_size=16, num_hidden_layers=2, num_attention_heads=2, intermediate_size=32, max_position_embeddings=64, pad_token_id=1, type_vocab_size=1)
        make = lambda: CrossEncoder(RobertaModel(cfg, add_pooling_layer=False), 0.1)
        tokens = self._synthetic_roberta_tokens(rows=12, width=10)
        layout = {"query_tokens": 10, "product_tokens": 10, "max_pair_tokens": 20}
        model = make().eval()
        queries, cands = np.arange(4), np.array([[4, 5, 6], [5, 6, 7], [6, 7, 8], [7, 8, 9]])
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            fixed, _ = score_candidates(model, tokens, queries, cands, layout, sep_id=2, output=root / "fixed", identity="f", device=torch.device("cpu"), pairs_per_batch=2, pad_id=1, double_sep=True)
            dyn, _ = score_candidates(model, tokens, queries, cands, layout, sep_id=2, output=root / "dyn", identity="d", device=torch.device("cpu"), pairs_per_batch=8, pad_id=1, double_sep=True, token_budget=64)
            np.testing.assert_allclose(fixed, dyn, rtol=1e-5, atol=1e-6)

            train_groups = {"query_rows": np.arange(4), "gold_rows": np.arange(4, 8), "negative_pool": np.array([[8, 9, 10], [9, 10, 11], [8, 10, 11], [8, 9, 11]])}
            t_cfg = {"learning_rate": 1e-3, "epochs": 1, "negatives": 2, "queries_per_update": 4, "microbatch_queries": 2,
                     "sort_update_queries": True, "warmup_fraction": 0.1, "weight_decay": 0.01, "dropout": 0.1}
            torch.manual_seed(5)
            m1, r1 = train_cross_encoder(make(), tokens, train_groups, t_cfg, layout, sep_id=2, output=root / "t1", device=torch.device("cpu"), binding="s", pad_id=1, double_sep=True)
            torch.manual_seed(5)
            m2, r2 = train_cross_encoder(make(), tokens, train_groups, t_cfg, layout, sep_id=2, output=root / "t2", device=torch.device("cpu"), binding="s", pad_id=1, double_sep=True)
            self.assertEqual(r1["loss_history"], r2["loss_history"])
            for k, v in m1.state_dict().items():
                self.assertTrue(torch.equal(v, m2.state_dict()[k]), k)

    def test_seed_everything_default_deterministic_true(self):
        import torch
        from reviewmatch.artifacts import seed_everything

        receipt = seed_everything(42)
        self.assertTrue(receipt["deterministic"])
        self.assertFalse(receipt["deterministic_warn_only"])
        self.assertTrue(torch.are_deterministic_algorithms_enabled())
        self.assertTrue(torch.backends.cudnn.deterministic)

    def test_seed_everything_deterministic_false(self):
        import torch
        from reviewmatch.artifacts import seed_everything

        try:
            receipt = seed_everything(42, warn_only=True, deterministic=False)
            self.assertFalse(receipt["deterministic"])
            self.assertFalse(receipt["deterministic_warn_only"])
            self.assertFalse(torch.are_deterministic_algorithms_enabled())
            self.assertFalse(torch.backends.cudnn.deterministic)
        finally:
            seed_everything(42, deterministic=True)

    def test_train_cross_encoder_records_deterministic_in_receipt(self):
        import torch
        from transformers import DebertaV2Config, DebertaV2Model
        from reviewmatch.artifacts import seed_everything
        from reviewmatch.cross_encoder import CrossEncoder, train_cross_encoder

        cfg = DebertaV2Config(vocab_size=40, hidden_size=16, num_hidden_layers=2, num_attention_heads=2, intermediate_size=32, max_position_embeddings=64, type_vocab_size=0)
        model = CrossEncoder(DebertaV2Model(cfg), 0.1, gradient_checkpointing=True)
        tokens = self._synthetic_roberta_tokens(cls_id=1, pad_id=0, sep_id=2)
        layout = {"query_tokens": 8, "product_tokens": 8, "max_pair_tokens": 15}
        train_groups = {"query_rows": np.arange(2), "gold_rows": np.arange(2, 4), "negative_pool": np.array([[8, 9, 10], [9, 10, 11]])}
        train_cfg = {"learning_rate": 1e-3, "epochs": 1, "negatives": 2, "queries_per_update": 2, "microbatch_queries": 1,
                     "warmup_fraction": 0.1, "weight_decay": 0.01, "dropout": 0.1, "layer_decay": 0.9, "keep_checkpoints": 1,
                     "deterministic": False}
        try:
            with tempfile.TemporaryDirectory() as directory:
                _, receipt = train_cross_encoder(model, tokens, train_groups, train_cfg, layout, sep_id=2, output=Path(directory) / "ckpt", device=torch.device("cpu"), binding="deb_nodet")
                self.assertFalse(receipt["deterministic"])
                self.assertFalse(torch.are_deterministic_algorithms_enabled())
        finally:
            seed_everything(42, deterministic=True)

    def test_electra_and_xlm_roberta_cpu_smoke_llrd_train_resume_reload(self):
        import torch
        from transformers import ElectraConfig, ElectraModel, XLMRobertaConfig, XLMRobertaModel
        from reviewmatch.ce_queue import validate_plan
        from reviewmatch.cross_encoder import (
            CrossEncoder,
            build_optimizer_groups,
            load_encoder,
            score_candidates,
            train_cross_encoder,
        )
        from reviewmatch.neural import load_weights_only

        # 1. ELECTRA (no pooler, _supports_sdpa=False, type_vocab_size=2, pad=0, double_sep=False)
        el_cfg = ElectraConfig(
            vocab_size=40, embedding_size=16, hidden_size=16, num_hidden_layers=2,
            num_attention_heads=2, intermediate_size=32, max_position_embeddings=64,
            type_vocab_size=2, pad_token_id=0,
        )
        # 2. XLM-RoBERTa (add_pooling_layer=False, _supports_sdpa=True, type_vocab_size=1, pad=1, double_sep=True)
        xr_cfg = XLMRobertaConfig(
            vocab_size=40, hidden_size=16, num_hidden_layers=2,
            num_attention_heads=2, intermediate_size=32, max_position_embeddings=66,
            type_vocab_size=1, pad_token_id=1, bos_token_id=0, eos_token_id=2,
        )

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            el_dir, xr_dir = root / "electra", root / "xlmr"
            ElectraModel(el_cfg).save_pretrained(el_dir)
            XLMRobertaModel(xr_cfg, add_pooling_layer=False).save_pretrained(xr_dir)

            el_ce = CrossEncoder(load_encoder(el_dir), 0.1)
            self.assertIsNotNone(el_ce.pooler_dense)
            self.assertTrue(el_ce.use_token_type_ids)
            el_lrs = sorted({round(g["lr"], 8) for g in build_optimizer_groups(el_ce, 1e-3, 0.01, 0.8)}, reverse=True)
            self.assertEqual(el_lrs, [round(1e-3 * (0.8 ** d), 8) for d in range(4)])

            xr_ce = CrossEncoder(load_encoder(xr_dir), 0.1)
            self.assertIsNotNone(xr_ce.pooler_dense)
            self.assertFalse(xr_ce.use_token_type_ids)
            xr_lrs = sorted({round(g["lr"], 8) for g in build_optimizer_groups(xr_ce, 1e-3, 0.01, 0.8)}, reverse=True)
            self.assertEqual(xr_lrs, [round(1e-3 * (0.8 ** d), 8) for d in range(4)])

            train_groups = {"query_rows": np.arange(4), "gold_rows": np.arange(4, 8), "negative_pool": np.array([[8, 9, 10], [9, 10, 11], [8, 10, 11], [8, 9, 11]])}
            train_cfg = {"learning_rate": 1e-3, "epochs": 2, "negatives": 2, "queries_per_update": 2, "microbatch_queries": 1,
                         "warmup_fraction": 0.1, "weight_decay": 0.01, "dropout": 0.1, "layer_decay": 0.9,
                         "keep_checkpoints": 1, "weights_only_dtype": "bf16"}

            # ELECTRA train + resume exact match + bf16 weights_only reload
            el_tok = self._synthetic_roberta_tokens(cls_id=1, pad_id=0, sep_id=2)
            el_layout = {"query_tokens": 8, "product_tokens": 8, "max_pair_tokens": 15}
            torch.manual_seed(11)
            el_m1, el_r1 = train_cross_encoder(CrossEncoder(load_encoder(el_dir), 0.1), el_tok, train_groups, train_cfg, el_layout, sep_id=2, output=root / "el_cont", device=torch.device("cpu"), binding="el", pad_id=0, double_sep=False)
            torch.manual_seed(11)
            train_cross_encoder(CrossEncoder(load_encoder(el_dir), 0.1), el_tok, train_groups, train_cfg, el_layout, sep_id=2, output=root / "el_res", device=torch.device("cpu"), binding="el", pad_id=0, double_sep=False, stop_after=1)
            torch.manual_seed(99)
            el_m2, el_r2 = train_cross_encoder(CrossEncoder(load_encoder(el_dir), 0.1), el_tok, train_groups, train_cfg, el_layout, sep_id=2, output=root / "el_res", device=torch.device("cpu"), binding="el", pad_id=0, double_sep=False)
            self.assertEqual(el_r1["loss_history"], el_r2["loss_history"])
            el_reloaded = CrossEncoder(load_encoder(el_dir), 0.1).eval()
            load_weights_only(root / "el_cont/weights_only.pt", el_reloaded)
            s_a, _ = score_candidates(el_m1.eval(), el_tok, np.arange(3), np.array([[5, 6], [6, 7], [7, 8]]), el_layout, sep_id=2, output=root / "el_s1", identity="el1", device=torch.device("cpu"), pad_id=0, double_sep=False)
            s_b, _ = score_candidates(el_reloaded, el_tok, np.arange(3), np.array([[5, 6], [6, 7], [7, 8]]), el_layout, sep_id=2, output=root / "el_s2", identity="el2", device=torch.device("cpu"), pad_id=0, double_sep=False)
            np.testing.assert_allclose(s_a, s_b, rtol=2e-2, atol=2e-2)

            # XLM-RoBERTa train + bf16 weights_only reload (double_sep=True, pad_id=1)
            xr_tok = self._synthetic_roberta_tokens(cls_id=0, pad_id=1, sep_id=2)
            xr_layout = {"query_tokens": 8, "product_tokens": 8, "max_pair_tokens": 16}
            torch.manual_seed(13)
            xr_m1, xr_r1 = train_cross_encoder(CrossEncoder(load_encoder(xr_dir), 0.1), xr_tok, train_groups, train_cfg, xr_layout, sep_id=2, output=root / "xr_cont", device=torch.device("cpu"), binding="xr", pad_id=1, double_sep=True)
            self.assertTrue(xr_r1["complete"])
            xr_reloaded = CrossEncoder(load_encoder(xr_dir), 0.1).eval()
            load_weights_only(root / "xr_cont/weights_only.pt", xr_reloaded)
            xs_a, _ = score_candidates(xr_m1.eval(), xr_tok, np.arange(3), np.array([[5, 6], [6, 7], [7, 8]]), xr_layout, sep_id=2, output=root / "xr_s1", identity="xr1", device=torch.device("cpu"), pad_id=1, double_sep=True)
            xs_b, _ = score_candidates(xr_reloaded, xr_tok, np.arange(3), np.array([[5, 6], [6, 7], [7, 8]]), xr_layout, sep_id=2, output=root / "xr_s2", identity="xr2", device=torch.device("cpu"), pad_id=1, double_sep=True)
            np.testing.assert_allclose(xs_a, xs_b, rtol=2e-2, atol=2e-2)

            # Validate full P4 plans against ce_queue.validate_plan
            base_trial = {"id": "p4_t", "tier": "core", "learning_rate": 1.5e-5, "epochs": 2, "negatives": 7,
                          "queries_per_update": 16, "microbatch_queries": 2, "warmup_fraction": 0.1, "weight_decay": 0.01,
                          "dropout": 0.1, "layer_decay": 0.9, "keep_checkpoints": 1, "gradient_checkpointing": False}
            el_plan = {"model_id": "google/electra-large-discriminator", "revision": REVIEWED["google/electra-large-discriminator"],
                       "max_session_seconds": 3600, "reserve_seconds": 300,
                       "input": {"variant": "balanced256", "query_tokens": 256, "product_tokens": 256, "max_pair_tokens": 511, "double_sep": False},
                       "trials": [base_trial]}
            xr_plan = {"model_id": "FacebookAI/xlm-roberta-large", "revision": REVIEWED["FacebookAI/xlm-roberta-large"],
                       "max_session_seconds": 3600, "reserve_seconds": 300,
                       "input": {"variant": "balanced256", "query_tokens": 256, "product_tokens": 256, "max_pair_tokens": 512, "double_sep": True},
                       "trials": [base_trial]}
            self.assertEqual(len(validate_plan(el_plan)), 1)
            self.assertEqual(len(validate_plan(xr_plan)), 1)


if __name__ == "__main__":
    unittest.main()
