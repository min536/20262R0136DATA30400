"""CPU unit tests for P3-B 2k continuation path, LR schedule (250 updates), save_final_optimizer=False, and ce_queue H2 scoring."""

import argparse
import importlib.util
from pathlib import Path
import tempfile
import unittest

import numpy as np


NEURAL = importlib.util.find_spec("torch") is not None and importlib.util.find_spec("transformers") is not None


@unittest.skipUnless(NEURAL, "torch/transformers are installed only in the neural environment")
class P3B2kContinueTests(unittest.TestCase):
    def _synthetic_tokens(self, rows=260, width=6, cls_id=1, pad_id=0, sep_id=2):
        rng = np.random.default_rng(20261206)
        tokens = np.full((rows, width), pad_id, dtype=np.int32)
        lengths = rng.integers(3, width + 1, size=rows).astype(np.int32)
        for row, length in enumerate(lengths):
            tokens[row, 0] = cls_id
            tokens[row, 1 : length - 1] = rng.integers(3, 35, size=length - 2)
            tokens[row, length - 1] = sep_id
        return {"query": tokens, "query_lengths": lengths, "product": tokens, "product_lengths": lengths}

    def _make_tiny_deberta(self):
        from transformers import DebertaV2Config, DebertaV2Model
        from reviewmatch.cross_encoder import CrossEncoder

        cfg = DebertaV2Config(
            vocab_size=40,
            hidden_size=16,
            num_hidden_layers=2,
            num_attention_heads=2,
            intermediate_size=32,
            max_position_embeddings=32,
            type_vocab_size=0,
        )
        return CrossEncoder(DebertaV2Model(cfg), dropout=0.1, gradient_checkpointing=True)

    def _build_finished_parent_checkpoint(self, ckpt_dir: Path, model, old_lr=1.5e-5, layer_decay=0.9, parent_step=2000):
        """Simulate the exact finished P3-B step-2000 checkpoint (lr=0.0, initial_lr=old_lr*0.9^d, populated AdamW state, scheduler last_epoch=2000)."""
        import torch
        from reviewmatch.cross_encoder import build_optimizer_groups, schedule
        from reviewmatch.data import sha256_file
        from reviewmatch.neural import capture_rng, checkpoint_write, save_weights_only

        groups = build_optimizer_groups(model, learning_rate=old_lr, weight_decay=0.01, layer_decay=layer_decay)
        opt = torch.optim.AdamW(groups, lr=old_lr)
        sched = torch.optim.lr_scheduler.LambdaLR(opt, schedule(parent_step, 0.1))
        # Take one real backward/step so AdamW state buffers (exp_avg, exp_avg_sq, step) are populated, then fast-forward scheduler to end (lr=0.0)
        ids = torch.tensor([[1, 5, 2, 7, 2]], dtype=torch.long)
        mask = torch.ones_like(ids)
        types = torch.tensor([[0, 0, 0, 1, 1]], dtype=torch.long)
        opt.zero_grad()
        model.train()
        loss = (model(ids, mask, types) ** 2).sum()
        loss.backward()
        opt.step()
        for _ in range(parent_step):
            sched.step()
        # Verify the exact trap condition Claude §28 confirmed: saved lr==0.0, initial_lr==old_lr*0.9^d, non-empty state
        self.assertTrue(all(g["lr"] == 0.0 for g in opt.param_groups))
        self.assertGreater(len(opt.state), 0)
        self.assertEqual(sched.last_epoch, parent_step)

        state_path = checkpoint_write(
            ckpt_dir,
            {
                "binding": "parent_binding",
                "step": parent_step,
                "model": model.state_dict(),
                "optimizer": opt.state_dict(),
                "scheduler": sched.state_dict(),
                "scaler": torch.amp.GradScaler("cuda", enabled=False).state_dict(),
                "rng": capture_rng(),
                "history": [0.5],
                "actual_microbatch": 4,
                "seconds": 100.0,
                "overflow_retries": 0,
            },
            keep=1,
        )
        w_meta = save_weights_only(ckpt_dir / "weights_only.pt", model, parent_step, "parent_binding", dtype_name="bf16")
        return state_path, sha256_file(state_path), ckpt_dir / "weights_only.pt", w_meta["sha256"]

    def test_deberta_continue_250_updates_exact_lr_no_leak_and_save_final_optimizer_false(self):
        """Claude §28 + §30 unit test on the REAL continue_from + train_cross_encoder path across all 250 updates."""
        import torch
        from reviewmatch.ce_queue import load_continue_model, resolve_continue_checkpoint
        from reviewmatch.cross_encoder import build_optimizer_groups, train_cross_encoder
        from reviewmatch.data import sha256_file
        from reviewmatch.artifacts import read_json

        tokens = self._synthetic_tokens(rows=260, width=6)
        layout = {"query_tokens": 6, "product_tokens": 6, "max_pair_tokens": 11}
        # 250 queries / 2 queries_per_update = 125 updates/epoch x 2 epochs = EXACT 250 updates (same schedule as 2k!)
        n_q = 250
        train_groups = {
            "query_rows": np.arange(n_q, dtype=np.int32),
            "gold_rows": np.arange(n_q, dtype=np.int32),
            "negative_pool": np.stack([(np.arange(n_q) + 1) % n_q, (np.arange(n_q) + 2) % n_q], axis=1).astype(np.int32),
        }
        new_lr = 7.5e-6
        old_lr = 1.5e-5
        layer_decay = 0.9

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            parent_dir = root / "parent" / "p3b_deberta_v3_large_q256" / "checkpoint"
            torch.manual_seed(11)
            parent_model = self._make_tiny_deberta()
            parent_state_path, parent_sha, parent_w_path, parent_w_sha = self._build_finished_parent_checkpoint(
                parent_dir, parent_model, old_lr=old_lr, layer_decay=layer_decay, parent_step=2000
            )
            parent_weights_before = {k: v.detach().clone() for k, v in parent_model.state_dict().items()}

            # Resolve and load ONLY model weights via real ce_queue continue_from helpers
            spec = {
                "glob": "**/p3b_deberta_v3_large_q256/checkpoint/state_00002000_*.pt",
                "sha256": parent_sha,
                "step": 2000,
                "fallback_glob": "**/p3b_deberta_v3_large_q256/checkpoint/weights_only.pt",
                "fallback_sha256": parent_w_sha,
                "split_sha256": "dummy_split_sha",
            }
            resolved = resolve_continue_checkpoint(spec, root / "parent")
            self.assertFalse(resolved["weights_only_fallback"])
            self.assertEqual(resolved["sha256"], parent_sha)

            torch.manual_seed(99)  # different random init before loading parent weights
            student = self._make_tiny_deberta()
            meta = load_continue_model(student, resolved)
            self.assertEqual(meta["step"], 2000)
            self.assertEqual(meta["sha256"], parent_sha)
            for k, v in parent_weights_before.items():
                self.assertTrue(torch.equal(student.state_dict()[k], v), f"Parent weight mismatch on {k}")

            # Expected per-group base LRs for new_lr=7.5e-6, layer_decay=0.9
            expected_base_lrs = [g["lr"] for g in build_optimizer_groups(student, new_lr, 0.01, layer_decay=layer_decay)]
            old_base_lrs = [g["lr"] for g in build_optimizer_groups(student, old_lr, 0.01, layer_decay=layer_decay)]

            recorded = {}

            def debug_hook(phase, step, optimizer, scheduler, model):
                if phase == "init":
                    recorded["init_initial_lrs"] = [g["initial_lr"] for g in optimizer.param_groups]
                    recorded["init_opt_state_len"] = len(optimizer.state)
                    recorded["init_last_epoch"] = scheduler.last_epoch
                elif phase == "update" and step in (1, 25, 250):
                    recorded[f"update_{step}_lrs"] = [g["lr"] for g in optimizer.param_groups]
                    recorded[f"update_{step}_initial_lrs"] = [g["initial_lr"] for g in optimizer.param_groups]

            train_cfg = {
                "learning_rate": new_lr,
                "layer_decay": layer_decay,
                "epochs": 2,
                "negatives": 1,
                "queries_per_update": 2,
                "microbatch_queries": 2,
                "warmup_fraction": 0.1,
                "weight_decay": 0.01,
                "dropout": 0.1,
                "keep_checkpoints": 1,
                "save_final_optimizer": False,
                "weights_only_dtype": "bf16",
                "checkpoint_seconds": 3600,
                "deterministic": False,
                "deterministic_warn_only": True,
            }
            out_ckpt = root / "run_2k" / "checkpoint"
            trained, receipt = train_cross_encoder(
                student, tokens, train_groups, train_cfg, layout, sep_id=2,
                output=out_ckpt, device=torch.device("cpu"), binding="2k_binding",
                seed=42, on_step_debug=debug_hook,
            )

            # 1. Verify init initial_lr == 7.5e-6 * 0.9^depth (NOT 1.5e-5 * 0.9^depth!) and empty AdamW state
            self.assertEqual(recorded["init_opt_state_len"], 0)
            self.assertEqual(recorded["init_last_epoch"], 0)
            np.testing.assert_allclose(recorded["init_initial_lrs"], expected_base_lrs, rtol=1e-12, atol=1e-15)
            self.assertFalse(np.allclose(recorded["init_initial_lrs"], old_base_lrs))

            # 2. Verify exact schedule(250, 0.1) at updates 1 (1/25), 25 (1.0), and 250 (1/225) for EVERY param group
            np.testing.assert_allclose(recorded["update_1_lrs"], [lr * (1.0 / 25.0) for lr in expected_base_lrs], rtol=1e-12, atol=1e-15)
            np.testing.assert_allclose(recorded["update_25_lrs"], [lr * 1.0 for lr in expected_base_lrs], rtol=1e-12, atol=1e-15)
            np.testing.assert_allclose(recorded["update_250_lrs"], [lr * (1.0 / 225.0) for lr in expected_base_lrs], rtol=1e-12, atol=1e-15)
            np.testing.assert_allclose(recorded["update_250_initial_lrs"], expected_base_lrs, rtol=1e-12, atol=1e-15)

            # 3. Verify weights actually updated (> 0) and losses are all finite
            self.assertTrue(receipt["complete"])
            self.assertEqual(receipt["completed_steps"], 250)
            self.assertTrue(all(np.isfinite(receipt["loss_history"])))
            total_l2_delta = sum(
                float((trained.state_dict()[k].float() - parent_weights_before[k].float()).pow(2).sum())
                for k in parent_weights_before
                if parent_weights_before[k].is_floating_point()
            ) ** 0.5
            self.assertGreater(total_l2_delta, 0.0)

            # 4. Verify save_final_optimizer=False: epoch 1 end (step 125) full state exists, step 250 full state does NOT exist,
            #    weights_only.pt exists and checkpoint_sha256 points to weights_only.pt!
            state_125 = list(out_ckpt.glob("state_00000125_*.pt"))
            state_250 = list(out_ckpt.glob("state_00000250_*.pt"))
            self.assertEqual(len(state_125), 1, "Epoch 1 end full checkpoint (step 125) must be preserved for crash recovery")
            self.assertEqual(len(state_250), 0, "Final step 250 must NOT dump full optimizer state when save_final_optimizer=False")
            self.assertEqual(read_json(out_ckpt / "current.json")["step"], 125)

            w_out = out_ckpt / "weights_only.pt"
            self.assertTrue(w_out.exists())
            self.assertTrue(receipt["final_checkpoint_weights_only"])
            self.assertEqual(receipt["checkpoint_sha256"], sha256_file(w_out))
            self.assertEqual(receipt["checkpoint_sha256"], receipt["weights_only"]["sha256"])

            # 5. Verify fallback to weights_only.pt when state_00002000_*.pt is removed
            parent_state_path.unlink()
            resolved_fb = resolve_continue_checkpoint(spec, root / "parent")
            self.assertTrue(resolved_fb["weights_only_fallback"])
            self.assertEqual(resolved_fb["sha256"], parent_w_sha)
            fb_student = self._make_tiny_deberta()
            fb_meta = load_continue_model(fb_student, resolved_fb)
            self.assertTrue(fb_meta["weights_only_fallback"])
            for k, v in parent_weights_before.items():
                if v.is_floating_point():
                    torch.testing.assert_close(fb_student.state_dict()[k], v, rtol=2e-2, atol=2e-2)

    def test_ce_queue_end_to_end_continue_weights_only_and_h2_scoring(self):
        """Full ce_queue.run(--dev-only) verifying binding records parent/split SHA, H2 scoring validates weights_only.pt,
        tampering fails verification, and resuming after step 250 does NOT re-train."""
        import torch
        from transformers import BertConfig, BertModel, BertTokenizerFast
        from reviewmatch.artifacts import read_json, write_json
        from reviewmatch.ce_queue import run as ce_queue_run
        from reviewmatch.cross_encoder import CrossEncoder
        from reviewmatch.data import sha256_file
        from reviewmatch.preparation import digest_object
        from reviewmatch.token_cache import REVIEWED, model_files_for

        model_id = "google-bert/bert-base-uncased"
        revision = REVIEWED[model_id]

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)

            # 1. Stage tiny real BertModel + BertTokenizerFast satisfying validate_model & verify_tokens
            model_dir = root / "model_staged"
            model_dir.mkdir()
            vocab = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "mug", "blue", "cup", "tea", "coffee", "lid"]
            (model_dir / "vocab.txt").write_text("\n".join(vocab) + "\n", encoding="utf-8")
            fast_tok = BertTokenizerFast(vocab_file=str(model_dir / "vocab.txt"))
            fast_tok.save_pretrained(model_dir)
            bert_cfg = BertConfig(vocab_size=len(vocab), hidden_size=16, num_hidden_layers=2, num_attention_heads=2, intermediate_size=32, max_position_embeddings=32)
            tiny_bert = BertModel(bert_cfg)
            tiny_bert.save_pretrained(model_dir, safe_serialization=True)
            req_files = model_files_for(model_id, weights=True)
            model_file_hashes = {name: sha256_file(model_dir / name) for name in req_files}
            write_json(model_dir / "provenance.json", {"model_id": model_id, "revision": revision, "files": model_file_hashes})

            # 2. Build tiny token cache matching verify_tokens
            tokens_dir = root / "tokens"
            (tokens_dir / "balanced256").mkdir(parents=True)
            q_tok = np.array([[2, 4, 5, 3, 0, 0] for _ in range(12)], dtype=np.int32)
            q_len = np.full(12, 4, dtype=np.int32)
            c_tok = np.array([[2, 6, 7, 8, 3, 0] for _ in range(12)], dtype=np.int32)
            c_len = np.full(12, 5, dtype=np.int32)
            np.save(tokens_dir / "balanced256" / "queries.npy", q_tok, allow_pickle=False)
            np.save(tokens_dir / "balanced256" / "queries_lengths.npy", q_len, allow_pickle=False)
            np.save(tokens_dir / "balanced256" / "catalog.npy", c_tok, allow_pickle=False)
            np.save(tokens_dir / "balanced256" / "catalog_lengths.npy", c_len, allow_pickle=False)
            v_files = {
                name: sha256_file(tokens_dir / "balanced256" / name)
                for name in ("queries.npy", "queries_lengths.npy", "catalog.npy", "catalog_lengths.npy")
            }
            cache_id = digest_object({"v": v_files})
            write_json(
                tokens_dir / "manifest.json",
                {
                    "complete": True,
                    "cache_identity": cache_id,
                    "model": {"model_id": model_id, "revision": revision, "files": model_file_hashes},
                    "variants": {"balanced256": {"files": v_files}},
                    "artifact_sha256": {f"balanced256/{k}": v for k, v in v_files.items()},
                },
            )

            # 3. Build tiny prepared folder with split_sha256 (candidate_depth=10 so hits_at_10 exists)
            prep_dir = root / "prepared"
            prep_dir.mkdir()
            split_path = prep_dir / "split_h1_h2.json"
            write_json(split_path, {"seed": 20261206, "h1": [0, 1, 2, 3], "h2": [4, 5, 6, 7]})
            split_sha = sha256_file(split_path)
            cand_row = np.arange(10, dtype=np.int32)
            arrs = {
                "train_query_rows": np.array([0, 1, 2, 3], dtype=np.int32),
                "train_gold_rows": np.array([0, 1, 2, 3], dtype=np.int32),
                "train_negative_pool": np.array([[4, 5], [5, 6], [6, 7], [7, 8]], dtype=np.int32),
                "dev_query_rows": np.array([4, 5, 6, 7], dtype=np.int32),
                "dev_gold_rows": np.array([4, 5, 6, 7], dtype=np.int32),
                "dev_candidate_rows": np.stack([cand_row, cand_row, cand_row, cand_row], axis=0),
                "test_query_rows": np.array([8, 9], dtype=np.int32),
                "test_candidate_rows": np.stack([cand_row, cand_row], axis=0),
            }
            for name, val in arrs.items():
                np.save(prep_dir / f"{name}.npy", val, allow_pickle=False)
            art_sha = {f"{name}.npy": sha256_file(prep_dir / f"{name}.npy") for name in arrs}
            art_sha["split_h1_h2.json"] = split_sha
            write_json(
                prep_dir / "preparation_manifest.json",
                {
                    "complete": True,
                    "token_cache_identity": cache_id,
                    "candidate_depth": 10,
                    "negative_pool": 2,
                    "sources": {"split_sha256": split_sha},
                    "artifact_sha256": art_sha,
                },
            )

            # 4. Build finished parent checkpoint under checkpoint_root
            parent_ckpt_dir = root / "ckpt_root" / "parent_trial" / "checkpoint"
            parent_ce = CrossEncoder(BertModel.from_pretrained(model_dir), dropout=0.1)
            _, parent_sha, _, parent_w_sha = self._build_finished_parent_checkpoint(parent_ckpt_dir, parent_ce, parent_step=2000)

            # 5. Plan with continue_from + save_final_optimizer=False
            plan_path = root / "plan_2k.json"
            plan = {
                "schema_version": 1,
                "stage": "unit_test_2k",
                "model_id": model_id,
                "revision": revision,
                "seed": 42,
                "max_session_seconds": 3600,
                "reserve_seconds": 300,
                "input": {"variant": "balanced256", "query_tokens": 6, "product_tokens": 6, "max_pair_tokens": 11, "double_sep": False},
                "candidates": {"depth": 10, "split_sha256": split_sha},
                "trials": [
                    {
                        "id": "p3b_2k_unit",
                        "tier": "core",
                        "learning_rate": 7.5e-6,
                        "layer_decay": 0.9,
                        "negatives": 2,
                        "queries_per_update": 2,
                        "microbatch_queries": 2,
                        "warmup_fraction": 0.1,
                        "weight_decay": 0.01,
                        "dropout": 0.1,
                        "epochs": 2,
                        "keep_checkpoints": 1,
                        "save_final_optimizer": False,
                        "weights_only_dtype": "bf16",
                        "checkpoint_seconds": 3600,
                        "continue_from": {
                            "glob": "**/parent_trial/checkpoint/state_00002000_*.pt",
                            "sha256": parent_sha,
                            "step": 2000,
                            "fallback_glob": "**/parent_trial/checkpoint/weights_only.pt",
                            "fallback_sha256": parent_w_sha,
                            "split_sha256": split_sha,
                        },
                    }
                ],
                "scoring": {"pairs_per_batch": 8, "shard_queries": 2},
                "evaluation": {"dev_role": "H2 unit test"},
            }
            write_json(plan_path, plan)

            out_dir = root / "out_2k"
            args = argparse.Namespace(
                plan=plan_path,
                prepared=prep_dir,
                tokens=tokens_dir,
                model_dir=model_dir,
                output=out_dir,
                include_optional=False,
                new_session=False,
                dev_only=True,
                train_only=False,
                smoke=4,
                checkpoint_root=root / "ckpt_root",
            )
            ce_queue_run(args)

            # Verify session binding explicitly records parent_sha256 and split_sha256
            session = read_json(out_dir / "session.json")
            self.assertEqual(session["binding"]["split_sha256"], split_sha)
            self.assertEqual(session["binding"]["continue_from"]["p3b_2k_unit"]["parent_sha256"], parent_sha)
            self.assertFalse(session["binding"]["continue_from"]["p3b_2k_unit"]["weights_only_fallback"])

            # Verify training.json + weights_only.pt + H2 dev/scores.npy + dev/binding.json bound to weights_only.pt SHA
            t_dir = out_dir / "results" / "p3b_2k_unit"
            training = read_json(t_dir / "training.json")
            w_path = t_dir / "checkpoint" / "weights_only.pt"
            w_sha = sha256_file(w_path)
            self.assertTrue(training["complete"])
            self.assertTrue(training["final_checkpoint_weights_only"])
            self.assertEqual(training["checkpoint_sha256"], w_sha)
            self.assertEqual(len(training["loss_history"]), 4)
            self.assertTrue(all(np.isfinite(training["loss_history"])))
            self.assertGreater(training["pairs_per_second"], 0)
            self.assertEqual(training["continue_from"]["sha256"], parent_sha)
            self.assertEqual(training["continue_from"]["split_sha256"], split_sha)
            self.assertEqual(len(list((t_dir / "checkpoint").glob("state_00000004_*.pt"))), 0)
            self.assertEqual(len(list((t_dir / "checkpoint").glob("state_00000002_*.pt"))), 1)

            dev_scores = np.load(t_dir / "dev" / "scores.npy", allow_pickle=False)
            self.assertEqual(dev_scores.shape, (4, 10))
            self.assertTrue(np.isfinite(dev_scores).all())
            dev_binding = read_json(t_dir / "dev" / "binding.json")
            expected_id = digest_object({"checkpoint": w_sha, "tokens": cache_id, "layout": plan["input"]}) + ":dev"
            self.assertEqual(dev_binding["identity"], expected_id)

            # Verify mid-H2-scoring interruption -> resume finishes remaining shard cleanly AND preserves loss_history (Claude §31 #1)
            (t_dir / "dev" / "manifest.json").unlink()
            (t_dir / "dev" / "scores.npy").unlink()
            (t_dir / "dev" / "shard_00000002.npy").unlink()
            (t_dir / "dev" / "shard_00000002.json").unlink()
            args.new_session = True
            ce_queue_run(args)
            training_resumed = read_json(t_dir / "training.json")
            self.assertTrue(training_resumed.get("resumed_from_weights_only"))
            self.assertEqual(training_resumed["checkpoint_sha256"], w_sha)
            self.assertEqual(len(training_resumed["loss_history"]), 4)
            self.assertEqual(training_resumed["loss_history"], training["loss_history"])
            self.assertEqual(training_resumed["training_seconds"], training["training_seconds"])
            self.assertEqual(training_resumed["pairs_per_second"], training["pairs_per_second"])
            resumed_dev_scores = np.load(t_dir / "dev" / "scores.npy", allow_pickle=False)
            np.testing.assert_allclose(resumed_dev_scores, dev_scores, rtol=2e-2, atol=2e-2)

            # Verify even if training.json were removed before resume, loss_history still restores from weights_only.pt
            (t_dir / "training.json").unlink()
            ce_queue_run(args)
            training_restored = read_json(t_dir / "training.json")
            self.assertTrue(training_restored.get("resumed_from_weights_only"))
            self.assertEqual(training_restored["loss_history"], training["loss_history"])
            self.assertEqual(len(training_restored["loss_history"]), 4)

            # Verify tampering with weights_only.pt causes failure on verification
            w_path.write_bytes(w_path.read_bytes() + b"\x00")
            with self.assertRaises(Exception):
                ce_queue_run(args)


if __name__ == "__main__":
    unittest.main()
