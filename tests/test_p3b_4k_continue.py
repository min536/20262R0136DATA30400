"""CPU unit tests for P3-B 4k (1 epoch = 250 updates, save_final_optimizer=false, 64x100 probe, overlay zip)."""

import importlib.util
from pathlib import Path
import tempfile
import unittest
import zipfile

if importlib.util.find_spec("torch") is None or importlib.util.find_spec("transformers") is None:
    raise unittest.SkipTest("torch/transformers are installed only in the neural environment")

import numpy as np
import torch
from transformers import DebertaV2Config, DebertaV2Model

from reviewmatch import ce_queue
from reviewmatch.artifacts import read_json
from reviewmatch.neural import checkpoint_write
from reviewmatch.cross_encoder import CrossEncoder, train_cross_encoder
from reviewmatch.data import sha256_file


ROOT = Path(__file__).resolve().parents[1]


class P3B4kContinueTests(unittest.TestCase):
    def test_4k_config_and_prepared_inputs_contract(self):
        plan = read_json(ROOT / "configs/aws_ce_p3b_deberta_4k.json")
        prep = ROOT / "prepared/ce_20261206_p3b_4k"
        manifest = read_json(prep / "preparation_manifest.json")
        self.assertTrue(manifest["complete"])
        self.assertEqual(manifest["candidate_depth"], 100)
        self.assertEqual(manifest["negative_pool"], 99)

        tr_q = np.load(prep / "train_query_rows.npy", allow_pickle=False)
        tr_g = np.load(prep / "train_gold_rows.npy", allow_pickle=False)
        tr_n = np.load(prep / "train_negative_pool.npy", allow_pickle=False)
        pr_q = np.load(prep / "dev_query_rows.npy", allow_pickle=False)
        pr_c = np.load(prep / "dev_candidate_rows.npy", allow_pickle=False)
        self.assertEqual(tr_q.shape, (4000,))
        self.assertEqual(tr_g.shape, (4000,))
        self.assertEqual(tr_n.shape, (4000, 99))
        self.assertEqual(pr_q.shape, (64,))
        self.assertEqual(pr_c.shape, (64, 100))
        self.assertFalse((tr_n == tr_g[:, None]).any())

        trial = plan["trials"][0]
        self.assertEqual(trial["epochs"], 1)
        self.assertEqual(trial["queries_per_update"], 16)
        self.assertEqual((len(tr_q) // trial["queries_per_update"]) * trial["epochs"], 250)
        self.assertEqual(trial["learning_rate"], 7.5e-6)
        self.assertEqual(trial["warmup_fraction"], 0.1)
        self.assertEqual(trial["layer_decay"], 0.9)
        self.assertFalse(trial["save_final_optimizer"])
        self.assertEqual(
            trial["continue_from"]["sha256"],
            "2c1d6e9c0c78cc395060677204acf98b686afabbaf06ebf118c92fa7839d484b",
        )

    def test_4k_overlay_zip_contains_pyproject_and_ce_inputs(self):
        zip_path = ROOT / "prepared/deploy_aws_p3b_4k_overlay_20261206.zip"
        self.assertTrue(zip_path.exists())
        with zipfile.ZipFile(zip_path, "r") as zf:
            names = set(zf.namelist())
        for req in (
            "final_project/pyproject.toml",
            "final_project/configs/aws_ce_p3b_deberta_4k.json",
            "final_project/scripts/run_aws_p3_ce.sh",
            "final_project/scripts/preflight_aws.py",
            "final_project/scripts/launch_aws_p3b_4k_remote.sh",
            "final_project/src/reviewmatch/ce_queue.py",
            "final_project/src/reviewmatch/cross_encoder.py",
            "ce_inputs/preparation_manifest.json",
            "ce_inputs/train_negative_pool.npy",
            "ce_inputs/dev_candidate_rows.npy",
        ):
            self.assertIn(req, names)

    def test_4k_single_epoch_save_final_optimizer_false_and_probe_resume(self):
        # Tiny DeBERTaV2 1-epoch = 4 updates with continue_from (no split_sha256) + 4x3 probe scoring
        cfg = DebertaV2Config(
            vocab_size=64, hidden_size=16, num_hidden_layers=2, num_attention_heads=2,
            intermediate_size=32, max_position_embeddings=64, type_vocab_size=0,
        )
        rng = np.random.default_rng(7)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            parent_dir = root / "parent" / "results" / "p3b_deberta_v3_large_q256" / "checkpoint"
            enc_parent = DebertaV2Model(cfg)
            parent_model = CrossEncoder(enc_parent, dropout=0.1)
            parent_path = checkpoint_write(
                parent_dir,
                {
                    "binding": "parent",
                    "step": 2000,
                    "model": parent_model.state_dict(),
                    "optimizer": {"state": {}, "param_groups": [{"lr": 0.0, "initial_lr": 1.5e-5}]},
                    "scheduler": {"last_epoch": 2000},
                },
                keep=1,
            )
            parent_sha = sha256_file(parent_path)
            spec = {
                "glob": "**/p3b_deberta_v3_large_q256/checkpoint/state_00002000_*.pt",
                "sha256": parent_sha,
                "step": 2000,
            }
            resolved = ce_queue.resolve_continue_checkpoint(spec, str(root / "parent"))
            self.assertFalse(resolved["weights_only_fallback"])

            child = CrossEncoder(DebertaV2Model(cfg), dropout=0.1)
            meta = ce_queue.load_continue_model(child, resolved)
            self.assertEqual(meta["sha256"], parent_sha)
            self.assertFalse(meta["weights_only_fallback"])

            q_tok = np.zeros((16, 12), dtype=np.int32)
            q_tok[:, 0] = 1
            q_tok[:, 1:7] = rng.integers(4, 60, size=(16, 6), dtype=np.int32)
            q_tok[:, 7] = 2
            p_tok = np.zeros((32, 12), dtype=np.int32)
            p_tok[:, 0] = 1
            p_tok[:, 1:7] = rng.integers(4, 60, size=(32, 6), dtype=np.int32)
            p_tok[:, 7] = 2
            tokens = {
                "query": q_tok,
                "query_lengths": np.full(16, 8, dtype=np.int32),
                "product": p_tok,
                "product_lengths": np.full(32, 8, dtype=np.int32),
            }
            groups = {
                "query_rows": np.arange(8, dtype=np.int32),
                "gold_rows": np.arange(8, dtype=np.int32),
                "negative_pool": np.tile(np.arange(16, 26, dtype=np.int32), (8, 1)),
            }
            trial_cfg = {
                "learning_rate": 7.5e-6,
                "layer_decay": 0.9,
                "negatives": 2,
                "queries_per_update": 2,
                "warmup_fraction": 0.25,
                "weight_decay": 0.01,
                "dropout": 0.1,
                "epochs": 1,
                "microbatch_queries": 2,
                "keep_checkpoints": 1,
                "save_final_optimizer": False,
                "weights_only_dtype": "bf16",
                "checkpoint_seconds": 99999,
            }
            layout = {"query_tokens": 12, "product_tokens": 12, "max_pair_tokens": 27}
            ckpt_out = root / "out_ckpt"
            observed_lrs = []

            def on_dbg(phase, step, opt, sched, _m):
                if phase == "init":
                    self.assertEqual(len(opt.state), 0)
                    for g in opt.param_groups:
                        self.assertLessEqual(g["initial_lr"], 7.5e-6 + 1e-12)
                elif phase == "update":
                    observed_lrs.append((step, [g["lr"] for g in opt.param_groups]))

            trained, receipt = train_cross_encoder(
                child, tokens, groups, trial_cfg, layout, sep_id=2, output=ckpt_out,
                device=torch.device("cpu"), binding="bind4k", seed=42, pad_id=0, on_step_debug=on_dbg,
            )
            self.assertTrue(receipt["complete"])
            self.assertEqual(receipt["completed_steps"], 4)
            self.assertEqual(len(receipt["loss_history"]), 4)
            self.assertTrue(all(np.isfinite(x) for x in receipt["loss_history"]))
            self.assertTrue((ckpt_out / "weights_only.pt").exists())
            self.assertFalse((ckpt_out / "current.json").exists())
            self.assertEqual(receipt["checkpoint_sha256"], sha256_file(ckpt_out / "weights_only.pt"))
            self.assertEqual(len(observed_lrs), 4)

            # Resuming after completion restores loss_history cleanly from weights_only.pt
            fresh = CrossEncoder(DebertaV2Model(cfg), dropout=0.1)
            _, resumed = train_cross_encoder(
                fresh, tokens, groups, trial_cfg, layout, sep_id=2, output=ckpt_out,
                device=torch.device("cpu"), binding="bind4k", seed=42, pad_id=0,
            )
            self.assertTrue(resumed["resumed_from_weights_only"])
            self.assertEqual(resumed["loss_history"], receipt["loss_history"])


if __name__ == "__main__":
    unittest.main()
