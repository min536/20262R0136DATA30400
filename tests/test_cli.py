import hashlib
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from test_data_contracts import dataset_fixture, write_fixture


PROJECT_ROOT = Path(__file__).resolve().parents[1]


class CLITests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.data_dir = self.root / "data"
        self.data_dir.mkdir()
        write_fixture(self.data_dir, dataset_fixture())
        self.run_dir = self.root / "run"

    def tearDown(self):
        self.temporary.cleanup()

    def invoke(self, *arguments):
        environment = os.environ.copy()
        environment["PYTHONPATH"] = str(PROJECT_ROOT / "src")
        return subprocess.run([sys.executable, "-m", "reviewmatch", *map(str, arguments)], cwd=PROJECT_ROOT, env=environment, capture_output=True, text=True, timeout=60)

    def run_fixture(self, run_dir=None):
        destination = run_dir or self.run_dir
        result = self.invoke("run", "--data-dir", self.data_dir, "--run-dir", destination, "--allow-small-data")
        self.assertEqual(result.returncode, 0, result.stderr)
        return result

    def read_json(self, name):
        return json.loads((self.run_dir / name).read_text(encoding="utf-8"))

    def test_complete_pipeline_and_reload_recompute(self):
        result = self.run_fixture()
        for name in ["manifest.json", "config.json", "split.json", "index/metadata.json", "index/weights.npz", "validation_predictions.csv", "validation_metrics.json", "test_predictions.csv", "summary.json", "status.json", "source_snapshot.zip"]:
            self.assertTrue((self.run_dir / name).is_file(), name)
        manifest = self.read_json("manifest.json")
        summary = self.read_json("summary.json")
        split = self.read_json("split.json")
        self.assertFalse(manifest["official_counts_enforced"])
        self.assertFalse(summary["kaggle_submitted"])
        self.assertFalse(summary["gpu_stage_executed"])
        self.assertEqual(manifest["runtime_llm_api_calls"], 0)
        self.assertEqual(summary["catalog_size"], 20)
        self.assertEqual(summary["test_query_count"], 3)
        self.assertEqual(summary["validation_metrics"]["n_queries"], 4)
        self.assertEqual(len(self.read_json("index/metadata.json")["item_ids"]), 20)
        self.assertEqual(split["source_train_sha256"], manifest["dataset"]["files"]["train_gold.json"]["sha256"])
        self.assertEqual(self.read_json("status.json")["state"], "complete")
        for text in [result.stdout, result.stderr] + [path.read_text(encoding="utf-8") for path in self.run_dir.rglob("*.json")]:
            self.assertNotIn("synthetic training token", text)
            self.assertNotIn("synthetic test token", text)
        verified = self.invoke("verify", "--data-dir", self.data_dir, "--run-dir", self.run_dir, "--recompute")
        self.assertEqual(verified.returncode, 0, verified.stderr)
        verification = self.read_json("verification.json")
        self.assertTrue(verification["valid"])
        self.assertEqual(verification["full_catalog_size"], 20)
        self.assertEqual(verification["recomputed_prediction_files"], ["validation", "test"])

    def test_separate_runs_reproduce_split_and_prediction_bytes(self):
        self.run_fixture()
        second_run = self.root / "second-run"
        self.run_fixture(second_run)
        for name in ["config.json", "split.json", "validation_predictions.csv", "validation_metrics.json", "test_predictions.csv"]:
            self.assertEqual((self.run_dir / name).read_bytes(), (second_run / name).read_bytes(), name)

    def test_existing_run_is_preserved(self):
        self.run_fixture()
        before = {str(path.relative_to(self.run_dir)): hashlib.sha256(path.read_bytes()).hexdigest() for path in self.run_dir.rglob("*") if path.is_file()}
        repeated = self.invoke("run", "--data-dir", self.data_dir, "--run-dir", self.run_dir, "--allow-small-data")
        self.assertNotEqual(repeated.returncode, 0)
        after = {str(path.relative_to(self.run_dir)): hashlib.sha256(path.read_bytes()).hexdigest() for path in self.run_dir.rglob("*") if path.is_file()}
        self.assertEqual(before, after)

    def test_changed_source_data_is_rejected(self):
        self.run_fixture()
        catalog = self.data_dir / "catalog.json"
        catalog.write_text(catalog.read_text(encoding="utf-8") + "\n", encoding="utf-8")
        result = self.invoke("verify", "--data-dir", self.data_dir, "--run-dir", self.run_dir)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("Data fingerprint", result.stderr)

    def test_tampered_saved_split_is_rejected(self):
        self.run_fixture()
        path = self.run_dir / "split.json"
        split = self.read_json("split.json")
        split["validation_query_ids"][0] = split["train_query_ids"][0]
        path.write_text(json.dumps(split), encoding="utf-8")
        result = self.invoke("verify", "--data-dir", self.data_dir, "--run-dir", self.run_dir)
        self.assertNotEqual(result.returncode, 0)

    def test_official_mode_rejects_small_fixture(self):
        result = self.invoke("run", "--data-dir", self.data_dir, "--run-dir", self.run_dir)
        self.assertNotEqual(result.returncode, 0)
        self.assertFalse(self.run_dir.exists())


if __name__ == "__main__":
    unittest.main()
