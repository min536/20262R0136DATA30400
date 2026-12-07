"""Package and (optionally) push the private Kaggle T4x2 Test full-150 scoring dataset + kernel for P3-A (RoBERTa-large).

Refuses to package/push unless the pre-registered 2-stage DEV gate summary (gate_summary.json) passed.
Never submits to the Kaggle competition leaderboard — only pushes the private scoring kernel.

  PYTHONPATH=src .venv-neural/bin/python operations/launch_kaggle_p3a_test.py \
      --gate-summary runs/eval_p3a_gate_20261201/gate_summary.json \
      --run-dir runs/aws_p3a_roberta_20261201_retrieved/results/p3a_roberta_large_q256 \
      --deploy-zip prepared/deploy_aws_p3a_roberta_20261201.zip \
      --config-json caches/roberta_large_722cf37b_tok/config.json \
      --dist dist/kaggle_p3a_roberta_test_20261202 --push
"""

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np

KAGGLE = ["uvx", "--python", "3.11", "--from", "kaggle==2.2.5", "--with", "six", "kaggle"]


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--gate-summary", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True, help="Retrieved trial folder containing dev/scores.npy, training.json, checkpoint/weights_only.pt")
    parser.add_argument("--deploy-zip", type=Path, default=Path("prepared/deploy_aws_p3a_roberta_20261201.zip"))
    parser.add_argument("--config-json", type=Path, default=Path("caches/roberta_large_722cf37b_tok/config.json"))
    parser.add_argument("--plan", type=Path, default=Path("configs/aws_ce_p3a_roberta_large.json"))
    parser.add_argument("--owner", default="min536")
    parser.add_argument("--slug", default="reviewmatch-p3a-roberta-test-20261202")
    parser.add_argument("--dist", type=Path, required=True)
    parser.add_argument("--push", action="store_true", help="Upload private Kaggle dataset and push T4x2 kernel")
    args = parser.parse_args()

    gate = json.loads(args.gate_summary.read_text(encoding="utf-8"))
    passing = [k for k, v in gate.get("variants", {}).items() if not k.startswith("diag_") and v.get("two_stage_pass")]
    if not passing:
        raise ValueError(f"2-stage DEV gate did NOT pass ({gate.get('variants', {}).keys()}); refusing to launch Kaggle Test")

    training = json.loads((args.run_dir / "training.json").read_text(encoding="utf-8"))
    plan = json.loads(args.plan.read_text(encoding="utf-8"))
    weights_path = args.run_dir / "checkpoint" / "weights_only.pt"
    dev_scores_path = args.run_dir / "dev" / "scores.npy"
    if not weights_path.is_file() or not dev_scores_path.is_file():
        raise FileNotFoundError(f"Expected weights_only.pt and dev/scores.npy under {args.run_dir}")

    dev_probe = np.load(dev_scores_path, allow_pickle=False)[:4].astype(np.float32)
    if dev_probe.shape != (4, 150) or not np.isfinite(dev_probe).all():
        raise ValueError(f"Invalid DEV probe shape: {dev_probe.shape}")

    ds_dir = args.dist / "dataset"
    k_dir = args.dist / "kernel"
    ds_dir.mkdir(parents=True, exist_ok=False)
    k_dir.mkdir(parents=True, exist_ok=False)

    shutil.copyfile(weights_path, ds_dir / "weights_only.pt")
    # Use .bin extension so Kaggle dataset ingestion never auto-extracts the zip archive.
    shutil.copyfile(args.deploy_zip, ds_dir / "deploy_bundle.bin")
    shutil.copyfile(args.config_json, ds_dir / "config.json")
    np.save(ds_dir / "dev_probe_4x150.npy", dev_probe, allow_pickle=False)

    weights_sha = sha(ds_dir / "weights_only.pt")
    deploy_sha = sha(ds_dir / "deploy_bundle.bin")
    ds_manifest = {
        "weights_sha256": weights_sha,
        "deploy_zip_sha256": deploy_sha,
        "config_sha256": sha(ds_dir / "config.json"),
        "dev_probe_sha256": sha(ds_dir / "dev_probe_4x150.npy"),
        "passing_variants": passing,
        "step": int(training["completed_steps"]),
        "private": True,
    }
    write_json(ds_dir / "manifest.json", ds_manifest)
    ds_manifest_sha = sha(ds_dir / "manifest.json")

    ds_slug = f"{args.owner}/{args.slug}-data"
    write_json(ds_dir / "dataset-metadata.json", {
        "title": f"{args.slug}-data",
        "id": ds_slug,
        "licenses": [{"name": "other"}],
    })

    session = {
        "name": args.slug,
        "seed": int(plan["seed"]),
        "dropout": float(plan["trials"][0]["dropout"]),
        "expected_step": int(training["completed_steps"]),
        "sep_id": 2,
        "pad_id": 1,
        "layout": plan["input"],
        "parts": [[0, 75], [75, 150]],
        "max_seconds": 41400,
        "reserve_seconds": 1800,
        "scoring": {"pairs_per_batch": 512, "token_budget": 65536, "shard_queries": 512},
        "weights_sha256": weights_sha,
        "deploy_zip_sha256": deploy_sha,
        "dataset_manifest_sha256": ds_manifest_sha,
    }
    template = Path("operations/kaggle_p3a_test_session.py").read_text(encoding="utf-8")
    if template.count("\nSESSION = {}\n") != 1:
        raise ValueError("Template marker missing")
    filled = template.replace("\nSESSION = {}\n", f"\nSESSION = json.loads({repr(json.dumps(session))})\n")
    compile(filled, "kaggle_p3a_test_session.py", "exec")
    (k_dir / "kaggle_p3a_test_session.py").write_text(filled, encoding="utf-8")

    k_slug = f"{args.owner}/{args.slug}"
    write_json(k_dir / "kernel-metadata.json", {
        "id": k_slug,
        "title": args.slug,
        "code_file": "kaggle_p3a_test_session.py",
        "language": "python",
        "kernel_type": "script",
        "is_private": True,
        "enable_gpu": True,
        "enable_tpu": False,
        "enable_internet": True,
        "dataset_sources": [ds_slug],
        "competition_sources": [],
        "kernel_sources": [],
        "model_sources": [],
    })
    write_json(args.dist / "receipt.json", {"dataset": ds_slug, "kernel": k_slug, "passing_variants": passing, "session": session})
    print(json.dumps({"packaged": True, "dataset": ds_slug, "kernel": k_slug, "passing_variants": passing}, indent=2))

    if args.push:
        import time

        print("Uploading private Kaggle dataset...", flush=True)
        subprocess.run(KAGGLE + ["datasets", "create", "-p", str(ds_dir), "--dir-mode", "zip"], check=True)
        print("Waiting for Kaggle dataset status == ready (up to 300s)...", flush=True)
        deadline = time.time() + 300
        ready = False
        while time.time() < deadline:
            res = subprocess.run(KAGGLE + ["datasets", "status", ds_slug], capture_output=True, text=True)
            status_txt = (res.stdout + " " + res.stderr).strip()
            print(f"  dataset status: {status_txt}", flush=True)
            if res.returncode == 0 and "ready" in status_txt.lower():
                ready = True
                break
            time.sleep(10)
        if not ready:
            raise TimeoutError(f"Kaggle dataset {ds_slug} did not become ready within 300s")
        print("Pushing private Kaggle T4x2 Test scoring kernel...", flush=True)
        subprocess.run(KAGGLE + ["kernels", "push", "-p", str(k_dir), "--accelerator", "NvidiaTeslaT4"], check=True)
        print(f"Kernel pushed: {k_slug}", flush=True)


if __name__ == "__main__":
    main()
