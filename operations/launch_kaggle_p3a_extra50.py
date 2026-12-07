"""Package and (optionally) push the private Kaggle T4x2 P3-C A2 Extra-50 scoring dataset + kernel (S7-3).

Reuses the existing private P3-A dataset (min536/reviewmatch-p3a-roberta-test-20261202-data) and only uploads
the tiny (~4.8 MB) private extra-50 candidate rows dataset (dev_extra50_rows.npy + test_extra50_rows.npy).
Refuses to package/push unless A1 recovery gate passed (pass_gate_plus50_ge_100 == true).
Never submits to the Kaggle competition leaderboard.

  PYTHONPATH=src .venv-rerank/bin/python operations/launch_kaggle_p3a_extra50.py \
      --dist dist/kaggle_p3a_extra50_20261202 --push
"""

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import time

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
    parser.add_argument("--a1-summary", type=Path, default=Path("runs/p3c_extra_diag_20261202/summary.json"))
    parser.add_argument("--extra-dir", type=Path, default=Path("runs/p3c_extra_diag_20261202"))
    parser.add_argument("--p3a-receipt", type=Path, default=Path("dist/kaggle_p3a_roberta_test_20261202/receipt.json"))
    parser.add_argument("--owner", default="min536")
    parser.add_argument("--slug", default="reviewmatch-p3a-extra50-20261202")
    parser.add_argument("--dist", type=Path, required=True)
    parser.add_argument("--push", action="store_true", help="Upload tiny private extra-50 dataset and push T4x2 kernel")
    args = parser.parse_args()

    a1 = json.loads(args.a1_summary.read_text(encoding="utf-8"))
    if not a1.get("pass_gate_plus50_ge_100"):
        raise ValueError("A1 recovery gate did not pass; refusing to launch A2 scoring")

    p3a_receipt = json.loads(args.p3a_receipt.read_text(encoding="utf-8"))
    p3a_ds_slug = p3a_receipt["dataset"]
    p3a_sess = p3a_receipt["session"]

    dev_extra_src = args.extra_dir / "dev_extra50_rows.npy"
    test_extra_src = args.extra_dir / "test_extra50_rows.npy"
    dev_arr = np.load(dev_extra_src, allow_pickle=False)
    test_arr = np.load(test_extra_src, allow_pickle=False)
    if dev_arr.shape != (4000, 50) or test_arr.shape != (19858, 50):
        raise ValueError(f"Unexpected extra50 shapes: dev={dev_arr.shape}, test={test_arr.shape}")

    ds_dir = args.dist / "dataset"
    k_dir = args.dist / "kernel"
    ds_dir.mkdir(parents=True, exist_ok=False)
    k_dir.mkdir(parents=True, exist_ok=False)

    shutil.copyfile(dev_extra_src, ds_dir / "dev_extra50_rows.npy")
    shutil.copyfile(test_extra_src, ds_dir / "test_extra50_rows.npy")
    dev_sha = sha(ds_dir / "dev_extra50_rows.npy")
    test_sha = sha(ds_dir / "test_extra50_rows.npy")

    extra_manifest = {
        "dev_extra50_rows_sha256": dev_sha,
        "test_extra50_rows_sha256": test_sha,
        "dev_shape": list(dev_arr.shape),
        "test_shape": list(test_arr.shape),
        "a1_plus50_recovered_of_352": a1["extra_candidate_recovery"]["plus_50"]["recovered_of_352"],
        "private": True,
    }
    write_json(ds_dir / "extra_manifest.json", extra_manifest)
    extra_manifest_sha = sha(ds_dir / "extra_manifest.json")

    extra_ds_slug = f"{args.owner}/{args.slug}-data"
    write_json(ds_dir / "dataset-metadata.json", {
        "title": f"{args.slug}-data",
        "id": extra_ds_slug,
        "licenses": [{"name": "other"}],
    })

    session = {
        "name": args.slug,
        "seed": int(p3a_sess["seed"]),
        "dropout": float(p3a_sess["dropout"]),
        "expected_step": int(p3a_sess["expected_step"]),
        "sep_id": int(p3a_sess["sep_id"]),
        "pad_id": int(p3a_sess["pad_id"]),
        "layout": p3a_sess["layout"],
        "parts": [[0, 25], [25, 50]],
        "max_seconds": 39600,
        "reserve_seconds": 1800,
        "scoring": {"pairs_per_batch": 512, "token_budget": 65536, "shard_queries": 1024},
        "weights_sha256": p3a_sess["weights_sha256"],
        "deploy_zip_sha256": p3a_sess["deploy_zip_sha256"],
        "dataset_manifest_sha256": p3a_sess["dataset_manifest_sha256"],
        "extra_manifest_sha256": extra_manifest_sha,
        "dev_extra50_rows_sha256": dev_sha,
        "test_extra50_rows_sha256": test_sha,
    }
    template = Path("operations/kaggle_p3a_extra50_session.py").read_text(encoding="utf-8")
    if template.count("\nSESSION = {}\n") != 1:
        raise ValueError("Template marker missing")
    filled = template.replace("\nSESSION = {}\n", f"\nSESSION = json.loads({repr(json.dumps(session))})\n")
    compile(filled, "kaggle_p3a_extra50_session.py", "exec")
    (k_dir / "kaggle_p3a_extra50_session.py").write_text(filled, encoding="utf-8")

    k_slug = f"{args.owner}/{args.slug}"
    write_json(k_dir / "kernel-metadata.json", {
        "id": k_slug,
        "title": args.slug,
        "code_file": "kaggle_p3a_extra50_session.py",
        "language": "python",
        "kernel_type": "script",
        "is_private": True,
        "enable_gpu": True,
        "enable_tpu": False,
        "enable_internet": True,
        "dataset_sources": [p3a_ds_slug, extra_ds_slug],
        "competition_sources": [],
        "kernel_sources": [],
        "model_sources": [],
    })
    write_json(args.dist / "receipt.json", {
        "p3a_dataset": p3a_ds_slug,
        "extra_dataset": extra_ds_slug,
        "kernel": k_slug,
        "session": session,
    })
    print(json.dumps({"packaged": True, "p3a_dataset": p3a_ds_slug, "extra_dataset": extra_ds_slug, "kernel": k_slug}, indent=2))

    if args.push:
        print("Uploading tiny private Kaggle extra-50 dataset (~4.8 MB)...", flush=True)
        subprocess.run(KAGGLE + ["datasets", "create", "-p", str(ds_dir), "--dir-mode", "zip"], check=True)
        print("Waiting for Kaggle dataset status == ready (up to 300s)...", flush=True)
        deadline = time.time() + 300
        ready = False
        while time.time() < deadline:
            res = subprocess.run(KAGGLE + ["datasets", "status", extra_ds_slug], capture_output=True, text=True)
            status_txt = (res.stdout + " " + res.stderr).strip()
            print(f"  dataset status: {status_txt}", flush=True)
            if res.returncode == 0 and "ready" in status_txt.lower():
                ready = True
                break
            time.sleep(10)
        if not ready:
            raise TimeoutError(f"Kaggle dataset {extra_ds_slug} did not become ready within 300s")
        print("Pushing private Kaggle T4x2 A2 extra-50 scoring kernel...", flush=True)
        subprocess.run(KAGGLE + ["kernels", "push", "-p", str(k_dir), "--accelerator", "NvidiaTeslaT4"], check=True)
        print(f"Kernel pushed: {k_slug}", flush=True)


if __name__ == "__main__":
    main()
