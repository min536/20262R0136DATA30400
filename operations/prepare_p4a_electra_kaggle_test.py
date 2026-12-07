"""Package (and optionally push with --push-kaggle) private Kaggle T4x2 dataset + kernel
for P4-A ELECTRA-large Test top-50 scoring (19,858 x 50 = 992,900 pairs).

Follows Claude §19 / §8.10:
  - Private dataset: min536/reviewmatch-p4a-electra-test-20261205-data
  - Private kernel:  min536/reviewmatch-p4a-electra-test-20261205 (NvidiaTeslaT4 / T4x2)
  - Verifies exact SHA-256 of weights_only.pt, deploy_aws_p4a_electra_20261205.zip, config.json, DEV scores.npy
  - Builds 64x50 AWS bf16 DEV probe target (GPU 0 tests cols [0,25), GPU 1 tests cols [25,50))
  - Computes max_seconds = min(41400, int((Q_hours - 0.5) * 3600)) from live `kaggle quota`
  - Never uploads or pushes unless --push-kaggle is explicitly specified.
"""

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import time

import numpy as np


KAGGLE = ["uvx", "--python", "3.11", "--from", "kaggle==2.2.5", "--with", "six", "kaggle"]
EXPECTED_WEIGHTS_SHA = "f17bbca3ff463119a08f7ed7323d0138e0f5a8c250b9a882fb2bd1b428f7774e"
EXPECTED_DEPLOY_ZIP_SHA = "b6bae9b4873b84517973c56b52096c60ce6db3248029031bc81aefda4a349315"
EXPECTED_CONFIG_SHA = "9df6e6aeb17dbb95a44b31c3ba081dc84478f168ec0d56d1e94e397a8d876ac6"
EXPECTED_DEV_SCORES_SHA = "14137ee0e0557f25fe18555b4bebafca6fdcc575a9c0db76c4b27976f03ca556"


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def write_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def link_or_copy(src, dst):
    src, dst = Path(src), Path(dst)
    if dst.exists():
        dst.unlink()
    try:
        os.link(src, dst)
    except OSError:
        shutil.copyfile(src, dst)


def query_kaggle_gpu_quota_hours():
    res = subprocess.run(KAGGLE + ["quota"], capture_output=True, text=True, check=True)
    txt = res.stdout + "\n" + res.stderr
    for line in txt.splitlines():
        if line.strip().startswith("GPU"):
            m = re.findall(r"([0-9]+(?:\.[0-9]+)?)h", line)
            if len(m) >= 2:
                used, rem = float(m[0]), float(m[1])
                return used, rem, txt.strip()
    raise RuntimeError(f"Could not parse GPU quota from kaggle quota output:\n{txt}")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--owner", default="min536")
    parser.add_argument("--slug", default="reviewmatch-p4a-electra-test-20261205")
    parser.add_argument("--weights", type=Path, required=True, help="Locally retrieved weights_only.pt (SHA f17bbca3...)")
    parser.add_argument("--deploy-zip", type=Path, default=Path("prepared/deploy_aws_p4a_electra_20261205.zip"))
    parser.add_argument("--config-json", type=Path, default=Path.home() / ".cache/huggingface/hub/models--google--electra-large-discriminator/snapshots/c13c3df7efadc2162f42588bd28eb4e187d602a5/config.json")
    parser.add_argument("--dev-scores", type=Path, default=Path("runs/aws_p4a_electra_20261205_retrieved/final_project/runs/aws_p4a_electra_20261205/results/p4a_electra_large_q256/dev/scores.npy"))
    parser.add_argument("--prep-manifest", type=Path, default=Path("prepared/ce_20261205_electra_top50/preparation_manifest.json"))
    parser.add_argument("--token-manifest", type=Path, default=Path("prepared/tokens_electra_large_20261204/manifest.json"))
    parser.add_argument("--out-dir", type=Path, default=Path("dist/kaggle_p4a_electra_test_20261205"))
    parser.add_argument("--push-kaggle", action="store_true", help="Upload private dataset and push private T4x2 kernel (OFF by default)")
    args = parser.parse_args()

    # 1. Verify all input SHAs
    w_sha = sha(args.weights)
    assert w_sha == EXPECTED_WEIGHTS_SHA, f"weights_only.pt SHA mismatch: {w_sha}"
    z_sha = sha(args.deploy_zip)
    assert z_sha == EXPECTED_DEPLOY_ZIP_SHA, f"deploy zip SHA mismatch: {z_sha}"
    c_sha = sha(args.config_json)
    assert c_sha == EXPECTED_CONFIG_SHA, f"config.json SHA mismatch: {c_sha}"
    d_sha = sha(args.dev_scores)
    assert d_sha == EXPECTED_DEV_SCORES_SHA, f"dev scores SHA mismatch: {d_sha}"

    prep_m = json.loads(args.prep_manifest.read_text(encoding="utf-8"))
    tok_m = json.loads(args.token_manifest.read_text(encoding="utf-8"))
    assert tok_m["special_token_ids"] == {"cls": 101, "pad": 0, "sep": 102}, tok_m["special_token_ids"]

    # 2. Check live Kaggle weekly GPU quota Q and set max_seconds = min(11.5h, Q - 0.5h)
    used_h, rem_h, quota_raw = query_kaggle_gpu_quota_hours()
    if rem_h < 1.5:
        raise RuntimeError(f"Insufficient Kaggle GPU quota remaining: {rem_h:.2f}h")
    max_seconds = min(41400, int((rem_h - 0.5) * 3600))
    reserve_seconds = 1800

    # 3. Build private Kaggle dataset directory
    ds_dir = args.out_dir / "dataset"
    k_dir = args.out_dir / "kernel"
    ds_dir.mkdir(parents=True, exist_ok=True)
    k_dir.mkdir(parents=True, exist_ok=True)

    link_or_copy(args.weights, ds_dir / "weights_only.pt")
    link_or_copy(args.deploy_zip, ds_dir / "deploy_bundle.bin")
    shutil.copyfile(args.config_json, ds_dir / "config.json")

    dev_arr = np.load(args.dev_scores, allow_pickle=False).astype(np.float32)
    assert dev_arr.shape == (4000, 50) and np.isfinite(dev_arr).all()
    probe_64x50 = dev_arr[:64, :].copy()
    np.save(ds_dir / "dev_probe_64x50.npy", probe_64x50, allow_pickle=False)
    probe_sha = sha(ds_dir / "dev_probe_64x50.npy")

    manifest = {
        "model_id": "google/electra-large-discriminator",
        "revision": "c13c3df7efadc2162f42588bd28eb4e187d602a5",
        "weights_sha256": w_sha,
        "deploy_zip_sha256": z_sha,
        "config_sha256": c_sha,
        "dev_scores_full_sha256": d_sha,
        "dev_probe_64x50_sha256": probe_sha,
        "token_cache_identity": tok_m["cache_identity"],
        "prep_test_top50_cols_sha256": prep_m["artifact_sha256"]["test_top50_cols.npy"],
    }
    write_json(ds_dir / "manifest.json", manifest)
    manifest_sha = sha(ds_dir / "manifest.json")

    ds_slug = f"{args.owner}/{args.slug}-data"
    write_json(ds_dir / "dataset-metadata.json", {
        "title": f"{args.slug}-data",
        "id": ds_slug,
        "licenses": [{"name": "other"}],
    })

    # 4. Build private Kaggle T4x2 kernel script & metadata
    unpacked_file_shas = {
        "tokens/balanced256/queries.npy": tok_m["artifact_sha256"]["balanced256/queries.npy"],
        "tokens/balanced256/queries_lengths.npy": tok_m["artifact_sha256"]["balanced256/queries_lengths.npy"],
        "tokens/balanced256/catalog.npy": tok_m["artifact_sha256"]["balanced256/catalog.npy"],
        "tokens/balanced256/catalog_lengths.npy": tok_m["artifact_sha256"]["balanced256/catalog_lengths.npy"],
        "ce_inputs/dev_query_rows.npy": prep_m["artifact_sha256"]["dev_query_rows.npy"],
        "ce_inputs/dev_candidate_rows.npy": prep_m["artifact_sha256"]["dev_candidate_rows.npy"],
        "ce_inputs/test_query_rows.npy": prep_m["artifact_sha256"]["test_query_rows.npy"],
        "ce_inputs/test_candidate_rows.npy": prep_m["artifact_sha256"]["test_candidate_rows.npy"],
        "ce_inputs/test_top50_cols.npy": prep_m["artifact_sha256"]["test_top50_cols.npy"],
    }
    session = {
        "name": args.slug,
        "seed": 42,
        "deterministic": False,
        "dropout": 0.1,
        "expected_step": 2000,
        "sep_id": 102,
        "pad_id": 0,
        "layout": {
            "variant": "balanced256",
            "metadata_format": "structured-pipe-v1",
            "query_tokens": 256,
            "product_tokens": 256,
            "double_sep": False,
            "max_pair_tokens": 511,
        },
        "parts": [[0, 25], [25, 50]],
        "probe_queries": 64,
        "probe_batch": 256,
        "dev_probe_file": "dev_probe_64x50.npy",
        "dev_probe_sha256": probe_sha,
        "max_vram_gib": 13.5,
        "scoring": {
            "pairs_per_batch": 256,
            "token_budget": 32768,
            "shard_queries": 512,
        },
        "max_seconds": max_seconds,
        "reserve_seconds": reserve_seconds,
        "kaggle_quota_used_hours": used_h,
        "kaggle_quota_remaining_hours": rem_h,
        "weights_sha256": w_sha,
        "deploy_zip_sha256": z_sha,
        "config_sha256": c_sha,
        "dataset_manifest_sha256": manifest_sha,
        "unpacked_file_shas": unpacked_file_shas,
    }

    template = Path("operations/kaggle_p4a_electra_test_session.py").read_text(encoding="utf-8")
    assert template.count("SESSION = json.loads(__SESSION_JSON__)") == 1
    filled = template.replace(
        "SESSION = json.loads(__SESSION_JSON__)",
        f"SESSION = json.loads({repr(json.dumps(session, sort_keys=True))})",
    )
    compile(filled, "kaggle_p4a_electra_test_session.py", "exec")
    (k_dir / "kaggle_p4a_electra_test_session.py").write_text(filled, encoding="utf-8")

    k_slug = f"{args.owner}/{args.slug}"
    write_json(k_dir / "kernel-metadata.json", {
        "id": k_slug,
        "title": args.slug,
        "code_file": "kaggle_p4a_electra_test_session.py",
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

    receipt = {
        "dataset": ds_slug,
        "kernel": k_slug,
        "dataset_manifest_sha256": manifest_sha,
        "kaggle_quota": {"used_hours": used_h, "remaining_hours": rem_h},
        "session": session,
    }
    write_json(args.out_dir / "receipt.json", receipt)
    print(json.dumps({
        "packaged": True,
        "pushed": False,
        "dataset": ds_slug,
        "kernel": k_slug,
        "quota_remaining_hours": rem_h,
        "max_seconds": max_seconds,
        "reserve_seconds": reserve_seconds,
        "dataset_manifest_sha256": manifest_sha,
    }, indent=2), flush=True)

    if args.push_kaggle:
        print(f"Uploading PRIVATE Kaggle dataset {ds_slug} (~708 MB)...", flush=True)
        subprocess.run(KAGGLE + ["datasets", "create", "-p", str(ds_dir), "--dir-mode", "zip"], check=True)
        deadline = time.time() + 600
        ready = False
        while time.time() < deadline:
            res = subprocess.run(KAGGLE + ["datasets", "status", ds_slug], capture_output=True, text=True)
            txt = (res.stdout + " " + res.stderr).strip()
            print(f"  dataset status: {txt}", flush=True)
            if res.returncode == 0 and "ready" in txt.lower():
                ready = True
                break
            time.sleep(10)
        if not ready:
            raise TimeoutError(f"Kaggle dataset {ds_slug} not ready within 600s")
        print(f"Pushing PRIVATE Kaggle T4x2 kernel {k_slug}...", flush=True)
        subprocess.run(KAGGLE + ["kernels", "push", "-p", str(k_dir), "--accelerator", "NvidiaTeslaT4"], check=True)
        print(f"Kernel pushed: {k_slug}", flush=True)


if __name__ == "__main__":
    main()
