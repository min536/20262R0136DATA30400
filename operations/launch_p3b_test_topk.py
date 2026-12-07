"""Package and optionally launch P3-B (DeBERTa-v3-large) Test top-K scoring or S3-6 Kaggle fp16 probe (S0-5).

Reuses operations/kaggle_p3a_test_session.py (with np.isfinite NaN-safe probe guard) for BOTH:
  - AWS L4 single-GPU scoring (--target aws, parts=[[0, K]], bf16)
  - Kaggle T4x2 dual-GPU scoring (--target kaggle, parts=[[0, K//2], [K//2, K]], fp16, >=512-pair probe)
  - Kaggle S3-6 fp16 probe-only (--target kaggle --probe-only, 64 queries x 8 cols x 2 GPUs = 1,024 pairs)

Refuses to package unless the 2-stage DEV gate passed (unless --allow-dry-run is set for synthetic CPU smoke).
Never submits to the Kaggle competition leaderboard.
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
    parser.add_argument("--target", choices=("kaggle", "aws"), default="kaggle")
    parser.add_argument("--top-k", type=int, default=60)
    parser.add_argument("--col-start", type=int, default=0, help="Start column inside reordered top-K (for multi-session Kaggle splits)")
    parser.add_argument("--col-end", type=int, default=None, help="End column (exclusive); defaults to --top-k")
    parser.add_argument("--probe-only", action="store_true", help="Run DEV cross-precision probe only (S3-6: 64x8x2 = 1,024 pairs)")
    parser.add_argument("--token-budget", type=int, default=32768, help="Dynamic token budget for both probe and test scoring (lower to 16384 if T4 VRAM > 13.5 GiB)")
    parser.add_argument("--max-vram-gib", type=float, default=None, help="Peak GPU allocated VRAM cap in GiB (defaults to 13.5 for kaggle, None for aws)")
    parser.add_argument("--reuse-dataset", default=None, help="Existing Kaggle dataset slug to attach without re-uploading 915MB weights")
    parser.add_argument("--reuse-receipt", type=Path, default=None, help="Prior S3-6 receipt.json supplying weights/deploy/manifest SHAs when --reuse-dataset is set")
    parser.add_argument("--gate-summary", type=Path, default=None)
    parser.add_argument("--run-dir", type=Path, default=None, help="Retrieved P3-B trial dir (required unless --reuse-receipt is provided)")
    parser.add_argument("--reordered-dir", type=Path, default=Path("runs/p3b_test_topk_order_20261202"))
    parser.add_argument("--deploy-zip", type=Path, default=Path("prepared/deploy_aws_p3b_deberta_20261201.zip"))
    parser.add_argument("--config-json", type=Path, default=Path("caches/deberta_v3_large_64a8c8ea_tok/config.json"))
    parser.add_argument("--plan", type=Path, default=Path("configs/aws_ce_p3b_deberta_v3_large.json"))
    parser.add_argument("--tokens-manifest", type=Path, default=Path("prepared/tokens_deberta_v3_large_20261201/manifest.json"))
    parser.add_argument("--owner", default="min536")
    parser.add_argument("--slug", default="reviewmatch-p3b-deberta-test-20261203")
    parser.add_argument("--max-test-queries", type=int, default=None, help="Optional cap for tiny CPU dry-run")
    parser.add_argument("--allow-dry-run", action="store_true", help="Skip gate_summary check for synthetic CPU dry-run")
    parser.add_argument("--dist", type=Path, required=True)
    parser.add_argument("--push", action="store_true", help="Upload private Kaggle dataset (unless --reuse-dataset) and push T4x2 kernel")
    args = parser.parse_args()

    col_start = int(args.col_start)
    col_end = int(args.col_end if args.col_end is not None else args.top_k)
    if not (0 <= col_start < col_end <= 150):
        raise ValueError(f"Invalid column range [{col_start}, {col_end}) inside 0..150")
    if args.push and args.target != "kaggle":
        raise ValueError("--push is only supported with --target kaggle")

    passing = []
    if not args.allow_dry_run:
        if args.gate_summary is None:
            raise ValueError("--gate-summary is required unless --allow-dry-run is set")
        gate = json.loads(args.gate_summary.read_text(encoding="utf-8"))
        passing = [k for k, v in gate.get("variants", {}).items() if not k.startswith("diag_") and v.get("two_stage_pass")]
        if not passing:
            raise ValueError(f"2-stage DEV gate did NOT pass ({list(gate.get('variants', {}))}); refusing to package")

    plan = json.loads(args.plan.read_text(encoding="utf-8"))
    tok_manifest = json.loads(args.tokens_manifest.read_text(encoding="utf-8"))
    special = tok_manifest["special_token_ids"]
    sep_id = int(special["sep"])
    pad_id = int(special["pad"])

    probe_q = 64 if args.target == "kaggle" else 4
    probe_file = f"dev_probe_{probe_q}x150.npy"

    ds_dir = args.dist / "dataset"
    k_dir = args.dist / "kernel"
    k_dir.mkdir(parents=True, exist_ok=False)

    if args.reuse_dataset:
        if args.reuse_receipt is None:
            raise ValueError("--reuse-receipt is required alongside --reuse-dataset")
        prev = json.loads(args.reuse_receipt.read_text(encoding="utf-8"))
        prev_sess = prev["session"]
        ds_slug = args.reuse_dataset
        weights_sha = prev_sess["weights_sha256"]
        deploy_sha = prev_sess["deploy_zip_sha256"]
        ds_manifest_sha = prev_sess["dataset_manifest_sha256"]
        expected_step = int(prev_sess["expected_step"])
        probe_file = prev_sess["dev_probe_file"]
        probe_q = int(prev_sess["probe_queries"])
    else:
        if args.run_dir is None:
            raise ValueError("--run-dir is required unless --reuse-dataset is set")
        training = json.loads((args.run_dir / "training.json").read_text(encoding="utf-8"))
        expected_step = int(training["completed_steps"])
        weights_path = args.run_dir / "checkpoint" / "weights_only.pt"
        dev_scores_path = args.run_dir / "dev" / "scores.npy"
        reordered_path = args.reordered_dir / "reordered_test_candidates_19858x150.npy"
        if not weights_path.is_file() or not dev_scores_path.is_file():
            raise FileNotFoundError(f"Expected weights_only.pt and dev/scores.npy under {args.run_dir}")
        if not reordered_path.is_file():
            raise FileNotFoundError(f"Missing {reordered_path}; run operations/build_p3b_test_topk.py first")

        dev_probe = np.load(dev_scores_path, allow_pickle=False)[:probe_q].astype(np.float32)
        if dev_probe.shape != (probe_q, 150) or not np.isfinite(dev_probe).all():
            raise ValueError(f"Invalid DEV probe shape or non-finite values: {dev_probe.shape}")

        ds_dir.mkdir(parents=True, exist_ok=False)
        shutil.copyfile(weights_path, ds_dir / "weights_only.pt")
        shutil.copyfile(args.deploy_zip, ds_dir / "deploy_bundle.bin")
        shutil.copyfile(args.config_json, ds_dir / "config.json")
        shutil.copyfile(reordered_path, ds_dir / "reordered_test_candidates.npy")
        np.save(ds_dir / probe_file, dev_probe, allow_pickle=False)

        weights_sha = sha(ds_dir / "weights_only.pt")
        deploy_sha = sha(ds_dir / "deploy_bundle.bin")
        reordered_sha = sha(ds_dir / "reordered_test_candidates.npy")
        ds_manifest = {
            "weights_sha256": weights_sha,
            "deploy_zip_sha256": deploy_sha,
            "config_sha256": sha(ds_dir / "config.json"),
            "reordered_test_candidates_sha256": reordered_sha,
            "dev_probe_file": probe_file,
            "dev_probe_sha256": sha(ds_dir / probe_file),
            "passing_variants": passing,
            "step": expected_step,
            "target": args.target,
            "col_range": [col_start, col_end],
            "probe_only": bool(args.probe_only),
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

    if args.target == "aws":
        parts = [[col_start, col_end]]
        probe_ranges = [[0, 150]]
        max_seconds = 75600
    else:
        span = col_end - col_start
        mid = col_start + span // 2
        if span >= 2:
            parts = [[col_start, mid], [mid, col_end]]
            probe_ranges = [[0, 75], [75, 150]]
        else:
            parts = [[col_start, col_end]]
            probe_ranges = [[0, 150]]
        max_seconds = 41400

    max_vram_gib = args.max_vram_gib if args.max_vram_gib is not None else (13.5 if args.target == "kaggle" else None)
    session = {
        "name": args.slug,
        "seed": int(plan["seed"]),
        "deterministic": bool(plan["trials"][0].get("deterministic", plan.get("deterministic", True))),
        "dropout": float(plan["trials"][0]["dropout"]),
        "expected_step": expected_step,
        "sep_id": sep_id,
        "pad_id": pad_id,
        "layout": plan["input"],
        "parts": parts,
        "max_seconds": max_seconds,
        "reserve_seconds": 1800,
        "scoring": {"pairs_per_batch": 256, "token_budget": int(args.token_budget), "shard_queries": 512},
        "weights_sha256": weights_sha,
        "deploy_zip_sha256": deploy_sha,
        "dataset_manifest_sha256": ds_manifest_sha,
        "test_candidates_file": "reordered_test_candidates.npy",
        "dev_probe_file": probe_file,
        "probe_queries": probe_q,
        "probe_cols": 8,
        "probe_batch": 256,
        "probe_ranges": probe_ranges,
        "probe_only": bool(args.probe_only),
        "max_vram_gib": max_vram_gib,
    }
    if args.max_test_queries is not None:
        session["max_test_queries"] = int(args.max_test_queries)

    template = Path("operations/kaggle_p3a_test_session.py").read_text(encoding="utf-8")
    if template.count("\nSESSION = {}\n") != 1:
        raise ValueError("Template marker missing in operations/kaggle_p3a_test_session.py")
    filled = template.replace("\nSESSION = {}\n", f"\nSESSION = json.loads({repr(json.dumps(session))})\n")
    compile(filled, "kaggle_p3a_test_session.py", "exec")
    (k_dir / "kaggle_p3a_test_session.py").write_text(filled, encoding="utf-8")
    if ds_dir.exists():
        (ds_dir / "kaggle_p3a_test_session.py").write_text(filled, encoding="utf-8")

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
    write_json(args.dist / "receipt.json", {
        "target": args.target,
        "col_range": [col_start, col_end],
        "probe_only": bool(args.probe_only),
        "reused_dataset": bool(args.reuse_dataset),
        "dataset": ds_slug,
        "kernel": k_slug,
        "passing_variants": passing,
        "session": session,
    })
    print(json.dumps({"packaged": True, "target": args.target, "col_range": [col_start, col_end],
                      "probe_only": args.probe_only, "parts": parts, "dataset": ds_slug, "dist": str(args.dist)}, indent=2))

    if args.push:
        if not args.reuse_dataset:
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
        else:
            print(f"Reusing existing private Kaggle dataset: {ds_slug}", flush=True)
        print("Pushing private Kaggle T4x2 kernel...", flush=True)
        subprocess.run(KAGGLE + ["kernels", "push", "-p", str(k_dir), "--accelerator", "NvidiaTeslaT4"], check=True)
        print(f"Kernel pushed: {k_slug}", flush=True)


if __name__ == "__main__":
    main()
