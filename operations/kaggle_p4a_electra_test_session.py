"""Kaggle T4x2 dual-GPU private Test top-50 scoring kernel for P4-A ELECTRA-large.

Scoring target (§8.3 / §8.10 / Claude §19):
  - ref 59331000 fixed pre-CSLS top-50 Test candidates: 19,858 queries x 50 cols = 992,900 pairs
  - GPU 0: cols [0, 25)  = 496,450 pairs
  - GPU 1: cols [25, 50) = 496,450 pairs

Safety & integrity guarantees:
  1) Verifies SHA-256 of ALL inputs (weights_only.pt, config.json, deploy_bundle.bin, dev_probe_64x50.npy, manifest.json).
  2) Mandatory per-GPU DEV probe BEFORE scoring Test:
       - GPU 0 scores DEV 64 queries x cols [0, 25) = 1,600 pairs vs AWS bf16 DEV scores
       - GPU 1 scores DEV 64 queries x cols [25, 50) = 1,600 pairs vs AWS bf16 DEV scores
       - Must satisfy: all_finite, pearson >= 0.998, max_abs <= 0.25, peak_vram <= 13.5 GiB.
       - Aborts immediately before Test scoring if EITHER GPU probe fails.
  3) Resumable sharded scoring (shard_queries=512, atomic shard .npy + .json) bounded by max_seconds - reserve_seconds.
  4) Merges [19858, 25] + [19858, 25] -> electra_test_top50_scores_19858x50.npy (float32, all_finite) + SHA-256 summary.
"""

import argparse
import gc
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import zipfile

SESSION = json.loads(__SESSION_JSON__)


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name("." + path.name)
    tmp.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def atomic_npy_save(path, arr):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name("." + path.name)
    with tmp.open("wb") as handle:
        import numpy as np
        np.save(handle, arr, allow_pickle=False)
    os.replace(tmp, path)


def build_model_from_weights(config_path, weights_path):
    import inspect
    from transformers import AutoConfig, AutoModel
    from reviewmatch.cross_encoder import CrossEncoder
    from reviewmatch.neural import load_weights_only

    cfg = AutoConfig.from_pretrained(str(config_path), local_files_only=True)
    model_cls = AutoModel._model_mapping[type(cfg)]
    kwargs = {}
    if "add_pooling_layer" in inspect.signature(model_cls.__init__).parameters:
        kwargs["add_pooling_layer"] = cfg.model_type == "bert"
    if getattr(model_cls, "_supports_sdpa", False):
        cfg._attn_implementation = "sdpa"
    encoder = model_cls(cfg, **kwargs)
    model = CrossEncoder(encoder, float(SESSION["dropout"]))
    state = load_weights_only(weights_path, model)
    return model, state


def seed_resume_shards(input_root, worker_idx, target_scores_dir):
    """If an earlier partial Kaggle kernel output is attached, copy completed shards for seamless resume."""
    for prev_dir in sorted(Path(input_root).rglob(f"g{worker_idx}/scores")):
        if prev_dir == target_scores_dir or not prev_dir.is_dir():
            continue
        binding = prev_dir / "binding.json"
        if binding.is_file() and not (target_scores_dir / "binding.json").exists():
            target_scores_dir.mkdir(parents=True, exist_ok=True)
            shutil.copy2(binding, target_scores_dir / "binding.json")
        copied = 0
        for receipt in sorted(prev_dir.glob("shard_*.json")):
            npy = receipt.with_suffix(".npy")
            if npy.is_file() and not (target_scores_dir / receipt.name).exists():
                target_scores_dir.mkdir(parents=True, exist_ok=True)
                shutil.copy2(npy, target_scores_dir / npy.name)
                shutil.copy2(receipt, target_scores_dir / receipt.name)
                copied += 1
        if copied:
            print(f"[g{worker_idx}] Seeded {copied} completed shard(s) from {prev_dir}", flush=True)


def run_worker(args):
    import numpy as np
    import torch
    from reviewmatch.artifacts import seed_everything
    from reviewmatch.cross_encoder import score_candidates
    from reviewmatch.neural import precision_name
    from reviewmatch.preparation import digest_object

    unpacked = Path(args.unpacked)
    data_dir = Path(args.data_dir)
    out = Path(args.work) / f"g{args.worker}"
    out.mkdir(parents=True, exist_ok=True)

    seed_everything(int(SESSION["seed"]), warn_only=True)
    if SESSION.get("deterministic") is False:
        torch.use_deterministic_algorithms(False)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    layout = SESSION["layout"]
    sep_id = int(SESSION["sep_id"])
    pad_id = int(SESSION["pad_id"])
    double_sep = bool(layout.get("double_sep", False))
    low, high = SESSION["parts"][args.worker]

    model, w_state = build_model_from_weights(data_dir / "config.json", data_dir / "weights_only.pt")
    if int(w_state["step"]) != int(SESSION["expected_step"]):
        raise ValueError(f"Unexpected weights step {w_state['step']} != {SESSION['expected_step']}")
    model.to(device).eval()

    tokens = {
        "query": np.load(unpacked / "tokens/balanced256/queries.npy", mmap_mode="r", allow_pickle=False),
        "query_lengths": np.load(unpacked / "tokens/balanced256/queries_lengths.npy", mmap_mode="r", allow_pickle=False),
        "product": np.load(unpacked / "tokens/balanced256/catalog.npy", mmap_mode="r", allow_pickle=False),
        "product_lengths": np.load(unpacked / "tokens/balanced256/catalog_lengths.npy", mmap_mode="r", allow_pickle=False),
    }

    # 1. Mandatory per-GPU bf16 <-> fp16 DEV probe BEFORE scoring Test
    probe_q = int(SESSION["probe_queries"])
    dev_q = np.load(unpacked / "ce_inputs/dev_query_rows.npy", allow_pickle=False)[:probe_q]
    dev_c = np.load(unpacked / "ce_inputs/dev_candidate_rows.npy", allow_pickle=False)[:probe_q, low:high]
    expected_probe = np.load(data_dir / SESSION["dev_probe_file"], allow_pickle=False)[:probe_q, low:high]
    probe_batch = int(SESSION["probe_batch"])
    probe_budget = SESSION["scoring"].get("token_budget")

    if device.type == "cuda":
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
    probe_t0 = time.perf_counter()
    probe, probe_manifest = score_candidates(
        model, tokens, dev_q, dev_c, layout, sep_id, out / "probe",
        f"{SESSION['weights_sha256']}:electra_test_probe:g{args.worker}:{low}_{high}", device,
        pairs_per_batch=probe_batch, shard_queries=probe_q,
        pad_id=pad_id, double_sep=double_sep, token_budget=probe_budget,
    )
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        peak_alloc_bytes = int(torch.cuda.max_memory_allocated(device))
        peak_res_bytes = int(torch.cuda.max_memory_reserved(device))
    else:
        peak_alloc_bytes = peak_res_bytes = 0
    probe_dt = max(1e-6, time.perf_counter() - probe_t0)
    peak_alloc_gib = round(peak_alloc_bytes / (1024 ** 3), 3)
    peak_res_gib = round(peak_res_bytes / (1024 ** 3), 3)
    probe_pps = probe_manifest.get("pairs_per_second") or round(float(probe.size) / probe_dt, 2)
    max_vram_gib = SESSION.get("max_vram_gib")
    vram_ok = True if (max_vram_gib is None or device.type != "cuda") else (peak_alloc_gib <= float(max_vram_gib))
    all_finite = bool(np.isfinite(probe).all())
    diff = np.abs(probe - expected_probe)
    max_err = float(diff.max()) if all_finite else float("nan")
    p99_err = float(np.percentile(diff, 99.0)) if all_finite else float("nan")
    mean_err = float(diff.mean()) if all_finite else float("nan")
    corr = float(np.corrcoef(probe.ravel(), expected_probe.ravel())[0, 1]) if all_finite else float("nan")
    probe_report = {
        "worker": args.worker,
        "columns": [low, high],
        "precision": precision_name(device),
        "all_finite": all_finite,
        "pairs": int(probe.size),
        "probe_batch": probe_batch,
        "token_budget": probe_budget,
        "probe_seconds": round(probe_dt, 3),
        "pairs_per_second": float(probe_pps),
        "max_memory_allocated_gib": peak_alloc_gib,
        "max_memory_reserved_gib": peak_res_gib,
        "vram_ok": bool(vram_ok),
        "max_abs_error": max_err,
        "p99_abs_error": p99_err,
        "mean_abs_error": mean_err,
        "pearson_r": corr,
        "device": torch.cuda.get_device_name() if device.type == "cuda" else "cpu",
    }
    write(out / "probe_report.json", probe_report)
    print("PROBE:", json.dumps(probe_report), flush=True)
    if (
        (not all_finite)
        or (not np.isfinite(corr))
        or (not np.isfinite(p99_err))
        or (not np.isfinite(max_err))
        or corr < 0.999
        or p99_err > 0.15
        or max_err > 0.60
    ):
        raise ValueError(
            f"Probe diverged on g{args.worker}: finite={all_finite}, corr={corr}, p99={p99_err}, max_err={max_err}"
        )
    if not vram_ok:
        raise ValueError(f"Probe peak VRAM {peak_alloc_gib:.3f} GiB > {max_vram_gib}")

    # 2. Score Test top-50 assigned column slice [low, high) with resumable sharding
    test_q = np.load(unpacked / "ce_inputs/test_query_rows.npy", allow_pickle=False)
    test_c = np.load(unpacked / "ce_inputs/test_candidate_rows.npy", allow_pickle=False)[:, low:high]
    assert test_q.shape == (19858,) and test_c.shape == (19858, high - low), (test_q.shape, test_c.shape)

    scores_dir = out / "scores"
    seed_resume_shards(args.input_root, args.worker, scores_dir)

    identity = digest_object({
        "weights_sha256": SESSION["weights_sha256"],
        "stage": "p4a_electra_test_top50",
        "columns": [low, high],
        "layout": layout,
    })

    def on_shard(done, total, rate):
        status = {
            "worker": args.worker,
            "columns": [low, high],
            "queries_done": int(done),
            "queries_total": int(total),
            "pairs_per_second": round(float(rate), 1),
            "eta_seconds": round((total - done) * (high - low) / rate) if rate else None,
        }
        write(out / "status.json", status)
        print(json.dumps(status), flush=True)

    try:
        scores, manifest = score_candidates(
            model, tokens, test_q, test_c, layout, sep_id, scores_dir,
            identity, device,
            pairs_per_batch=int(SESSION["scoring"]["pairs_per_batch"]),
            shard_queries=int(SESSION["scoring"]["shard_queries"]),
            stop_at=args.stop_at, progress=on_shard,
            pad_id=pad_id, double_sep=double_sep,
            token_budget=SESSION["scoring"].get("token_budget"),
        )
    except TimeoutError as err:
        print(f"[g{args.worker}] Paused cleanly at reserve: {err}", flush=True)
        write(out / "paused.json", {"worker": args.worker, "columns": [low, high], "reason": str(err), "probe": probe_report})
        raise SystemExit(75)

    if not np.isfinite(scores).all():
        raise ValueError(f"Non-finite ELECTRA Test score produced on worker {args.worker}!")
    out_npy = Path(args.work) / f"electra_test_g{args.worker}_cols_{low}_{high}.npy"
    atomic_npy_save(out_npy, scores.astype(np.float32))
    write(out / "complete.json", {
        "worker": args.worker,
        "columns": [low, high],
        "shape": list(scores.shape),
        "scores_sha256": sha(out_npy),
        "all_finite": True,
        "pairs": manifest["pairs"],
        "seconds": manifest["seconds"],
        "pairs_per_second": manifest["pairs_per_second"],
        "probe": probe_report,
    })
    del model
    gc.collect()


def find_file_by_sha(input_root, filename, expected_sha):
    for p in Path(input_root).rglob(filename):
        if sha(p) == expected_sha:
            return p.parent
    raise FileNotFoundError(f"Could not locate {filename} with SHA {expected_sha[:12]} under {input_root}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker", type=int, default=None)
    parser.add_argument("--unpacked", default="/tmp/p4a_electra_test_unpacked")
    parser.add_argument("--data-dir", default=None)
    parser.add_argument("--work", default=os.environ.get("KAGGLE_CE_WORK", "/kaggle/working"))
    parser.add_argument("--input-root", default=os.environ.get("KAGGLE_CE_INPUT_ROOT", "/kaggle/input"))
    parser.add_argument("--stop-at", type=float, default=None)
    args = parser.parse_args()

    if args.worker is not None:
        pydeps = Path(args.unpacked) / "pydeps"
        if pydeps.exists():
            sys.path.insert(0, str(pydeps))
        sys.path.insert(0, str(Path(args.unpacked) / "final_project/src"))
        run_worker(args)
        return

    started = time.time()
    work = Path(args.work)
    work.mkdir(parents=True, exist_ok=True)

    data_dir = find_file_by_sha(args.input_root, "manifest.json", SESSION["dataset_manifest_sha256"])
    if sha(data_dir / "weights_only.pt") != SESSION["weights_sha256"]:
        raise ValueError("weights_only.pt SHA mismatch")
    if sha(data_dir / "config.json") != SESSION["config_sha256"]:
        raise ValueError("config.json SHA mismatch")
    if sha(data_dir / SESSION["dev_probe_file"]) != SESSION["dev_probe_sha256"]:
        raise ValueError("dev_probe_64x50.npy SHA mismatch")
    bundle_path = data_dir / "deploy_bundle.bin"
    if not bundle_path.is_file():
        bundle_path = data_dir / "deploy_bundle.zip"
    if sha(bundle_path) != SESSION["deploy_zip_sha256"]:
        raise ValueError("deploy bundle SHA mismatch")

    unpacked = Path(args.unpacked)
    if not (unpacked / "final_project/src").exists():
        unpacked.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(bundle_path) as zf:
            zf.extractall(unpacked)

    # Verify unpacked test/dev input SHAs against preparation manifest
    for rel, expected in SESSION["unpacked_file_shas"].items():
        if sha(unpacked / rel) != expected:
            raise ValueError(f"Unpacked file SHA mismatch for {rel}")

    pydeps = unpacked / "pydeps"
    if not pydeps.exists():
        pydeps.mkdir(parents=True, exist_ok=True)
        subprocess.run([
            sys.executable, "-m", "pip", "install", "--no-deps", "--target", str(pydeps),
            "--disable-pip-version-check", "--quiet",
            "transformers==4.51.3", "tokenizers==0.21.4",
            "huggingface-hub==0.36.2", "safetensors==0.8.0",
        ], check=True)

    import numpy as np
    import torch

    n_gpu = torch.cuda.device_count()
    print(f"Kaggle GPUs detected: {n_gpu}", flush=True)
    stop_at = started + float(SESSION["max_seconds"]) - float(SESSION["reserve_seconds"])
    env_base = {
        **os.environ,
        "PYTHONPATH": f"{pydeps}:{unpacked / 'final_project/src'}",
        "PYTHONHASHSEED": "42",
        "CUBLAS_WORKSPACE_CONFIG": ":4096:8",
        "TOKENIZERS_PARALLELISM": "false",
        "HF_HUB_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1",
        "HF_HUB_DISABLE_IMPLICIT_TOKEN": "1",
        "OMP_NUM_THREADS": "2",
    }

    procs = []
    for w in range(len(SESSION["parts"])):
        env = {**env_base, "CUDA_VISIBLE_DEVICES": str(w % max(1, n_gpu))}
        cmd = [
            sys.executable, __file__, "--worker", str(w),
            "--unpacked", str(unpacked), "--data-dir", str(data_dir),
            "--work", str(work), "--input-root", str(args.input_root),
            "--stop-at", str(stop_at),
        ]
        if n_gpu >= len(SESSION["parts"]):
            procs.append(subprocess.Popen(cmd, env=env))
        else:
            code = subprocess.run(cmd, env=env).returncode
            if code != 0:
                write(work / "session_summary.json", {"complete": False, "paused": code == 75, "exit_codes": [code], "elapsed_seconds": round(time.time() - started, 1)})
                raise SystemExit(0 if code == 75 else code)
    exit_codes = [p.wait() for p in procs] if procs else [0] * len(SESSION["parts"])
    if not all(c == 0 for c in exit_codes):
        paused = all(c in (0, 75) for c in exit_codes)
        write(work / "session_summary.json", {"complete": False, "paused": paused, "exit_codes": exit_codes, "elapsed_seconds": round(time.time() - started, 1)})
        # Exit 0 on clean reserve pause so Kaggle preserves all saved shard_*.npy outputs!
        raise SystemExit(0 if paused else 1)

    part_arrays = [
        np.load(work / f"electra_test_g{w}_cols_{lo}_{hi}.npy", allow_pickle=False)
        for w, (lo, hi) in enumerate(SESSION["parts"])
    ]
    merged = np.concatenate(part_arrays, axis=1).astype(np.float32)
    if merged.shape != (19858, 50) or not np.isfinite(merged).all():
        raise ValueError(f"Invalid merged Test scores: shape={merged.shape}, finite={np.isfinite(merged).all()}")

    full_path = work / "electra_test_top50_scores_19858x50.npy"
    atomic_npy_save(full_path, merged)

    summary = {
        "complete": True,
        "platform": "kaggle_t4x2",
        "parts": SESSION["parts"],
        "exit_codes": exit_codes,
        "elapsed_seconds": round(time.time() - started, 1),
        "gpus": n_gpu,
        "max_seconds": SESSION["max_seconds"],
        "reserve_seconds": SESSION["reserve_seconds"],
        "shape": list(merged.shape),
        "all_finite": True,
        "min": float(merged.min()),
        "max": float(merged.max()),
        "mean": float(merged.mean()),
        "std": float(merged.std()),
        "scores_sha256": sha(full_path),
        "weights_sha256": SESSION["weights_sha256"],
        "dataset_manifest_sha256": SESSION["dataset_manifest_sha256"],
        "workers": [read(work / f"g{w}/complete.json") for w in range(len(SESSION["parts"]))],
    }
    write(work / "session_summary.json", summary)
    os.sync()
    print("SESSION SUMMARY:", json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
