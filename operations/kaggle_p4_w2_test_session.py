"""Kaggle T4x2 dual-GPU Test scoring kernel for P4 Gate ② (P3-B window-2, cols 0..15 of top-30).

Method B split (docs/P4_DIRECTION_CLAUDE_20261204.md §15 & P3_EXECUTION_LOG §8.7):
  - Kaggle T4x2: cols 0..15 (GPU 0: cols 0..8 = 112,544 pairs; GPU 1: cols 8..15 = 98,476 pairs)
  - Colab T4   : cols 15..30 (211,020 pairs, user-executed companion notebook)

Verifies SHA-256 of all inputs (weights_only.pt, deploy_bundle.bin, manifests, all w2_test .npy files),
runs exact S4 1,024-pair (64x8x2) bf16<->fp16 DEV probe, scores active Test w2 queries (14,068/19,858),
checks all_finite, scatters into (19858, 15) float32 (NaN on 5,790 inactive rows, 0 inf), and saves atomically.
"""

import argparse
import gc
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import zipfile

SESSION = {}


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
    from transformers import AutoConfig, AutoModel
    import inspect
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


def run_worker(args):
    import numpy as np
    import torch
    from reviewmatch.artifacts import seed_everything
    from reviewmatch.cross_encoder import score_candidates
    from reviewmatch.neural import precision_name
    from reviewmatch.preparation import digest_object

    unpacked = Path(args.unpacked)
    p3b_dir = Path(args.p3b_dir)
    w2_dir = Path(args.w2_dir)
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

    model, w_state = build_model_from_weights(p3b_dir / "config.json", p3b_dir / "weights_only.pt")
    if int(w_state["step"]) != int(SESSION["expected_step"]):
        raise ValueError(f"Unexpected weights step {w_state['step']} != {SESSION['expected_step']}")
    model.to(device).eval()

    cat_tokens = np.load(unpacked / "tokens/balanced256/catalog.npy", mmap_mode="r", allow_pickle=False)
    cat_lengths = np.load(unpacked / "tokens/balanced256/catalog_lengths.npy", mmap_mode="r", allow_pickle=False)

    # 1. Exact S4 1,024-pair (64x8 per GPU) bf16<->fp16 DEV probe before scoring Test
    probe_tokens = {
        "query": np.load(unpacked / "tokens/balanced256/queries.npy", mmap_mode="r", allow_pickle=False),
        "query_lengths": np.load(unpacked / "tokens/balanced256/queries_lengths.npy", mmap_mode="r", allow_pickle=False),
        "product": cat_tokens,
        "product_lengths": cat_lengths,
    }
    probe_q = int(SESSION["probe_queries"])
    probe_c = int(SESSION["probe_cols"])
    dev_q = np.load(unpacked / "ce_inputs/dev_query_rows.npy", allow_pickle=False)[:probe_q]
    dev_c = np.load(unpacked / "ce_inputs/dev_candidate_rows.npy", allow_pickle=False)[:probe_q]
    p_low, p_high = SESSION["probe_ranges"][args.worker]
    sel = np.linspace(p_low, p_high - 1, probe_c, dtype=int)
    expected_probe = np.load(p3b_dir / SESSION["dev_probe_file"], allow_pickle=False)[:probe_q, sel]
    probe_batch = int(SESSION["probe_batch"])
    probe_budget = SESSION["scoring"].get("token_budget")

    if device.type == "cuda":
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
    probe_t0 = time.perf_counter()
    probe, probe_manifest = score_candidates(
        model, probe_tokens, dev_q, dev_c[:, sel], layout, sep_id, out / "probe",
        f"{SESSION['weights_sha256']}:w2_test_probe:g{args.worker}", device,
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
    mean_err = float(diff.mean()) if all_finite else float("nan")
    corr = float(np.corrcoef(probe.ravel(), expected_probe.ravel())[0, 1]) if all_finite else float("nan")
    probe_report = {
        "worker": args.worker, "precision": precision_name(device), "all_finite": all_finite,
        "pairs": int(probe.size), "probe_batch": probe_batch, "token_budget": probe_budget,
        "probe_seconds": round(probe_dt, 3), "pairs_per_second": float(probe_pps),
        "max_memory_allocated_gib": peak_alloc_gib, "max_memory_reserved_gib": peak_res_gib,
        "vram_ok": bool(vram_ok), "max_abs_error": max_err, "mean_abs_error": mean_err,
        "pearson_r": corr, "device": torch.cuda.get_device_name() if device.type == "cuda" else "cpu",
    }
    write(out / "probe_report.json", probe_report)
    print("PROBE:", json.dumps(probe_report), flush=True)
    if (not all_finite) or (not np.isfinite(corr)) or (not np.isfinite(max_err)) or corr < 0.998 or max_err > 0.25:
        raise ValueError(f"Probe diverged: finite={all_finite}, corr={corr}, max_err={max_err}")
    if not vram_ok:
        raise ValueError(f"Probe peak VRAM {peak_alloc_gib:.3f} GiB > {max_vram_gib}")

    # 2. Score active Test w2 queries on assigned column slice [low, high)
    active_queries = np.load(w2_dir / "test_w2_active_queries.npy", mmap_mode="r", allow_pickle=False)
    active_lengths = np.load(w2_dir / "test_w2_active_lengths.npy", mmap_mode="r", allow_pickle=False)
    active_idx = np.load(w2_dir / "test_w2_active_idx.npy", allow_pickle=False).astype(np.int64)
    top30_cands = np.load(w2_dir / "test_w2_top30_cands.npy", allow_pickle=False)

    w2_tokens = {
        "query": active_queries,
        "query_lengths": active_lengths,
        "product": cat_tokens,
        "product_lengths": cat_lengths,
    }
    local_q_rows = np.arange(len(active_idx), dtype=np.int64)
    cand_slice = top30_cands[active_idx, low:high]
    identity = digest_object({
        "weights_sha256": SESSION["weights_sha256"],
        "stage": "p2_test_w2_top30",
        "columns": [low, high],
        "layout": layout,
    })

    def on_shard(done, total, rate):
        status = {
            "worker": args.worker, "columns": [low, high],
            "queries_done": int(done), "queries_total": int(total),
            "pairs_per_second": round(float(rate), 1),
            "eta_seconds": round((total - done) * (high - low) / rate) if rate else None,
        }
        write(out / "status.json", status)
        print(json.dumps(status), flush=True)

    scores, manifest = score_candidates(
        model, w2_tokens, local_q_rows, cand_slice, layout, sep_id, out / "scores",
        identity, device,
        pairs_per_batch=int(SESSION["scoring"]["pairs_per_batch"]),
        shard_queries=int(SESSION["scoring"]["shard_queries"]),
        stop_at=args.stop_at, progress=on_shard,
        pad_id=pad_id, double_sep=double_sep,
        token_budget=SESSION["scoring"].get("token_budget"),
    )
    if not np.isfinite(scores).all():
        raise ValueError(f"Non-finite Test w2 score produced on worker {args.worker}!")
    out_npy = Path(args.work) / f"p2_test_w2_g{args.worker}_cols_{low}_{high}.npy"
    atomic_npy_save(out_npy, scores.astype(np.float32))
    write(out / "complete.json", {
        "worker": args.worker, "columns": [low, high], "shape": list(scores.shape),
        "scores_sha256": sha(out_npy), "all_finite": True,
        "pairs": manifest["pairs"], "seconds": manifest["seconds"],
        "pairs_per_second": manifest["pairs_per_second"], "probe": probe_report,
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
    parser.add_argument("--unpacked", default="/tmp/p4_w2_test_unpacked")
    parser.add_argument("--p3b-dir", default=None)
    parser.add_argument("--w2-dir", default=None)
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

    p3b_dir = find_file_by_sha(args.input_root, "manifest.json", SESSION["p3b_dataset_manifest_sha256"])
    w2_dir = find_file_by_sha(args.input_root, "w2_test_manifest.json", SESSION["w2_manifest_sha256"])
    if sha(p3b_dir / "weights_only.pt") != SESSION["weights_sha256"]:
        raise ValueError("weights_only.pt SHA mismatch")
    bundle_path = p3b_dir / "deploy_bundle.bin"
    if not bundle_path.is_file():
        bundle_path = p3b_dir / "deploy_bundle.zip"
    if sha(bundle_path) != SESSION["deploy_zip_sha256"]:
        raise ValueError("deploy bundle SHA mismatch")
    for fname, expected in SESSION["w2_file_shas"].items():
        if sha(w2_dir / fname) != expected:
            raise ValueError(f"w2 input SHA mismatch for {fname}")

    unpacked = Path(args.unpacked)
    if not (unpacked / "final_project/src").exists():
        unpacked.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(bundle_path) as zf:
            zf.extractall(unpacked)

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
            "--unpacked", str(unpacked), "--p3b-dir", str(p3b_dir),
            "--w2-dir", str(w2_dir), "--work", str(work), "--stop-at", str(stop_at),
        ]
        if n_gpu >= len(SESSION["parts"]):
            procs.append(subprocess.Popen(cmd, env=env))
        else:
            code = subprocess.run(cmd, env=env).returncode
            if code != 0:
                raise SystemExit(code)
    exit_codes = [p.wait() for p in procs] if procs else [0] * len(SESSION["parts"])
    if not all(c == 0 for c in exit_codes):
        write(work / "session_summary.json", {"complete": False, "exit_codes": exit_codes, "elapsed_seconds": round(time.time() - started, 1)})
        raise SystemExit(1)

    c_start, c_end = SESSION["col_range"]
    width = c_end - c_start
    active_idx = np.load(w2_dir / "test_w2_active_idx.npy", allow_pickle=False).astype(np.int64)
    part_arrays = [
        np.load(work / f"p2_test_w2_g{w}_cols_{lo}_{hi}.npy", allow_pickle=False)
        for w, (lo, hi) in enumerate(SESSION["parts"])
    ]
    merged_active = np.concatenate(part_arrays, axis=1).astype(np.float32)
    if merged_active.shape != (len(active_idx), width) or not np.isfinite(merged_active).all():
        raise ValueError(f"Invalid merged_active: shape={merged_active.shape}, finite={np.isfinite(merged_active).all()}")

    full_mat = np.full((19858, width), np.nan, dtype=np.float32)
    full_mat[active_idx] = merged_active
    active_path = work / f"p2_test_w2_active_cols_{c_start}_{c_end}.npy"
    full_path = work / f"p2_test_w2_cols_{c_start}_{c_end}.npy"
    atomic_npy_save(active_path, merged_active)
    atomic_npy_save(full_path, full_mat)

    summary = {
        "complete": True,
        "platform": "kaggle_t4x2",
        "col_range": [c_start, c_end],
        "parts": SESSION["parts"],
        "exit_codes": exit_codes,
        "elapsed_seconds": round(time.time() - started, 1),
        "gpus": n_gpu,
        "max_seconds": SESSION["max_seconds"],
        "reserve_seconds": SESSION["reserve_seconds"],
        "active_queries": int(len(active_idx)),
        "shape_active": list(merged_active.shape),
        "shape_full": list(full_mat.shape),
        "finite_cells": int(np.isfinite(full_mat).sum()),
        "nan_cells": int(np.isnan(full_mat).sum()),
        "inf_cells": int(np.isinf(full_mat).sum()),
        "min": float(merged_active.min()),
        "max": float(merged_active.max()),
        "mean": float(merged_active.mean()),
        "std": float(merged_active.std()),
        "active_sha256": sha(active_path),
        "full_sha256": sha(full_path),
        "w2_manifest_sha256": SESSION["w2_manifest_sha256"],
        "weights_sha256": SESSION["weights_sha256"],
        "workers": [read(work / f"g{w}/complete.json") for w in range(len(SESSION["parts"]))],
    }
    write(work / "session_summary.json", summary)
    os.sync()
    print("SESSION SUMMARY:", json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
