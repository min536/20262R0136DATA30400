"""Kaggle T4x2 dual-GPU DEV-only session for P4 Gate ① (P3-B extra-50) -> Gate ② (P3-B window-2 top-30).

Strictly sequential between stages:
  1) Both GPUs run exact S4 1,024-pair (64x8x2) bf16<->fp16 DEV probe (probe_batch=256, token_budget=32768, deterministic=false).
  2) Gate ①: GPU 0 (cols 0..25) & GPU 1 (cols 25..50) score DEV extra-50 (4,000x50 = 200,000 pairs).
     Main waits, checks all_finite, saves & flushes p1_dev_extra50_scores_4000x50.npy + p1_summary.json BEFORE starting ②.
  3) Gate ② (only if remaining time before stop_at >= min_stage2_seconds):
     GPU 0 (cols 0..15) & GPU 1 (cols 15..30) score DEV window-2 top-30 on active w2 queries (length > 6).
     Main waits, checks all_finite on active cells (NaN on inactive), saves p2_dev_w2_top30_scores_4000x30.npy + p2_summary.json.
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
    gate_dir = Path(args.gate_dir)
    stage = args.stage
    out = Path(args.work) / f"{stage}_g{args.worker}"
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

    model, w_state = build_model_from_weights(p3b_dir / "config.json", p3b_dir / "weights_only.pt")
    if int(w_state["step"]) != int(SESSION["expected_step"]):
        raise ValueError(f"Unexpected weights step {w_state['step']} != {SESSION['expected_step']}")
    model.to(device).eval()

    cat_tokens = np.load(unpacked / "tokens/balanced256/catalog.npy", mmap_mode="r", allow_pickle=False)
    cat_lengths = np.load(unpacked / "tokens/balanced256/catalog_lengths.npy", mmap_mode="r", allow_pickle=False)

    if stage == "p1":
        tokens = {
            "query": np.load(unpacked / "tokens/balanced256/queries.npy", mmap_mode="r", allow_pickle=False),
            "query_lengths": np.load(unpacked / "tokens/balanced256/queries_lengths.npy", mmap_mode="r", allow_pickle=False),
            "product": cat_tokens,
            "product_lengths": cat_lengths,
        }

        # Exact S4 1,024-pair (64x8 per GPU) bf16<->fp16 DEV probe before scoring
        probe_q = int(SESSION["probe_queries"])
        probe_c = int(SESSION["probe_cols"])
        dev_q_all = np.load(unpacked / "ce_inputs/dev_query_rows.npy", allow_pickle=False)
        dev_c_base = np.load(unpacked / "ce_inputs/dev_candidate_rows.npy", allow_pickle=False)[:probe_q]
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
            model, tokens, dev_q_all[:probe_q], dev_c_base[:, sel], layout, sep_id, out / "probe",
            f"{SESSION['weights_sha256']}:p4_probe:g{args.worker}", device,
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

        low, high = SESSION["p1_parts"][args.worker]
        dev_extra50 = np.load(gate_dir / "dev_extra50_rows.npy", allow_pickle=False)
        cand_slice = dev_extra50[:, low:high]
        identity = digest_object({"weights_sha256": SESSION["weights_sha256"], "stage": "p1_dev_extra50", "columns": [low, high], "layout": layout})

        def on_shard(done, total, rate):
            status = {"stage": "p1", "worker": args.worker, "queries_done": int(done), "queries_total": int(total),
                      "pairs_per_second": round(float(rate), 1),
                      "eta_seconds": round((total - done) * (high - low) / rate) if rate else None}
            write(out / "status.json", status)
            print(json.dumps(status), flush=True)

        scores, manifest = score_candidates(
            model, tokens, dev_q_all, cand_slice, layout, sep_id, out / "scores",
            identity, device,
            pairs_per_batch=int(SESSION["scoring"]["pairs_per_batch"]),
            shard_queries=int(SESSION["scoring"]["shard_queries"]),
            stop_at=args.stop_at, progress=on_shard,
            pad_id=pad_id, double_sep=double_sep,
            token_budget=SESSION["scoring"].get("token_budget"),
        )
        if not np.isfinite(scores).all():
            raise ValueError("Non-finite score produced in p1!")
        out_npy = Path(args.work) / f"p1_dev_extra50_g{args.worker}.npy"
        np.save(out_npy, scores.astype(np.float32), allow_pickle=False)
        write(out / "complete.json", {
            "stage": "p1", "worker": args.worker, "columns": [low, high], "shape": list(scores.shape),
            "scores_sha256": sha(out_npy), "all_finite": True,
            "pairs": manifest["pairs"], "seconds": manifest["seconds"],
            "pairs_per_second": manifest["pairs_per_second"], "probe": probe_report,
        })

    elif stage == "p2":
        tokens = {
            "query": np.load(gate_dir / "dev_w2_queries.npy", mmap_mode="r", allow_pickle=False),
            "query_lengths": np.load(gate_dir / "dev_w2_lengths.npy", mmap_mode="r", allow_pickle=False),
            "product": cat_tokens,
            "product_lengths": cat_lengths,
        }
        active_idx = np.load(gate_dir / "dev_w2_active_idx.npy", allow_pickle=False).astype(np.int64)
        top30_cands = np.load(gate_dir / "dev_w2_top30_cands.npy", allow_pickle=False)
        low, high = SESSION["p2_parts"][args.worker]
        cand_slice = top30_cands[active_idx, low:high]
        identity = digest_object({"weights_sha256": SESSION["weights_sha256"], "stage": "p2_dev_w2_top30", "columns": [low, high], "layout": layout})

        def on_shard(done, total, rate):
            status = {"stage": "p2", "worker": args.worker, "queries_done": int(done), "queries_total": int(total),
                      "pairs_per_second": round(float(rate), 1),
                      "eta_seconds": round((total - done) * (high - low) / rate) if rate else None}
            write(out / "status.json", status)
            print(json.dumps(status), flush=True)

        scores, manifest = score_candidates(
            model, tokens, active_idx, cand_slice, layout, sep_id, out / "scores",
            identity, device,
            pairs_per_batch=int(SESSION["scoring"]["pairs_per_batch"]),
            shard_queries=int(SESSION["scoring"]["shard_queries"]),
            stop_at=args.stop_at, progress=on_shard,
            pad_id=pad_id, double_sep=double_sep,
            token_budget=SESSION["scoring"].get("token_budget"),
        )
        if not np.isfinite(scores).all():
            raise ValueError("Non-finite score produced in p2!")
        out_npy = Path(args.work) / f"p2_dev_w2_g{args.worker}.npy"
        np.save(out_npy, scores.astype(np.float32), allow_pickle=False)
        write(out / "complete.json", {
            "stage": "p2", "worker": args.worker, "columns": [low, high], "shape": list(scores.shape),
            "scores_sha256": sha(out_npy), "all_finite": True,
            "pairs": manifest["pairs"], "seconds": manifest["seconds"],
            "pairs_per_second": manifest["pairs_per_second"],
        })
    else:
        raise ValueError(f"Unknown stage: {stage}")

    del model
    gc.collect()


def find_file_by_sha(input_root, filename, expected_sha):
    for p in Path(input_root).rglob(filename):
        if sha(p) == expected_sha:
            return p.parent
    raise FileNotFoundError(f"Could not locate {filename} with SHA {expected_sha[:12]} under {input_root}")


def run_parallel_stage(stage, n_workers, n_gpu, unpacked, p3b_dir, gate_dir, work, stop_at, env_base):
    procs = []
    for w in range(n_workers):
        env = {**env_base, "CUDA_VISIBLE_DEVICES": str(w % max(1, n_gpu))}
        cmd = [
            sys.executable, __file__,
            "--stage", stage, "--worker", str(w),
            "--unpacked", str(unpacked), "--p3b-dir", str(p3b_dir),
            "--gate-dir", str(gate_dir), "--work", str(work),
            "--stop-at", str(stop_at),
        ]
        if n_gpu >= n_workers:
            procs.append(subprocess.Popen(cmd, env=env))
        else:
            code = subprocess.run(cmd, env=env).returncode
            if code != 0:
                return [code] * n_workers
    return [p.wait() for p in procs] if procs else [0] * n_workers


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", default=None)
    parser.add_argument("--worker", type=int, default=None)
    parser.add_argument("--unpacked", default="/tmp/p4_dev_unpacked")
    parser.add_argument("--p3b-dir", default=None)
    parser.add_argument("--gate-dir", default=None)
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
    gate_dir = find_file_by_sha(args.input_root, "p4_dev_manifest.json", SESSION["gate_manifest_sha256"])
    if sha(p3b_dir / "weights_only.pt") != SESSION["weights_sha256"]:
        raise ValueError("weights_only.pt SHA mismatch")
    bundle_path = p3b_dir / "deploy_bundle.bin"
    if not bundle_path.is_file():
        bundle_path = p3b_dir / "deploy_bundle.zip"
    if sha(bundle_path) != SESSION["deploy_zip_sha256"]:
        raise ValueError("deploy bundle SHA mismatch")
    for fname, expected in SESSION["gate_file_shas"].items():
        if sha(gate_dir / fname) != expected:
            raise ValueError(f"Gate input SHA mismatch for {fname}")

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

    # --- STAGE 1 (Gate ①): P3-B DEV extra-50 ---
    p1_t0 = time.time()
    p1_codes = run_parallel_stage("p1", len(SESSION["p1_parts"]), n_gpu, unpacked, p3b_dir, gate_dir, work, stop_at, env_base)
    p1_dt = round(time.time() - p1_t0, 1)
    if not all(c == 0 for c in p1_codes):
        write(work / "session_summary.json", {"complete": False, "stage1_exit_codes": p1_codes, "elapsed_seconds": round(time.time() - started, 1)})
        raise SystemExit(1)

    p1_arrays = [np.load(work / f"p1_dev_extra50_g{w}.npy", allow_pickle=False) for w in range(len(SESSION["p1_parts"]))]
    p1_merged = np.concatenate(p1_arrays, axis=1).astype(np.float32)
    if p1_merged.shape != (4000, 50) or not np.isfinite(p1_merged).all():
        raise ValueError(f"Invalid p1_merged: shape={p1_merged.shape}, finite={np.isfinite(p1_merged).all()}")
    p1_path = work / "p1_dev_extra50_scores_4000x50.npy"
    np.save(p1_path, p1_merged, allow_pickle=False)
    p1_summary = {
        "complete": True,
        "exit_codes": p1_codes,
        "elapsed_seconds": p1_dt,
        "shape": list(p1_merged.shape),
        "all_finite": True,
        "min": float(p1_merged.min()),
        "max": float(p1_merged.max()),
        "mean": float(p1_merged.mean()),
        "std": float(p1_merged.std()),
        "merged_sha256": sha(p1_path),
        "workers": [read(work / f"p1_g{w}/complete.json") for w in range(len(SESSION["p1_parts"]))],
    }
    write(work / "p1_summary.json", p1_summary)
    os.sync()
    print("STAGE 1 (Gate ①) SAVED:", json.dumps(p1_summary, indent=2), flush=True)

    # --- STAGE 2 (Gate ②): P3-B DEV window-2 top-30 ---
    p2_summary = None
    remaining = stop_at - time.time()
    min_s2 = float(SESSION.get("min_stage2_seconds", 900))
    if not SESSION.get("run_stage2", True):
        p2_summary = {"skipped": True, "reason": "run_stage2=False"}
    elif remaining < min_s2:
        p2_summary = {"skipped": True, "reason": f"remaining_seconds={round(remaining, 1)} < min_stage2_seconds={min_s2}"}
    else:
        p2_t0 = time.time()
        p2_codes = run_parallel_stage("p2", len(SESSION["p2_parts"]), n_gpu, unpacked, p3b_dir, gate_dir, work, stop_at, env_base)
        p2_dt = round(time.time() - p2_t0, 1)
        if not all(c == 0 for c in p2_codes):
            p2_summary = {"complete": False, "exit_codes": p2_codes, "elapsed_seconds": p2_dt}
        else:
            active_idx = np.load(gate_dir / "dev_w2_active_idx.npy", allow_pickle=False).astype(np.int64)
            p2_arrays = [np.load(work / f"p2_dev_w2_g{w}.npy", allow_pickle=False) for w in range(len(SESSION["p2_parts"]))]
            p2_active = np.concatenate(p2_arrays, axis=1).astype(np.float32)
            if p2_active.shape != (len(active_idx), 30) or not np.isfinite(p2_active).all():
                raise ValueError(f"Invalid p2_active: shape={p2_active.shape}, finite={np.isfinite(p2_active).all()}")
            p2_full = np.full((4000, 30), np.nan, dtype=np.float32)
            p2_full[active_idx] = p2_active
            p2_path = work / "p2_dev_w2_top30_scores_4000x30.npy"
            np.save(p2_path, p2_full, allow_pickle=False)
            p2_summary = {
                "complete": True,
                "exit_codes": p2_codes,
                "elapsed_seconds": p2_dt,
                "shape": list(p2_full.shape),
                "active_queries": int(len(active_idx)),
                "finite_cells": int(np.isfinite(p2_full).sum()),
                "nan_cells": int(np.isnan(p2_full).sum()),
                "inf_cells": int(np.isinf(p2_full).sum()),
                "min": float(p2_active.min()),
                "max": float(p2_active.max()),
                "mean": float(p2_active.mean()),
                "std": float(p2_active.std()),
                "merged_sha256": sha(p2_path),
                "workers": [read(work / f"p2_g{w}/complete.json") for w in range(len(SESSION["p2_parts"]))],
            }
            write(work / "p2_summary.json", p2_summary)
            os.sync()
            print("STAGE 2 (Gate ②) SAVED:", json.dumps(p2_summary, indent=2), flush=True)

    summary = {
        "complete": bool(p1_summary["complete"] and (p2_summary is None or p2_summary.get("complete") or p2_summary.get("skipped"))),
        "elapsed_seconds": round(time.time() - started, 1),
        "gpus": n_gpu,
        "max_seconds": SESSION["max_seconds"],
        "reserve_seconds": SESSION["reserve_seconds"],
        "p1": p1_summary,
        "p2": p2_summary,
    }
    write(work / "session_summary.json", summary)
    print("SESSION SUMMARY:", json.dumps(summary, indent=2), flush=True)
    if not summary["complete"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
