"""Kaggle T4x2 dual-GPU Test full-150 scoring kernel for P3-A (RoBERTa-large trained on AWS L4 bf16).

Loads CrossEncoder architecture directly from config.json + compact bf16 weights_only.pt (no 1.4GB base download needed).
Runs a 64-pair DEV cross-precision probe (AWS bf16 vs Kaggle T4 fp16) on each GPU before scoring 2,978,700 Test pairs
across GPU 0 (columns 0..75) and GPU 1 (columns 75..150) using dynamic token-budget length batching.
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


def worker(args):
    import numpy as np
    import torch
    from reviewmatch.artifacts import seed_everything
    from reviewmatch.cross_encoder import score_candidates
    from reviewmatch.neural import precision_name
    from reviewmatch.preparation import digest_object

    unpacked = Path(args.unpacked)
    dataset_dir = Path(args.dataset_dir)
    out = Path(args.work) / f"g{args.worker}"
    out.mkdir(parents=True, exist_ok=True)

    seed_everything(int(SESSION["seed"]), warn_only=True)
    if SESSION.get("deterministic") is False:
        torch.use_deterministic_algorithms(False)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    low, high = SESSION["parts"][args.worker]
    layout = SESSION["layout"]
    sep_id = int(SESSION["sep_id"])
    pad_id = int(SESSION["pad_id"])
    double_sep = bool(layout.get("double_sep", False))

    model, w_state = build_model_from_weights(dataset_dir / "config.json", dataset_dir / "weights_only.pt")
    if int(w_state["step"]) != int(SESSION["expected_step"]):
        raise ValueError(f"Unexpected weights step {w_state['step']} != {SESSION['expected_step']}")
    model.to(device).eval()

    tokens = {
        "query": np.load(unpacked / "tokens/balanced256/queries.npy", mmap_mode="r", allow_pickle=False),
        "query_lengths": np.load(unpacked / "tokens/balanced256/queries_lengths.npy", mmap_mode="r", allow_pickle=False),
        "product": np.load(unpacked / "tokens/balanced256/catalog.npy", mmap_mode="r", allow_pickle=False),
        "product_lengths": np.load(unpacked / "tokens/balanced256/catalog_lengths.npy", mmap_mode="r", allow_pickle=False),
    }

    # Cross-precision DEV probe per GPU before scoring Test pairs (default 4x8=32 pairs/GPU; configurable via probe_queries)
    probe_q = int(SESSION.get("probe_queries", 4))
    probe_c = int(SESSION.get("probe_cols", 8))
    dev_q = np.load(unpacked / "ce_inputs/dev_query_rows.npy", allow_pickle=False)[:probe_q]
    dev_c = np.load(unpacked / "ce_inputs/dev_candidate_rows.npy", allow_pickle=False)[:probe_q]
    probe_ranges = SESSION.get("probe_ranges")
    if probe_ranges is not None:
        p_low, p_high = probe_ranges[args.worker]
    else:
        p_low = int(SESSION.get("probe_low", low))
        p_high = int(SESSION.get("probe_high", high))
    sel = np.linspace(p_low, p_high - 1, probe_c, dtype=int)
    probe_file = SESSION.get("dev_probe_file", "dev_probe_4x150.npy")
    expected_probe = np.load(dataset_dir / probe_file, allow_pickle=False)[:probe_q, sel]
    probe_batch = int(SESSION.get("probe_batch", 32))
    probe_budget = SESSION["scoring"].get("token_budget") if (probe_q > 4 or probe_batch > 32) else None
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
    probe_t0 = time.perf_counter()
    probe, probe_manifest = score_candidates(
        model, tokens, dev_q, dev_c[:, sel], layout, sep_id, out / "probe",
        f"{SESSION['weights_sha256']}:probe:g{args.worker}", device,
        pairs_per_batch=probe_batch, shard_queries=probe_q,
        pad_id=pad_id, double_sep=double_sep,
        token_budget=probe_budget,
    )
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        peak_alloc_bytes = int(torch.cuda.max_memory_allocated(device))
        peak_res_bytes = int(torch.cuda.max_memory_reserved(device))
    else:
        peak_alloc_bytes = 0
        peak_res_bytes = 0
    probe_dt = max(1e-6, time.perf_counter() - probe_t0)
    peak_alloc_gib = round(peak_alloc_bytes / (1024 ** 3), 3)
    peak_res_gib = round(peak_res_bytes / (1024 ** 3), 3)
    probe_pps = probe_manifest.get("pairs_per_second")
    if probe_pps is None:
        probe_pps = round(float(probe.size) / probe_dt, 2)
    max_vram_gib = SESSION.get("max_vram_gib")
    vram_ok = True if (max_vram_gib is None or device.type != "cuda") else (peak_alloc_gib <= float(max_vram_gib))
    all_finite = bool(np.isfinite(probe).all())
    diff = np.abs(probe - expected_probe)
    max_err = float(diff.max()) if all_finite else float("nan")
    mean_err = float(diff.mean()) if all_finite else float("nan")
    corr = float(np.corrcoef(probe.ravel(), expected_probe.ravel())[0, 1]) if all_finite else float("nan")
    probe_report = {"worker": args.worker, "precision": precision_name(device), "all_finite": all_finite,
                    "pairs": int(probe.size), "probe_batch": probe_batch, "token_budget": probe_budget,
                    "probe_seconds": round(probe_dt, 3), "pairs_per_second": float(probe_pps),
                    "max_memory_allocated_bytes": peak_alloc_bytes,
                    "max_memory_allocated_gib": peak_alloc_gib,
                    "max_memory_reserved_gib": peak_res_gib,
                    "max_vram_gib_limit": float(max_vram_gib) if max_vram_gib is not None else None,
                    "vram_ok": bool(vram_ok),
                    "max_abs_error": max_err, "mean_abs_error": mean_err, "pearson_r": corr,
                    "device": torch.cuda.get_device_name() if device.type == "cuda" else "cpu"}
    write(out / "probe_report.json", probe_report)
    print("PROBE:", json.dumps(probe_report), flush=True)
    if (not all_finite) or (not np.isfinite(corr)) or (not np.isfinite(max_err)) or corr < 0.998 or max_err > 0.25:
        raise ValueError(f"Cross-precision DEV probe diverged: finite={all_finite}, corr={corr}, max_err={max_err}")
    if not vram_ok:
        raise ValueError(f"Probe peak VRAM {peak_alloc_gib:.3f} GiB exceeded limit {float(max_vram_gib):.2f} GiB; retry with lower token_budget (e.g. 16384)")
    if SESSION.get("probe_only"):
        write(out / "complete.json", {"worker": args.worker, "probe_only": True, "probe": probe_report})
        del model
        gc.collect()
        return

    test_q = np.load(unpacked / "ce_inputs/test_query_rows.npy", allow_pickle=False)
    test_cand_file = SESSION.get("test_candidates_file")
    if test_cand_file:
        test_c_all = np.load(dataset_dir / test_cand_file, allow_pickle=False)
    else:
        test_c_all = np.load(unpacked / "ce_inputs/test_candidate_rows.npy", allow_pickle=False)
    test_c = test_c_all[:, low:high]
    if SESSION.get("max_test_queries"):
        lim = int(SESSION["max_test_queries"])
        test_q, test_c = test_q[:lim], test_c[:lim]
    identity = digest_object({"weights_sha256": SESSION["weights_sha256"], "columns": [low, high], "layout": layout})
    stop_at = args.stop_at

    def on_shard(done, total, rate):
        status = {"worker": args.worker, "queries_done": int(done), "queries_total": int(total),
                  "pairs_per_second": round(float(rate), 1),
                  "eta_seconds": round((total - done) * (high - low) / rate) if rate else None}
        write(out / "status.json", status)
        print(json.dumps(status), flush=True)

    scores, manifest = score_candidates(
        model, tokens, test_q, test_c, layout, sep_id, out / "test",
        identity + ":test", device,
        pairs_per_batch=int(SESSION["scoring"]["pairs_per_batch"]),
        shard_queries=int(SESSION["scoring"]["shard_queries"]),
        stop_at=stop_at, progress=on_shard,
        pad_id=pad_id, double_sep=double_sep,
        token_budget=SESSION["scoring"].get("token_budget"),
    )
    np.save(Path(args.work) / f"test_scores_g{args.worker}.npy", scores.astype(np.float32), allow_pickle=False)
    write(out / "complete.json", {"worker": args.worker, "columns": [low, high], "shape": list(scores.shape),
                                  "scores_sha256": sha(Path(args.work) / f"test_scores_g{args.worker}.npy"),
                                  "pairs": manifest["pairs"], "seconds": manifest["seconds"],
                                  "pairs_per_second": manifest["pairs_per_second"], "probe": probe_report})
    del model
    gc.collect()


def find_dataset_dir(input_root):
    for p in Path(input_root).rglob("manifest.json"):
        if sha(p) == SESSION["dataset_manifest_sha256"]:
            return p.parent
    raise FileNotFoundError(f"Could not locate dataset manifest {SESSION['dataset_manifest_sha256'][:12]} under {input_root}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker", type=int, default=None)
    parser.add_argument("--unpacked", default="/tmp/p3a_unpacked")
    parser.add_argument("--dataset-dir", default=None)
    parser.add_argument("--work", default=os.environ.get("KAGGLE_CE_WORK", "/kaggle/working"))
    parser.add_argument("--input-root", default=os.environ.get("KAGGLE_CE_INPUT_ROOT", "/kaggle/input"))
    parser.add_argument("--stop-at", type=float, default=None)
    args = parser.parse_args()

    if args.worker is not None:
        pydeps = Path(args.unpacked) / "pydeps"
        if pydeps.exists():
            sys.path.insert(0, str(pydeps))
        sys.path.insert(0, str(Path(args.unpacked) / "final_project/src"))
        worker(args)
        return

    started = time.time()
    work = Path(args.work)
    work.mkdir(parents=True, exist_ok=True)
    ds_dir = find_dataset_dir(args.input_root)
    if sha(ds_dir / "weights_only.pt") != SESSION["weights_sha256"]:
        raise ValueError("weights_only.pt SHA mismatch")
    bundle_path = ds_dir / "deploy_bundle.bin"
    if not bundle_path.is_file():
        bundle_path = ds_dir / "deploy_bundle.zip"
    if sha(bundle_path) != SESSION["deploy_zip_sha256"]:
        raise ValueError("deploy bundle SHA mismatch")

    unpacked = Path(args.unpacked)
    if not (unpacked / "final_project/src").exists():
        unpacked.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(bundle_path) as zf:
            zf.extractall(unpacked)

    # Pin transformers stack cleanly in isolated target dir (matches proven Kaggle mountfix pattern)
    pydeps = unpacked / "pydeps"
    if not pydeps.exists():
        pydeps.mkdir(parents=True, exist_ok=True)
        subprocess.run([sys.executable, "-m", "pip", "install", "--no-deps", "--target", str(pydeps),
                        "--disable-pip-version-check", "--quiet",
                        "transformers==4.51.3", "tokenizers==0.21.4",
                        "huggingface-hub==0.36.2", "safetensors==0.8.0"], check=True)

    import torch
    n_gpu = torch.cuda.device_count()
    print(f"Kaggle GPUs detected: {n_gpu}", flush=True)
    stop_at = started + float(SESSION["max_seconds"]) - float(SESSION["reserve_seconds"])
    env_base = {**os.environ,
                "PYTHONPATH": f"{pydeps}:{unpacked / 'final_project/src'}",
                "PYTHONHASHSEED": "42", "CUBLAS_WORKSPACE_CONFIG": ":4096:8",
                "TOKENIZERS_PARALLELISM": "false", "HF_HUB_OFFLINE": "1",
                "TRANSFORMERS_OFFLINE": "1", "HF_HUB_DISABLE_IMPLICIT_TOKEN": "1",
                "OMP_NUM_THREADS": "2"}

    procs = []
    for w in range(len(SESSION["parts"])):
        env = {**env_base, "CUDA_VISIBLE_DEVICES": str(w % max(1, n_gpu))}
        cmd = [sys.executable, __file__, "--worker", str(w), "--unpacked", str(unpacked),
               "--dataset-dir", str(ds_dir), "--work", str(work), "--stop-at", str(stop_at)]
        if n_gpu >= len(SESSION["parts"]):
            procs.append(subprocess.Popen(cmd, env=env))
        else:
            code = subprocess.run(cmd, env=env).returncode
            if code != 0:
                raise SystemExit(code)
    exit_codes = [p.wait() for p in procs] if procs else [0] * len(SESSION["parts"])
    summary = {
        "complete": all(c == 0 for c in exit_codes),
        "exit_codes": exit_codes,
        "parts": SESSION["parts"],
        "elapsed_seconds": round(time.time() - started, 1),
        "gpus": n_gpu,
        "workers": [read(work / f"g{w}/complete.json") for w in range(len(SESSION["parts"])) if (work / f"g{w}/complete.json").exists()],
    }
    write(work / "session_summary.json", summary)
    print(json.dumps(summary, indent=2), flush=True)
    if not summary["complete"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
