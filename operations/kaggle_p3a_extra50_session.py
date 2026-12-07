"""Kaggle T4x2 dual-GPU scoring kernel for P3-C A2 Extra-50 candidates using P3-A (RoBERTa-large) weights.

Reuses the existing private P3-A dataset (weights_only.pt, deploy_bundle.bin, config.json, dev_probe_4x150.npy)
plus the tiny private extra-50 dataset (dev_extra50_rows.npy [4000,50], test_extra50_rows.npy [19858,50]).
Runs a 64-pair DEV cross-precision probe (AWS bf16 vs Kaggle T4 fp16) across both GPUs before scoring
DEV (200,000 pairs) + Test (992,900 pairs) = 1,192,900 pairs split across GPU 0 (cols 0..25) and GPU 1 (cols 25..50).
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
    extra_dir = Path(args.extra_dir)
    out = Path(args.work) / f"g{args.worker}"
    out.mkdir(parents=True, exist_ok=True)

    seed_everything(int(SESSION["seed"]))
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

    # 32-pair cross-precision DEV probe per GPU (64 pairs total) before scoring 1.19M extra-50 pairs
    dev_q_all = np.load(unpacked / "ce_inputs/dev_query_rows.npy", allow_pickle=False)
    dev_c_base = np.load(unpacked / "ce_inputs/dev_candidate_rows.npy", allow_pickle=False)[:4]
    p_low, p_high = (0, 75) if args.worker == 0 else (75, 150)
    sel = np.linspace(p_low, p_high - 1, 8, dtype=int)
    expected_probe = np.load(dataset_dir / "dev_probe_4x150.npy", allow_pickle=False)[:, sel]
    probe, _ = score_candidates(
        model, tokens, dev_q_all[:4], dev_c_base[:, sel], layout, sep_id, out / "probe",
        f"{SESSION['weights_sha256']}:probe:g{args.worker}", device,
        pairs_per_batch=32, shard_queries=4, pad_id=pad_id, double_sep=double_sep,
    )
    diff = np.abs(probe - expected_probe)
    max_err = float(diff.max())
    mean_err = float(diff.mean())
    corr = float(np.corrcoef(probe.ravel(), expected_probe.ravel())[0, 1])
    probe_report = {
        "worker": args.worker,
        "precision": precision_name(device),
        "max_abs_error": max_err,
        "mean_abs_error": mean_err,
        "pearson_r": corr,
        "device": torch.cuda.get_device_name() if device.type == "cuda" else "cpu",
    }
    write(out / "probe_report.json", probe_report)
    print("PROBE:", json.dumps(probe_report), flush=True)
    if not np.isfinite(probe).all() or corr < 0.998 or max_err > 0.25:
        raise ValueError(f"Cross-precision DEV probe diverged: corr={corr:.5f}, max_err={max_err:.4f}")

    stop_at = args.stop_at
    split_reports = {}
    for split, q_path, c_path, out_name in (
        ("dev_extra50", unpacked / "ce_inputs/dev_query_rows.npy", extra_dir / "dev_extra50_rows.npy", f"dev_extra50_scores_g{args.worker}.npy"),
        ("test_extra50", unpacked / "ce_inputs/test_query_rows.npy", extra_dir / "test_extra50_rows.npy", f"test_extra50_scores_g{args.worker}.npy"),
    ):
        q_rows = np.load(q_path, allow_pickle=False)
        c_rows = np.load(c_path, allow_pickle=False)[:, low:high].astype(np.int64)
        identity = digest_object({
            "weights_sha256": SESSION["weights_sha256"],
            "split": split,
            "columns": [low, high],
            "layout": layout,
            "extra_sha256": SESSION[f"{split}_rows_sha256"],
        })

        def make_progress(tag):
            def on_shard(done, total, rate):
                status = {
                    "worker": args.worker,
                    "split": tag,
                    "queries_done": int(done),
                    "queries_total": int(total),
                    "pairs_per_second": round(float(rate), 1),
                    "eta_seconds": round((total - done) * (high - low) / rate) if rate else None,
                }
                write(out / f"status_{tag}.json", status)
                print(json.dumps(status), flush=True)
            return on_shard

        scores, manifest = score_candidates(
            model, tokens, q_rows, c_rows, layout, sep_id, out / split,
            identity + f":{split}", device,
            pairs_per_batch=int(SESSION["scoring"]["pairs_per_batch"]),
            shard_queries=int(SESSION["scoring"]["shard_queries"]),
            stop_at=stop_at, progress=make_progress(split),
            pad_id=pad_id, double_sep=double_sep,
            token_budget=SESSION["scoring"].get("token_budget"),
        )
        out_file = Path(args.work) / out_name
        np.save(out_file, scores.astype(np.float32), allow_pickle=False)
        split_reports[split] = {
            "shape": list(scores.shape),
            "scores_sha256": sha(out_file),
            "pairs": manifest["pairs"],
            "seconds": manifest["seconds"],
            "pairs_per_second": manifest["pairs_per_second"],
        }

    write(out / "complete.json", {
        "worker": args.worker,
        "columns": [low, high],
        "probe": probe_report,
        "splits": split_reports,
    })
    del model
    gc.collect()


def find_by_manifest_sha(input_root, filename, expected_sha):
    for p in Path(input_root).rglob(filename):
        if sha(p) == expected_sha:
            return p.parent
    raise FileNotFoundError(f"Could not locate {filename} with SHA {expected_sha[:12]} under {input_root}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker", type=int, default=None)
    parser.add_argument("--unpacked", default="/tmp/p3a_unpacked")
    parser.add_argument("--dataset-dir", default=None)
    parser.add_argument("--extra-dir", default=None)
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
    ds_dir = find_by_manifest_sha(args.input_root, "manifest.json", SESSION["dataset_manifest_sha256"])
    extra_dir = find_by_manifest_sha(args.input_root, "extra_manifest.json", SESSION["extra_manifest_sha256"])

    if sha(ds_dir / "weights_only.pt") != SESSION["weights_sha256"]:
        raise ValueError("weights_only.pt SHA mismatch")
    bundle_path = ds_dir / "deploy_bundle.bin"
    if not bundle_path.is_file():
        bundle_path = ds_dir / "deploy_bundle.zip"
    if sha(bundle_path) != SESSION["deploy_zip_sha256"]:
        raise ValueError("deploy bundle SHA mismatch")
    if sha(extra_dir / "dev_extra50_rows.npy") != SESSION["dev_extra50_rows_sha256"]:
        raise ValueError("dev_extra50_rows.npy SHA mismatch")
    if sha(extra_dir / "test_extra50_rows.npy") != SESSION["test_extra50_rows_sha256"]:
        raise ValueError("test_extra50_rows.npy SHA mismatch")

    unpacked = Path(args.unpacked)
    if not (unpacked / "final_project/src").exists():
        unpacked.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(bundle_path) as zf:
            zf.extractall(unpacked)

    # Pin transformers stack cleanly in isolated target dir (matches proven Kaggle P3-A pattern)
    pydeps = unpacked / "pydeps"
    if not pydeps.exists():
        pydeps.mkdir(parents=True, exist_ok=True)
        subprocess.run([sys.executable, "-m", "pip", "install", "--no-deps", "--target", str(pydeps),
                        "--disable-pip-version-check", "--quiet",
                        "transformers==4.51.3", "tokenizers==0.21.4",
                        "huggingface-hub==0.36.2", "safetensors==0.8.0"], check=True)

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
            "--unpacked", str(unpacked), "--dataset-dir", str(ds_dir),
            "--extra-dir", str(extra_dir), "--work", str(work), "--stop-at", str(stop_at),
        ]
        if n_gpu >= len(SESSION["parts"]):
            procs.append(subprocess.Popen(cmd, env=env))
        else:
            code = subprocess.run(cmd, env=env).returncode
            if code != 0:
                raise SystemExit(code)
    exit_codes = [p.wait() for p in procs] if procs else [0] * len(SESSION["parts"])

    concat_info = {}
    if all(c == 0 for c in exit_codes):
        for prefix, expected_rows in (("dev_extra50_scores", 4000), ("test_extra50_scores", 19858)):
            parts = [np.load(work / f"{prefix}_g{w}.npy", allow_pickle=False) for w in range(len(SESSION["parts"]))]
            full = np.concatenate(parts, axis=1).astype(np.float32)
            if full.shape != (expected_rows, 50) or not np.isfinite(full).all():
                raise ValueError(f"Invalid concatenated {prefix}: shape={full.shape}")
            out_path = work / f"{prefix}_{expected_rows}x50.npy"
            np.save(out_path, full, allow_pickle=False)
            concat_info[out_path.name] = {
                "shape": list(full.shape),
                "sha256": sha(out_path),
                "min": round(float(full.min()), 5),
                "max": round(float(full.max()), 5),
                "mean": round(float(full.mean()), 5),
            }

    summary = {
        "complete": all(c == 0 for c in exit_codes),
        "exit_codes": exit_codes,
        "parts": SESSION["parts"],
        "elapsed_seconds": round(time.time() - started, 1),
        "gpus": n_gpu,
        "concatenated": concat_info,
        "workers": [read(work / f"g{w}/complete.json") for w in range(len(SESSION["parts"])) if (work / f"g{w}/complete.json").exists()],
    }
    write(work / "session_summary.json", summary)
    print(json.dumps(summary, indent=2), flush=True)
    if not summary["complete"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
