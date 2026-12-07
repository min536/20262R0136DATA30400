"""64-query AWS L4 GPU smoke benchmark for ELECTRA-large: compares gradient_checkpointing=True vs False.

Runs exact reviewmatch.cross_encoder training (64 queries, 2 epochs, 8 updates, microbatch_queries=2)
and DEV top-50 scoring (64 x 50 = 3,200 pairs) for BOTH gc=True and gc=False, measuring:
  - Peak GPU VRAM allocated & reserved (GiB)
  - Train pairs/s, DEV pairs/s, actual_microbatch, overflow_retries, all_finite
  - Loss progression (first update, epoch 1 mean, epoch 2 mean, last update)
  - Full 2-epoch (256,000 pairs) + DEV top-50 (200,000 pairs) projected hours vs AWS 95-97% budget (17.65h / 18.59h)
"""

import argparse
import copy
import gc
import json
from pathlib import Path
import shutil
import sys
import time

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from reviewmatch.artifacts import read_json, seed_everything, write_json  # noqa: E402
from reviewmatch.cross_encoder import CrossEncoder, load_encoder, score_candidates, train_cross_encoder  # noqa: E402
from reviewmatch.preparation import digest_object  # noqa: E402
from reviewmatch.token_cache import verify_tokens  # noqa: E402
from transformers import AutoTokenizer  # noqa: E402


def run_one(mode_name, gc_flag, plan, arrays, tokens, model_dir, sep_id, pad_id, double_sep, out_dir, device):
    trial = copy.deepcopy(plan["trials"][0])
    trial["gradient_checkpointing"] = bool(gc_flag)
    layout = plan["input"]
    det = bool(trial.get("deterministic", plan.get("deterministic", True)))
    seed_everything(plan["seed"], deterministic=det)

    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize(device)
    torch.cuda.reset_peak_memory_stats(device)

    encoder = load_encoder(model_dir)
    model = CrossEncoder(encoder, trial["dropout"], gradient_checkpointing=bool(gc_flag))
    groups = {
        "query_rows": arrays["train_query_rows"],
        "gold_rows": arrays["train_gold_rows"],
        "negative_pool": arrays["train_negative_pool"],
    }
    mode_dir = Path(out_dir) / mode_name
    mode_dir.mkdir(parents=True, exist_ok=True)
    binding_id = digest_object({"smoke_mode": mode_name, "gc": gc_flag, "plan": plan})

    t0 = time.time()
    try:
        model, train_receipt = train_cross_encoder(
            model, tokens, groups, trial, layout, sep_id, mode_dir / "checkpoint",
            device, binding_id, plan["seed"],
            pad_id=pad_id, double_sep=double_sep, deterministic=det,
        )
        torch.cuda.synchronize(device)
        train_wall = round(time.time() - t0, 2)
        train_peak_alloc_gib = round(torch.cuda.max_memory_allocated(device) / (1024 ** 3), 3)
        train_peak_res_gib = round(torch.cuda.max_memory_reserved(device) / (1024 ** 3), 3)

        # DEV top-50 scoring on 64 queries (3,200 pairs)
        torch.cuda.reset_peak_memory_stats(device)
        scoring = plan["scoring"]
        t_dev = time.time()
        dev_scores, dev_manifest = score_candidates(
            model, tokens, arrays["dev_query_rows"], arrays["dev_candidate_rows"],
            layout, sep_id, mode_dir / "dev", binding_id + ":dev", device,
            scoring["pairs_per_batch"], scoring["shard_queries"],
            pad_id=pad_id, double_sep=double_sep, token_budget=scoring.get("token_budget"),
        )
        torch.cuda.synchronize(device)
        dev_wall = round(time.time() - t_dev, 2)
        dev_peak_alloc_gib = round(torch.cuda.max_memory_allocated(device) / (1024 ** 3), 3)

        hist = train_receipt.get("history", [])
        losses = [float(h["loss"]) for h in hist]
        half = max(1, len(losses) // 2)
        train_pps = float(train_receipt["pairs_per_second"])
        dev_pps = float(dev_manifest["pairs_per_second"])

        est_train_h = round(256000.0 / train_pps / 3600.0, 2)
        est_dev_h = round(200000.0 / dev_pps / 3600.0, 2)
        est_total_h = round(est_train_h + est_dev_h, 2)

        res = {
            "mode": mode_name,
            "gradient_checkpointing": bool(gc_flag),
            "status": "OK",
            "device": torch.cuda.get_device_name(device),
            "deterministic": det,
            "requested_microbatch_queries": int(trial["microbatch_queries"]),
            "actual_microbatch_queries": int(train_receipt.get("actual_microbatch", trial["microbatch_queries"])),
            "overflow_retries": int(train_receipt.get("overflow_retries", 0)),
            "all_finite_loss": bool(all(np.isfinite(losses))),
            "all_finite_dev_scores": bool(np.isfinite(dev_scores).all()),
            "updates_completed": int(train_receipt["completed_steps"]),
            "losses": [round(x, 4) for x in losses],
            "loss_first": round(losses[0], 4) if losses else None,
            "loss_last": round(losses[-1], 4) if losses else None,
            "loss_ep1_mean": round(float(np.mean(losses[:half])), 4) if losses else None,
            "loss_ep2_mean": round(float(np.mean(losses[half:])), 4) if losses else None,
            "train_wall_seconds": train_wall,
            "train_pairs_per_second": round(train_pps, 2),
            "train_peak_alloc_gib": train_peak_alloc_gib,
            "train_peak_reserved_gib": train_peak_res_gib,
            "dev_wall_seconds": dev_wall,
            "dev_pairs_per_second": round(dev_pps, 2),
            "dev_peak_alloc_gib": dev_peak_alloc_gib,
            "dev_score_mean": round(float(dev_scores.mean()), 4),
            "dev_score_std": round(float(dev_scores.std()), 4),
            "projected_full_2ep_train_hours": est_train_h,
            "projected_dev_top50_hours": est_dev_h,
            "projected_total_hours": est_total_h,
            "fits_aws_95pct_17_65h": bool(est_total_h <= 17.65),
            "fits_aws_97pct_18_59h": bool(est_total_h <= 18.59),
        }
    except Exception as exc:
        res = {
            "mode": mode_name,
            "gradient_checkpointing": bool(gc_flag),
            "status": f"ERROR: {type(exc).__name__}: {exc}",
            "train_peak_alloc_gib": round(torch.cuda.max_memory_allocated(device) / (1024 ** 3), 3),
        }
    finally:
        del model, encoder
        shutil.rmtree(mode_dir / "checkpoint", ignore_errors=True)
        gc.collect()
        torch.cuda.empty_cache()
    print(f"=== SMOKE {mode_name} ===", json.dumps(res, indent=2), flush=True)
    return res


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--prepared", type=Path, required=True)
    parser.add_argument("--tokens", type=Path, required=True)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--smoke-rows", type=int, default=64)
    args = parser.parse_args()

    assert torch.cuda.is_available(), "CUDA required for AWS L4 smoke"
    device = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    plan = read_json(args.plan)
    verify_tokens(args.tokens)
    tokenizer = AutoTokenizer.from_pretrained(str(args.model_dir), local_files_only=True, trust_remote_code=False)
    sep_id = tokenizer.sep_token_id if tokenizer.sep_token_id is not None else tokenizer.eos_token_id
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0
    double_sep = bool(plan["input"].get("double_sep", False))
    variant = plan["input"]["variant"]

    tokens = {
        "query": np.load(args.tokens / variant / "queries.npy", mmap_mode="r", allow_pickle=False),
        "query_lengths": np.load(args.tokens / variant / "queries_lengths.npy", mmap_mode="r", allow_pickle=False),
        "product": np.load(args.tokens / variant / "catalog.npy", mmap_mode="r", allow_pickle=False),
        "product_lengths": np.load(args.tokens / variant / "catalog_lengths.npy", mmap_mode="r", allow_pickle=False),
    }
    n = int(args.smoke_rows)
    arrays = {
        k: np.load(args.prepared / f"{k}.npy", allow_pickle=False)[:n]
        for k in ("train_query_rows", "train_gold_rows", "train_negative_pool", "dev_query_rows", "dev_candidate_rows", "dev_gold_rows")
    }

    args.output.mkdir(parents=True, exist_ok=True)
    report = {
        "model_id": plan["model_id"],
        "revision": plan["revision"],
        "smoke_rows": n,
        "gpu": torch.cuda.get_device_name(device),
        "gpu_total_gib": round(torch.cuda.get_device_properties(device).total_memory / (1024 ** 3), 2),
        "torch": torch.__version__,
        "bf16_supported": bool(torch.cuda.is_bf16_supported()),
        "runs": [],
    }
    for mode_name, gc_flag in (("gc_true", True), ("gc_false", False)):
        report["runs"].append(run_one(mode_name, gc_flag, plan, arrays, tokens, args.model_dir, sep_id, pad_id, double_sep, args.output, device))

    write_json(args.output / "smoke_report.json", report)
    print("\n=== FINAL SMOKE REPORT SAVED ===", args.output / "smoke_report.json", flush=True)


if __name__ == "__main__":
    main()
