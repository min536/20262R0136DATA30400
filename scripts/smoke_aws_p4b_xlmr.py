"""64-query AWS L4 GPU smoke benchmark for P4-B XLM-R-large (Claude §20 item 2).

Order (strictly per Claude §20):
  1) Test gc=False, micro=1 FIRST:
       - Synthetic worst-512-token (16 queries x 8 candidates = 128 pairs, all 512 tokens) 1-update peak VRAM stress check
       - Exact reviewmatch.cross_encoder 64-query 2-epoch (8 updates) training + 64x50 (3,200 pairs) DEV scoring
  2) If gc=False/micro=1 hits OOM OR worst-512 peak > 20.0 GiB (or train peak > 20.0 GiB),
     automatically test gc=True, micro=2 as fallback.
  3) Reports pairs/s, peak VRAM (worst-512 / train / dev), all_finite / NaN 0 / amp_overflow_retries,
     projected full 2ep (256,000 pairs) + DEV top-50 (200,000 pairs) hours, and proposed max_session_seconds cap (<= 6.5h = 23,400s).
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
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from reviewmatch.artifacts import read_json, seed_everything, write_json  # noqa: E402
from reviewmatch.cross_encoder import (  # noqa: E402
    CrossEncoder,
    build_optimizer_groups,
    load_encoder,
    score_candidates,
    train_cross_encoder,
)
from reviewmatch.neural import apply_update, native_bf16, precision_context  # noqa: E402
from reviewmatch.preparation import digest_object  # noqa: E402
from reviewmatch.token_cache import verify_tokens  # noqa: E402
from transformers import AutoTokenizer  # noqa: E402


def run_worst_length_check(model, trial, layout, device):
    """Run 1 exact 16-query x 8-cand update at maximum pair length (512 tokens) to bound true worst-case VRAM."""
    per_update = int(trial["queries_per_update"])
    micro = int(trial["microbatch_queries"])
    group_size = 1 + int(trial["negatives"])
    max_len = int(layout["max_pair_tokens"])
    vocab_size = int(getattr(model.encoder.config, "vocab_size", 250002))

    model.to(device)
    model.train()
    opt = torch.optim.AdamW(
        build_optimizer_groups(model, float(trial["learning_rate"]), float(trial["weight_decay"]), float(trial.get("layer_decay", 1.0))),
        lr=float(trial["learning_rate"]),
    )
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda" and not native_bf16())

    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize(device)
    torch.cuda.reset_peak_memory_stats(device)

    rng = torch.Generator(device=device).manual_seed(42)
    input_ids = torch.randint(4, min(vocab_size, 50000), (per_update * group_size, max_len), device=device, generator=rng)
    attention_mask = torch.ones_like(input_ids)
    token_type_ids = torch.zeros_like(input_ids)

    def compute(_attempt):
        opt.zero_grad(set_to_none=True)
        total = 0.0
        for start in range(0, per_update, micro):
            c = min(micro, per_update - start)
            s = start * group_size
            e = (start + c) * group_size
            with precision_context(device):
                logits = model(input_ids=input_ids[s:e], attention_mask=attention_mask[s:e], token_type_ids=token_type_ids[s:e]).view(c, group_size)
            loss = F.cross_entropy(logits, torch.zeros(c, dtype=torch.long, device=device)) * c / per_update
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite loss in worst-length check")
            scaler.scale(loss).backward()
            total += float(loss.detach())
        return total

    loss_val, retries = apply_update(compute, opt, scaler, model)
    torch.cuda.synchronize(device)
    peak_alloc = round(torch.cuda.max_memory_allocated(device) / (1024 ** 3), 3)
    peak_res = round(torch.cuda.max_memory_reserved(device) / (1024 ** 3), 3)

    del opt, scaler, input_ids, attention_mask, token_type_ids
    gc.collect()
    torch.cuda.empty_cache()
    return {
        "max_pair_tokens": max_len,
        "loss": round(float(loss_val), 4),
        "all_finite": bool(np.isfinite(loss_val)),
        "overflow_retries": int(retries),
        "peak_alloc_gib": peak_alloc,
        "peak_reserved_gib": peak_res,
    }


def run_one(mode_name, gc_flag, micro_q, plan, arrays, tokens, model_dir, sep_id, pad_id, double_sep, out_dir, device):
    trial = copy.deepcopy(plan["trials"][0])
    trial["gradient_checkpointing"] = bool(gc_flag)
    trial["microbatch_queries"] = int(micro_q)
    layout = plan["input"]
    det = bool(trial.get("deterministic", plan.get("deterministic", True)))
    seed_everything(plan["seed"], deterministic=det)

    mode_dir = Path(out_dir) / mode_name
    if mode_dir.exists():
        shutil.rmtree(mode_dir)
    mode_dir.mkdir(parents=True, exist_ok=True)
    binding_id = digest_object({"smoke_mode": mode_name, "gc": gc_flag, "micro": micro_q, "plan": plan})

    encoder = None
    model = None
    worst = None
    try:
        # 1. Worst-512-token peak VRAM stress check on fresh model
        encoder = load_encoder(model_dir)
        model = CrossEncoder(encoder, trial["dropout"], gradient_checkpointing=bool(gc_flag))
        worst = run_worst_length_check(model, trial, layout, device)
        del model, encoder
        model = encoder = None
        gc.collect()
        torch.cuda.empty_cache()

        # 2. Exact 64-query 2-epoch training + 64x50 DEV scoring on fresh seeded model
        seed_everything(plan["seed"], deterministic=det)
        encoder = load_encoder(model_dir)
        model = CrossEncoder(encoder, trial["dropout"], gradient_checkpointing=bool(gc_flag))
        groups = {
            "query_rows": arrays["train_query_rows"],
            "gold_rows": arrays["train_gold_rows"],
            "negative_pool": arrays["train_negative_pool"],
        }

        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
        t0 = time.time()
        model, train_receipt = train_cross_encoder(
            model, tokens, groups, trial, layout, sep_id, mode_dir / "checkpoint",
            device, binding_id, plan["seed"],
            pad_id=pad_id, double_sep=double_sep, deterministic=det,
        )
        torch.cuda.synchronize(device)
        train_wall = round(time.time() - t0, 2)
        train_peak_alloc_gib = round(torch.cuda.max_memory_allocated(device) / (1024 ** 3), 3)
        train_peak_res_gib = round(torch.cuda.max_memory_reserved(device) / (1024 ** 3), 3)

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
        dev_peak_res_gib = round(torch.cuda.max_memory_reserved(device) / (1024 ** 3), 3)

        losses = [float(x) for x in train_receipt.get("loss_history", [])]
        half = max(1, len(losses) // 2)
        train_pps = float(train_receipt["pairs_per_second"])
        dev_pps = float(dev_manifest["pairs_per_second"])

        est_train_h = round(256000.0 / train_pps / 3600.0, 2)
        est_dev_h = round(200000.0 / dev_pps / 3600.0, 2)
        est_total_h = round(est_train_h + est_dev_h, 2)
        # Proposed max_session_seconds <= 6.5h (23,400s), keeping >= 0.5h reserve + ~0.8h headroom
        proposed_max_sec = min(23400, int(np.ceil((est_total_h + 1.0) * 3600 / 900) * 900))

        res = {
            "mode": mode_name,
            "gradient_checkpointing": bool(gc_flag),
            "requested_microbatch_queries": int(micro_q),
            "actual_microbatch_queries": int(train_receipt.get("microbatch_queries", micro_q)),
            "status": "OK",
            "device": torch.cuda.get_device_name(device),
            "deterministic": det,
            "attn_implementation": getattr(model.encoder.config, "_attn_implementation", None),
            "worst512": worst,
            "amp_overflow_retries": int(train_receipt.get("amp_overflow_retries", 0)),
            "all_finite_loss": bool(losses and all(np.isfinite(losses))),
            "all_finite_dev_scores": bool(np.isfinite(dev_scores).all()),
            "nan_count": int(sum(not np.isfinite(x) for x in losses) + int((~np.isfinite(dev_scores)).sum())),
            "updates_completed": int(train_receipt["completed_steps"]),
            "losses": [round(x, 4) for x in losses],
            "loss_ep1_mean": round(float(np.mean(losses[:half])), 4) if losses else None,
            "loss_ep2_mean": round(float(np.mean(losses[half:])), 4) if losses else None,
            "train_wall_seconds": train_wall,
            "train_pairs_per_second": round(train_pps, 2),
            "train_peak_alloc_gib": train_peak_alloc_gib,
            "train_peak_reserved_gib": train_peak_res_gib,
            "dev_wall_seconds": dev_wall,
            "dev_pairs_per_second": round(dev_pps, 2),
            "dev_peak_alloc_gib": dev_peak_alloc_gib,
            "dev_peak_reserved_gib": dev_peak_res_gib,
            "dev_score_mean": round(float(dev_scores.mean()), 4),
            "dev_score_std": round(float(dev_scores.std()), 4),
            "projected_full_2ep_train_hours": est_train_h,
            "projected_dev_top50_hours": est_dev_h,
            "projected_total_hours": est_total_h,
            "proposed_max_session_seconds": proposed_max_sec,
            "proposed_max_session_hours": round(proposed_max_sec / 3600.0, 2),
            "fits_20gib_limit": bool(worst["peak_alloc_gib"] <= 20.0 and train_peak_alloc_gib <= 20.0),
        }
    except Exception as exc:
        res = {
            "mode": mode_name,
            "gradient_checkpointing": bool(gc_flag),
            "requested_microbatch_queries": int(micro_q),
            "status": f"ERROR: {type(exc).__name__}: {exc}",
            "worst512": worst,
            "train_peak_alloc_gib": round(torch.cuda.max_memory_allocated(device) / (1024 ** 3), 3),
            "fits_20gib_limit": False,
        }
    finally:
        if model is not None:
            del model
        if encoder is not None:
            del encoder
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
        "sep_id": int(sep_id),
        "pad_id": int(pad_id),
        "double_sep": bool(double_sep),
        "gpu": torch.cuda.get_device_name(device),
        "gpu_total_gib": round(torch.cuda.get_device_properties(device).total_memory / (1024 ** 3), 2),
        "torch": torch.__version__,
        "bf16_supported": bool(torch.cuda.is_bf16_supported()),
        "runs": [],
    }

    # Claude §20 item 2: Run gc=False/micro=1 FIRST; fallback to gc=True/micro=2 if OOM or worst-512 peak > 20 GiB.
    r1 = run_one("gc_false_micro1", False, 1, plan, arrays, tokens, args.model_dir, sep_id, pad_id, double_sep, args.output, device)
    report["runs"].append(r1)
    need_fallback = (
        r1["status"] != "OK"
        or (r1.get("worst512") is None)
        or (r1["worst512"]["peak_alloc_gib"] > 20.0)
        or (r1["worst512"]["peak_reserved_gib"] > 20.0)
        or (r1.get("train_peak_alloc_gib", 99.0) > 20.0)
        or (r1.get("actual_microbatch_queries", 0) != 1)
    )
    report["fallback_triggered"] = bool(need_fallback)
    if need_fallback:
        r2 = run_one("gc_true_micro2", True, 2, plan, arrays, tokens, args.model_dir, sep_id, pad_id, double_sep, args.output, device)
        report["runs"].append(r2)

    write_json(args.output / "smoke_report.json", report)
    print("\n=== FINAL SMOKE REPORT SAVED ===", args.output / "smoke_report.json", flush=True)


if __name__ == "__main__":
    main()
