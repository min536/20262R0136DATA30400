"""P3-C: Full 12-layer RoBERTa-base Bi-Encoder with Stage 1 BM25F top-99 hard negatives and large in-batch InfoNCE.

Reuses the exact RoBERTa balanced256 structured token cache and U50/M3 depth-150 preparation folder (no duplicate upload).
Outputs DEV [4000, 150] and Test [19858, 150] dense cosines aligned with the U50/M3 candidate pool, full-50k DEV R@10,
and compact bf16 weights_only.pt (~250MB).
"""

import argparse
import gc
import json
from pathlib import Path
import time

import numpy as np
import torch

from reviewmatch.artifacts import read_json, seed_everything, source_fingerprint, write_json
from reviewmatch.batching import block_topk
from reviewmatch.cross_encoder import build_optimizer_groups, load_encoder, sample_negatives, schedule
from reviewmatch.data import sha256_file
from reviewmatch.neural import apply_update, batch_inputs, capture_rng, checkpoint_read, checkpoint_write, encode_sharded, native_bf16, pooled, precision_context, precision_name, restore_rng, retrieval_loss, save_weights_only
from reviewmatch.preparation import digest_object
from reviewmatch.token_cache import REVIEWED, tokenizer_files_for, validate_model, verify_tokens


class BiEncoderWrapper(torch.nn.Module):
    """Thin wrapper so build_optimizer_groups applies LLRD cleanly to the underlying encoder."""

    def __init__(self, encoder, gradient_checkpointing=False, pooling="mean"):
        super().__init__()
        self.encoder = encoder
        if pooling not in ("mean", "cls"):
            raise ValueError("Unsupported bi-encoder pooling")
        self.pooling = pooling
        if gradient_checkpointing:
            self.encoder.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    def forward(self, **inputs):
        return pooled(self.encoder, inputs)[self.pooling]


def train_biencoder(wrapper, tokens, groups, config, output, device, binding, seed=42, stop_after=None, stop_at=None):
    seed_everything(seed)
    for param in wrapper.parameters():
        param.requires_grad = True
    unfreeze = int(config.get("unfreeze_last_layers", 0))
    if 0 < unfreeze < len(wrapper.encoder.encoder.layer):
        for param in wrapper.encoder.parameters():
            param.requires_grad = False
        for layer in wrapper.encoder.encoder.layer[-unfreeze:]:
            for param in layer.parameters():
                param.requires_grad = True
    wrapper.to(device)
    query_rows, gold_rows, pool = groups["query_rows"], groups["gold_rows"], groups["negative_pool"]
    n = len(query_rows)
    batch_size = int(config["batch_size"])
    micro = int(config["microbatch"])
    hard_neg = int(config.get("hard_negatives", 1))
    updates_per_epoch = (n + batch_size - 1) // batch_size
    total_steps = updates_per_epoch * int(config["epochs"])
    layer_decay = float(config.get("layer_decay", 0.9))
    keep_checkpoints = int(config.get("keep_checkpoints", 1))
    optimizer = torch.optim.AdamW(build_optimizer_groups(wrapper, config["learning_rate"], config["weight_decay"], layer_decay=layer_decay), lr=config["learning_rate"])
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, schedule(total_steps, config["warmup_fraction"]))
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda" and not native_bf16())
    identity = digest_object({"kind": "biencoder_p3c", "binding": binding, "config": config, "seed": seed, "queries": n})
    step, history, seconds, overflow_retries = 0, [], 0.0, 0
    if (Path(output) / "current.json").exists():
        state = checkpoint_read(output, identity)
        wrapper.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        scaler.load_state_dict(state["scaler"])
        step, history, micro, seconds = state["step"], state["history"], state["actual_microbatch"], state["seconds"]
        overflow_retries = state.get("overflow_retries", 0)
        restore_rng(state["rng"])

    def save():
        return checkpoint_write(output, {"binding": identity, "step": step, "model": wrapper.state_dict(), "optimizer": optimizer.state_dict(),
                                         "scheduler": scheduler.state_dict(), "scaler": scaler.state_dict(), "rng": capture_rng(),
                                         "history": history, "actual_microbatch": micro, "seconds": seconds, "overflow_retries": overflow_retries},
                                keep=keep_checkpoints)

    for update in range(step, total_steps):
        if (stop_after is not None and update >= stop_after) or (stop_at is not None and time.time() >= stop_at):
            break
        begin = time.perf_counter()
        epoch, cursor = divmod(update, updates_per_epoch)
        order = np.random.default_rng(seed + epoch).permutation(n)
        rows = order[cursor * batch_size : (cursor + 1) * batch_size]
        q_idx = np.asarray(query_rows[rows], dtype=np.int64)
        pos_idx = np.asarray(gold_rows[rows], dtype=np.int64)
        neg_idx = np.stack([sample_negatives(pool[i], i, epoch, hard_neg, seed) for i in rows]) if hard_neg > 0 else np.empty((len(rows), 0), dtype=np.int64)
        before = capture_rng()

        def compute(attempt):
            nonlocal micro
            if attempt:
                restore_rng(before)
            while True:
                optimizer.zero_grad(set_to_none=True)
                wrapper.train()
                total = 0.0
                try:
                    for start in range(0, len(rows), micro):
                        sl = slice(start, start + micro)
                        qs = q_idx[sl]
                        ps = pos_idx[sl]
                        ns = neg_idx[sl]
                        cand_mat = np.concatenate([ps[:, None], ns], axis=1)
                        candidates, inv = np.unique(cand_mat.ravel(), return_inverse=True)
                        targets = torch.tensor(inv.reshape(cand_mat.shape)[:, 0], dtype=torch.long, device=device)
                        q_in = batch_inputs(tokens["query"], tokens["query_lengths"], qs, device)
                        d_in = batch_inputs(tokens["product"], tokens["product_lengths"], candidates, device)
                        with precision_context(device):
                            q_vec = wrapper(**q_in)
                            d_vec = wrapper(**d_in)
                            loss = retrieval_loss(q_vec, d_vec, targets, config["temperature"]) * len(qs) / len(rows)
                        if not torch.isfinite(loss):
                            raise ValueError("Nonfinite bi-encoder loss")
                        scaler.scale(loss).backward()
                        total += float(loss.detach())
                    return total
                except torch.cuda.OutOfMemoryError:
                    if micro <= 4 or config.get("fixed_microbatch", False):
                        raise
                    micro = max(4, micro // 2)
                    optimizer.zero_grad(set_to_none=True)
                    q_vec = d_vec = loss = q_in = d_in = None
                    gc.collect()
                    torch.cuda.empty_cache()
                    restore_rng(before)

        total, retried = apply_update(compute, optimizer, scaler, wrapper)
        overflow_retries += retried
        scheduler.step()
        step = update + 1
        history.append(total)
        seconds += time.perf_counter() - begin
        if step == 1 or step % 25 == 0 or step == total_steps:
            print(f"p3c: update {step}/{total_steps} loss {total:.4f} micro={micro} q/s {step * batch_size / max(seconds, 1e-6):.1f}", flush=True)
        if step % updates_per_epoch == 0:
            save()
    pointer = Path(output) / "current.json"
    path = Path(output) / read_json(pointer)["file"] if pointer.exists() and read_json(pointer)["step"] == step else save()
    receipt = {"complete": step == total_steps, "completed_steps": step, "target_steps": total_steps, "checkpoint_sha256": sha256_file(path),
               "loss_history": history, "microbatch": micro, "batch_size": batch_size, "amp_overflow_retries": overflow_retries,
               "training_seconds": round(seconds, 1), "precision": precision_name(device)}
    if step == total_steps and config.get("weights_only_dtype"):
        receipt["weights_only"] = save_weights_only(Path(output) / "weights_only.pt", wrapper, step, identity, dtype_name=config["weights_only_dtype"])
    return wrapper, receipt


def pool_cosines(query_vecs, catalog_vecs, query_rows, candidate_rows, batch=512):
    out = np.empty(candidate_rows.shape, dtype=np.float32)
    for start in range(0, len(query_rows), batch):
        sl = slice(start, min(len(query_rows), start + batch))
        qv = np.asarray(query_vecs[query_rows[sl]], dtype=np.float32)
        cv = np.asarray(catalog_vecs[candidate_rows[sl]], dtype=np.float32)
        out[sl] = np.einsum("qd,qkd->qk", qv, cv)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--plan", type=Path, default=Path("configs/aws_biencoder_p3c.json"))
    parser.add_argument("--prepared", type=Path, required=True)
    parser.add_argument("--tokens", type=Path, required=True)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--smoke", type=int, default=0)
    args = parser.parse_args()

    plan = read_json(args.plan)
    if REVIEWED.get(plan["model_id"]) != plan["revision"]:
        raise ValueError("Plan must use a reviewed model revision")
    token_manifest = verify_tokens(args.tokens)
    provenance = validate_model(args.model_dir)
    if (provenance["model_id"], provenance["revision"]) != (plan["model_id"], plan["revision"]):
        raise ValueError("Staged model does not match plan")
    req_tok = tokenizer_files_for(provenance["model_id"])
    if any(provenance["files"].get(name) != token_manifest["model"]["files"].get(name) for name in req_tok):
        raise ValueError("Model tokenizer does not match token cache")
    prepped = read_json(args.prepared / "preparation_manifest.json")
    if prepped["token_cache_identity"] != token_manifest["cache_identity"]:
        raise ValueError("Prepared inputs belong to a different token cache")

    variant = plan["input"]["variant"]
    tokens = {
        "query": np.load(args.tokens / variant / "queries.npy", mmap_mode="r", allow_pickle=False),
        "query_lengths": np.load(args.tokens / variant / "queries_lengths.npy", mmap_mode="r", allow_pickle=False),
        "product": np.load(args.tokens / variant / "catalog.npy", mmap_mode="r", allow_pickle=False),
        "product_lengths": np.load(args.tokens / variant / "catalog_lengths.npy", mmap_mode="r", allow_pickle=False),
    }
    arrays = {name: np.load(args.prepared / f"{name}.npy", allow_pickle=False) for name in (
        "train_query_rows", "train_gold_rows", "train_negative_pool",
        "dev_query_rows", "dev_candidate_rows", "dev_gold_rows",
        "test_query_rows", "test_candidate_rows",
    )}
    if args.smoke:
        arrays = {k: v[: args.smoke] for k, v in arrays.items()}
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    binding = {"plan": plan, "tokens": token_manifest["cache_identity"], "model": provenance, "source": source_fingerprint(), "smoke": args.smoke}
    write_json(output / "binding.json", binding)

    seed_everything(plan["seed"])
    wrapper = BiEncoderWrapper(load_encoder(args.model_dir), gradient_checkpointing=bool(plan["trial"].get("gradient_checkpointing", False)))
    groups = {"query_rows": arrays["train_query_rows"], "gold_rows": arrays["train_gold_rows"], "negative_pool": arrays["train_negative_pool"]}
    started = time.time()
    wrapper, receipt = train_biencoder(wrapper, tokens, groups, plan["trial"], output / "checkpoint", device, digest_object(binding), plan["seed"],
                                       stop_after=4 if args.smoke else None)
    write_json(output / "training.json", receipt)
    if args.smoke:
        print(json.dumps({"smoke_complete": True, "steps": receipt["completed_steps"], "microbatch": receipt["microbatch"], "seconds": round(time.time() - started, 2)}, indent=2))
        return
    if not receipt["complete"]:
        raise RuntimeError("Bi-encoder training did not complete")

    inf = plan["inference"]
    cat_vecs = encode_sharded(wrapper.encoder, tokens["product"], tokens["product_lengths"], output / "features" / "catalog",
                              digest_object({"ckpt": receipt["checkpoint_sha256"], "group": "catalog"}), device,
                              inf["token_budget"], inf["max_batch_size"], inf["shard_rows"])["mean"]
    active_q = np.unique(np.concatenate([arrays["dev_query_rows"], arrays["test_query_rows"]]))
    q_to_local = np.full(len(tokens["query"]), -1, dtype=np.int32)
    q_to_local[active_q] = np.arange(len(active_q), dtype=np.int32)
    q_vecs = encode_sharded(wrapper.encoder, tokens["query"][active_q], tokens["query_lengths"][active_q], output / "features" / "queries",
                            digest_object({"ckpt": receipt["checkpoint_sha256"], "group": "queries"}), device,
                            inf["token_budget"], inf["max_batch_size"], inf["shard_rows"])["mean"]

    dev_local = q_to_local[arrays["dev_query_rows"]]
    test_local = q_to_local[arrays["test_query_rows"]]
    dev_cos = pool_cosines(q_vecs, cat_vecs, dev_local, arrays["dev_candidate_rows"])
    test_cos = pool_cosines(q_vecs, cat_vecs, test_local, arrays["test_candidate_rows"])
    np.save(output / "dev_cosines.npy", dev_cos, allow_pickle=False)
    np.save(output / "test_cosines.npy", test_cos, allow_pickle=False)

    # Evaluate full-50k Recall@10 and in-pool-150 Recall@10 on DEV
    top10_50k = block_topk(np.asarray(q_vecs[dev_local], dtype=np.float32), np.asarray(cat_vecs, dtype=np.float32), k=10)
    full50k_hits = int((top10_50k == arrays["dev_gold_rows"][:, None]).any(axis=1).sum())
    order150 = np.argsort(-dev_cos, axis=1, kind="stable")[:, :10]
    top10_150 = np.take_along_axis(arrays["dev_candidate_rows"], order150, axis=1)
    pool150_hits = int((top10_150 == arrays["dev_gold_rows"][:, None]).any(axis=1).sum())
    summary = {
        "complete": True,
        "model_id": plan["model_id"],
        "revision": plan["revision"],
        "dev_full50k_hits_at_10": full50k_hits,
        "dev_full50k_recall_at_10": full50k_hits / len(arrays["dev_gold_rows"]),
        "dev_pool150_hits_at_10": pool150_hits,
        "dev_pool150_recall_at_10": pool150_hits / len(arrays["dev_gold_rows"]),
        "dev_cosines_sha256": sha256_file(output / "dev_cosines.npy"),
        "test_cosines_sha256": sha256_file(output / "test_cosines.npy"),
        "elapsed_seconds": round(time.time() - started, 1),
    }
    write_json(output / "complete.json", summary)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
