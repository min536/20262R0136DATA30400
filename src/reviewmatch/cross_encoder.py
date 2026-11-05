"""BERT cross-encoder over cached token IDs: pair building, resumable listwise training and sharded scoring."""

import gc
import importlib.metadata
import os
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .artifacts import read_json, seed_everything, write_json
from .data import sha256_file
from .neural import capture_rng, checkpoint_read, checkpoint_write, precision_context, restore_rng
from .preparation import digest_object


class CrossEncoder(nn.Module):
    """BERT with its pretrained pooler, dropout and a linear relevance head (as in sequence-pair classification)."""

    def __init__(self, encoder, dropout):
        super().__init__()
        if getattr(encoder, "pooler", None) is None:
            raise ValueError("The cross-encoder needs the encoder's pooler layer")
        self.encoder = encoder
        self.dropout = nn.Dropout(dropout)
        self.head = nn.Linear(encoder.config.hidden_size, 1)
        nn.init.normal_(self.head.weight, std=encoder.config.initializer_range)
        nn.init.zeros_(self.head.bias)

    def forward(self, input_ids, attention_mask, token_type_ids):
        pooled = self.encoder(input_ids=input_ids, attention_mask=attention_mask, token_type_ids=token_type_ids).pooler_output
        return self.head(self.dropout(pooled)).squeeze(-1).float()


def _segment(tokens, length, limit, sep_id, drop_first):
    sequence = np.asarray(tokens[: int(length)])
    if sequence[-1] != sep_id:
        raise ValueError("Cached sequences must end with [SEP]")
    if drop_first:
        sequence = sequence[1:]
    if len(sequence) > limit:
        sequence = np.concatenate([sequence[: limit - 1], [sep_id]])
    return sequence


def pair_inputs(query_tokens, query_lengths, product_tokens, product_lengths, query_rows, product_rows, layout, sep_id, device, pad_multiple=8):
    """[CLS] review [SEP] product [SEP] from two cached [CLS] ... [SEP] sequences; the product's [CLS] is dropped."""
    query_rows, product_rows = np.asarray(query_rows), np.asarray(product_rows)
    if query_rows.shape != product_rows.shape:
        raise ValueError("Each pair needs one query row and one product row")
    pieces = []
    for q, p in zip(query_rows.tolist(), product_rows.tolist()):
        first = _segment(query_tokens[q], query_lengths[q], layout["query_tokens"], sep_id, drop_first=False)
        second = _segment(product_tokens[p], product_lengths[p], layout["product_tokens"] - 1, sep_id, drop_first=True)
        pieces.append((first, second))
    lengths = np.asarray([len(a) + len(b) for a, b in pieces])
    if lengths.max() > layout["max_pair_tokens"]:
        raise ValueError("A pair exceeds the planned pair length")
    width = int(((lengths.max() + pad_multiple - 1) // pad_multiple) * pad_multiple)
    ids = np.zeros((len(pieces), width), dtype=np.int64)
    types = np.zeros((len(pieces), width), dtype=np.int64)
    for row, (a, b) in enumerate(pieces):
        ids[row, : len(a)] = a
        ids[row, len(a) : len(a) + len(b)] = b
        types[row, len(a) : len(a) + len(b)] = 1
    mask = np.arange(width)[None, :] < lengths[:, None]
    return {"input_ids": torch.tensor(ids, device=device), "attention_mask": torch.tensor(mask.astype(np.int64), device=device),
            "token_type_ids": torch.tensor(types, device=device)}


def sample_negatives(pool, query, epoch, count, seed):
    """Seeded per (epoch, query): a resumed run draws exactly the same negatives."""
    valid = pool[pool >= 0]
    if len(valid) < count:
        raise ValueError("Negative pool is smaller than the requested count")
    return np.random.default_rng([seed, epoch, int(query)]).choice(valid, size=count, replace=False)


def schedule(total_steps, warmup_fraction):
    warmup = max(1, int(total_steps * warmup_fraction))
    return lambda step: min((step + 1) / warmup, max(0.0, (total_steps - step) / max(1, total_steps - warmup)))


def train_cross_encoder(model, tokens, groups, config, layout, sep_id, output, device, binding, seed=42, stop_after=None, stop_at=None):
    """Listwise softmax loss over (gold, negatives) per query. groups: query_rows, gold_rows, negative_pool (token-cache rows)."""
    seed_everything(seed)
    model.to(device)
    query_rows, gold_rows, pool = groups["query_rows"], groups["gold_rows"], groups["negative_pool"]
    n = len(query_rows)
    per_update = config["queries_per_update"]
    micro = config["microbatch_queries"]
    updates_per_epoch = (n + per_update - 1) // per_update
    total_steps = updates_per_epoch * config["epochs"]
    decay = [p for name, p in model.named_parameters() if not name.endswith("bias") and "LayerNorm" not in name]
    no_decay = [p for name, p in model.named_parameters() if name.endswith("bias") or "LayerNorm" in name]
    optimizer = torch.optim.AdamW([{"params": decay, "weight_decay": config["weight_decay"]}, {"params": no_decay, "weight_decay": 0.0}], lr=config["learning_rate"])
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, schedule(total_steps, config["warmup_fraction"]))
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda" and not torch.cuda.is_bf16_supported())
    identity = digest_object({"kind": "cross_encoder", "binding": binding, "config": config, "layout": layout, "seed": seed, "queries": n})
    step, history, seconds = 0, [], 0.0
    if (Path(output) / "current.json").exists():
        state = checkpoint_read(output, identity)
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        scaler.load_state_dict(state["scaler"])
        step, history, micro, seconds = state["step"], state["history"], state["actual_microbatch"], state["seconds"]
        restore_rng(state["rng"])

    def save():
        return checkpoint_write(output, {"binding": identity, "step": step, "model": model.state_dict(), "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
                                         "scaler": scaler.state_dict(), "rng": capture_rng(), "history": history, "actual_microbatch": micro, "seconds": seconds})

    group_size = 1 + config["negatives"]
    for update in range(step, total_steps):
        if (stop_after is not None and update >= stop_after) or (stop_at is not None and time.time() >= stop_at):
            break
        begin = time.perf_counter()
        epoch, cursor = divmod(update, updates_per_epoch)
        order = np.random.default_rng(seed + epoch).permutation(n)
        rows = order[cursor * per_update:(cursor + 1) * per_update]
        products = np.stack([np.concatenate([[gold_rows[i]], sample_negatives(pool[i], i, epoch, config["negatives"], seed)]) for i in rows])
        before = capture_rng()
        while True:
            optimizer.zero_grad(set_to_none=True)
            model.train()
            total = 0.0
            try:
                for start in range(0, len(rows), micro):
                    block = slice(start, start + micro)
                    count = len(rows[block])
                    inputs = pair_inputs(tokens["query"], tokens["query_lengths"], tokens["product"], tokens["product_lengths"],
                                         np.repeat(query_rows[rows[block]], group_size), products[block].reshape(-1), layout, sep_id, device)
                    with precision_context(device):
                        logits = model(**inputs).view(count, group_size)
                    loss = F.cross_entropy(logits, torch.zeros(count, dtype=torch.long, device=device)) * count / len(rows)
                    if not torch.isfinite(loss):
                        raise ValueError("Nonfinite cross-encoder loss")
                    scaler.scale(loss).backward()
                    total += float(loss.detach())
                break
            except torch.cuda.OutOfMemoryError:
                if micro == 1:
                    raise
                micro = max(1, micro // 2)
                optimizer.zero_grad(set_to_none=True)
                inputs = logits = loss = None
                gc.collect()
                torch.cuda.empty_cache()
                restore_rng(before)
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        old_scale = scaler.get_scale()
        scaler.step(optimizer)
        scaler.update()
        if scaler.get_scale() < old_scale:
            raise RuntimeError("AMP overflow; checkpoint retained before this optimizer update")
        scheduler.step()
        step = update + 1
        history.append(total)
        seconds += time.perf_counter() - begin
        if step % 100 == 0 or step % updates_per_epoch == 0:
            save()
    pointer = Path(output) / "current.json"
    path = Path(output) / read_json(pointer)["file"] if pointer.exists() and read_json(pointer)["step"] == step else save()
    return model, {"complete": step == total_steps, "completed_steps": step, "target_steps": total_steps, "checkpoint_sha256": sha256_file(path),
                   "loss_history": history, "microbatch_queries": micro, "queries_per_update": per_update, "group_size": group_size,
                   "training_seconds": round(seconds, 1), "pairs_per_second": round(step * per_update * group_size / seconds, 1) if seconds else None}


def score_candidates(model, tokens, query_rows, candidate_rows, layout, sep_id, output, identity, device, pairs_per_batch=256, shard_queries=256, stop_at=None):
    """Score every (query, candidate) pair in resumable shards; returns a float32 [queries, depth] array."""
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    binding = {"identity": identity, "queries": int(len(query_rows)), "depth": int(candidate_rows.shape[1]), "device": device.type, "torch": torch.__version__,
               "transformers": importlib.metadata.version("transformers"), "precision": "float32" if device.type != "cuda" else "bf16" if torch.cuda.is_bf16_supported() else "fp16"}
    if (output / "binding.json").exists():
        if read_json(output / "binding.json") != binding:
            raise ValueError("Score cache binding changed; use a fresh output")
    else:
        write_json(output / "binding.json", binding)
    if (output / "manifest.json").exists():
        manifest = read_json(output / "manifest.json")
        if sha256_file(output / "scores.npy") != manifest["scores_sha256"]:
            raise ValueError("Score cache is damaged")
        return np.load(output / "scores.npy", allow_pickle=False), manifest
    model.eval()
    depth = candidate_rows.shape[1]
    for start in range(0, len(query_rows), shard_queries):
        path, receipt = output / f"shard_{start:08d}.npy", output / f"shard_{start:08d}.json"
        if receipt.exists():
            if not path.exists() or sha256_file(path) != read_json(receipt)["sha256"]:
                raise ValueError("Completed score shard changed")
            continue
        if stop_at is not None and time.time() >= stop_at:
            raise TimeoutError("Session reserve reached before next score shard")
        stop = min(len(query_rows), start + shard_queries)
        flat_queries = np.repeat(np.asarray(query_rows[start:stop]), depth)
        flat_products = np.asarray(candidate_rows[start:stop]).reshape(-1)
        scores = np.empty(len(flat_queries), dtype=np.float32)
        pending = [np.arange(i, min(i + pairs_per_batch, len(flat_queries))) for i in range(0, len(flat_queries), pairs_per_batch)]
        begin = time.perf_counter()
        with torch.inference_mode():
            while pending:
                indices = pending.pop(0)
                try:
                    inputs = pair_inputs(tokens["query"], tokens["query_lengths"], tokens["product"], tokens["product_lengths"], flat_queries[indices], flat_products[indices], layout, sep_id, device)
                    with precision_context(device):
                        scores[indices] = model(**inputs).cpu().numpy()
                except torch.cuda.OutOfMemoryError:
                    if len(indices) == 1:
                        raise
                    torch.cuda.empty_cache()
                    middle = len(indices) // 2
                    pending = [indices[:middle], indices[middle:]] + pending
        if not np.isfinite(scores).all():
            raise ValueError("Nonfinite cross-encoder scores")
        temporary = output / f".shard_{start:08d}.npy"
        with temporary.open("wb") as stream:
            np.save(stream, scores.reshape(stop - start, depth), allow_pickle=False)
        os.replace(temporary, path)
        write_json(receipt, {"sha256": sha256_file(path), "queries": stop - start, "pairs": len(flat_queries), "seconds": round(time.perf_counter() - begin, 2)})
    shards = sorted(output.glob("shard_*.npy"))
    scores = np.concatenate([np.load(path, allow_pickle=False) for path in shards])
    if scores.shape != (len(query_rows), depth):
        raise ValueError("Score shards do not cover every query")
    np.save(output / "scores.npy", scores, allow_pickle=False)
    receipts = [read_json(path.with_suffix(".json")) for path in shards]
    manifest = {"complete": True, "binding": binding, "scores_sha256": sha256_file(output / "scores.npy"),
                "seconds": round(sum(r["seconds"] for r in receipts), 1), "pairs": int(sum(r["pairs"] for r in receipts))}
    manifest["pairs_per_second"] = round(manifest["pairs"] / manifest["seconds"], 1) if manifest["seconds"] else None
    write_json(output / "manifest.json", manifest)
    return scores, manifest
