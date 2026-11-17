"""BERT cross-encoder over cached token IDs: pair building, resumable listwise training and sharded scoring."""

from concurrent.futures import ThreadPoolExecutor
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
from .neural import apply_update, capture_rng, checkpoint_read, checkpoint_write, native_bf16, precision_context, precision_name, restore_rng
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


def pair_arrays(query_tokens, query_lengths, product_tokens, product_lengths, query_rows, product_rows, layout, sep_id, pad_multiple=8):
    """[CLS] review [SEP] product [SEP] from two cached [CLS] ... [SEP] sequences; the product's [CLS] is dropped.

    Vectorized over all pairs. A segment longer than its limit keeps its first limit - 1 tokens and ends with [SEP].
    Returns int64 numpy arrays (input_ids, attention_mask, token_type_ids) padded to a multiple of pad_multiple.
    """
    q, p = np.asarray(query_rows, dtype=np.int64), np.asarray(product_rows, dtype=np.int64)
    if q.shape != p.shape or q.ndim != 1:
        raise ValueError("Each pair needs one query row and one product row")
    query_len = np.asarray(query_lengths[q], dtype=np.int64)
    product_len = np.asarray(product_lengths[p], dtype=np.int64)
    queries, products = np.asarray(query_tokens[q]), np.asarray(product_tokens[p])
    rows = np.arange(len(q))
    if (query_len < 1).any() or (product_len < 2).any() or (queries[rows, query_len - 1] != sep_id).any() or (products[rows, product_len - 1] != sep_id).any():
        raise ValueError("Cached sequences must end with [SEP]")
    query_limit, product_limit = layout["query_tokens"], layout["product_tokens"] - 1
    first = np.minimum(query_len, query_limit)
    second = np.minimum(product_len - 1, product_limit)
    lengths = first + second
    if lengths.max() > layout["max_pair_tokens"]:
        raise ValueError("A pair exceeds the planned pair length")
    width = int(((lengths.max() + pad_multiple - 1) // pad_multiple) * pad_multiple)
    position = np.broadcast_to(np.arange(width), (len(q), width))
    in_first = position < first[:, None]
    in_second = ~in_first & (position < lengths[:, None])
    from_query = np.take_along_axis(queries, np.minimum(position, queries.shape[1] - 1), axis=1)
    from_product = np.take_along_axis(products, np.clip(position - first[:, None] + 1, 0, products.shape[1] - 1), axis=1)
    ids = np.where(in_first, from_query, np.where(in_second, from_product, 0)).astype(np.int64)
    cut = query_len > query_limit
    ids[rows[cut], first[cut] - 1] = sep_id
    cut = product_len - 1 > product_limit
    ids[rows[cut], lengths[cut] - 1] = sep_id
    return ids, (in_first | in_second).astype(np.int64), in_second.astype(np.int64)


def to_device(arrays, device, pin=False):
    ids, mask, types = (torch.from_numpy(a) for a in arrays)
    if pin:
        ids, mask, types = ids.pin_memory(), mask.pin_memory(), types.pin_memory()
    return {"input_ids": ids.to(device, non_blocking=pin), "attention_mask": mask.to(device, non_blocking=pin), "token_type_ids": types.to(device, non_blocking=pin)}


def pair_inputs(query_tokens, query_lengths, product_tokens, product_lengths, query_rows, product_rows, layout, sep_id, device, pad_multiple=8):
    return to_device(pair_arrays(query_tokens, query_lengths, product_tokens, product_lengths, query_rows, product_rows, layout, sep_id, pad_multiple), device)


def sample_negatives(pool, query, epoch, count, seed):
    """Seeded per (epoch, query): a resumed run draws exactly the same negatives."""
    valid = pool[pool >= 0]
    if len(valid) < count:
        raise ValueError("Negative pool is smaller than the requested count")
    return np.random.default_rng([seed, epoch, int(query)]).choice(valid, size=count, replace=False)


def alternate_draws(rows, epoch, probability, seed, stream):
    """Seeded per (epoch, query, stream): which queries of an update use their alternate input; a resumed run draws the same."""
    return np.asarray([np.random.default_rng([seed, epoch, int(query), stream]).random() < probability for query in rows], dtype=bool)


def schedule(total_steps, warmup_fraction):
    warmup = max(1, int(total_steps * warmup_fraction))
    return lambda step: min((step + 1) / warmup, max(0.0, (total_steps - step) / max(1, total_steps - warmup)))


def train_cross_encoder(model, tokens, groups, config, layout, sep_id, output, device, binding, seed=42, stop_after=None, stop_at=None, progress=None):
    """Listwise softmax loss over (gold, negatives) per query. groups: query_rows, gold_rows, negative_pool (token-cache rows).
    Optional masking augmentation, drawn per (epoch, query): with config query_alt_probability the query uses groups alt_query_rows;
    with config product_alt_probability every product of the group uses its row + groups product_alt_offset."""
    seed_everything(seed)
    model.to(device)
    query_rows, gold_rows, pool = groups["query_rows"], groups["gold_rows"], groups["negative_pool"]
    n = len(query_rows)
    query_alt, product_alt = config.get("query_alt_probability", 0), config.get("product_alt_probability", 0)
    if (query_alt and groups.get("alt_query_rows") is None) or (product_alt and not groups.get("product_alt_offset")):
        raise ValueError("The plan asks for alternate inputs that the prepared folder does not hold")
    per_update = config["queries_per_update"]
    micro = config["microbatch_queries"]
    updates_per_epoch = (n + per_update - 1) // per_update
    total_steps = updates_per_epoch * config["epochs"]
    decay = [p for name, p in model.named_parameters() if not name.endswith("bias") and "LayerNorm" not in name]
    no_decay = [p for name, p in model.named_parameters() if name.endswith("bias") or "LayerNorm" in name]
    optimizer = torch.optim.AdamW([{"params": decay, "weight_decay": config["weight_decay"]}, {"params": no_decay, "weight_decay": 0.0}], lr=config["learning_rate"])
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, schedule(total_steps, config["warmup_fraction"]))
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda" and not native_bf16())
    identity = digest_object({"kind": "cross_encoder", "binding": binding, "config": config, "layout": layout, "seed": seed, "queries": n})
    step, history, seconds, overflow_retries = 0, [], 0.0, 0
    if (Path(output) / "current.json").exists():
        state = checkpoint_read(output, identity)
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        scaler.load_state_dict(state["scaler"])
        step, history, micro, seconds = state["step"], state["history"], state["actual_microbatch"], state["seconds"]
        overflow_retries = state.get("overflow_retries", 0)
        restore_rng(state["rng"])

    def save():
        return checkpoint_write(output, {"binding": identity, "step": step, "model": model.state_dict(), "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
                                         "scaler": scaler.state_dict(), "rng": capture_rng(), "history": history, "actual_microbatch": micro, "seconds": seconds,
                                         "overflow_retries": overflow_retries})

    group_size = 1 + config["negatives"]
    every = config.get("checkpoint_seconds")  # None: every 100 updates; otherwise by elapsed time (and always at epoch ends and on pause)
    last_save = time.time()
    for update in range(step, total_steps):
        if (stop_after is not None and update >= stop_after) or (stop_at is not None and time.time() >= stop_at):
            break
        begin = time.perf_counter()
        epoch, cursor = divmod(update, updates_per_epoch)
        order = np.random.default_rng(seed + epoch).permutation(n)
        rows = order[cursor * per_update:(cursor + 1) * per_update]
        products = np.stack([np.concatenate([[gold_rows[i]], sample_negatives(pool[i], i, epoch, config["negatives"], seed)]) for i in rows])
        queries = np.asarray(query_rows[rows])
        if query_alt:
            queries = np.where(alternate_draws(rows, epoch, query_alt, seed, 1), groups["alt_query_rows"][rows], queries)
        if product_alt:
            products = np.where(alternate_draws(rows, epoch, product_alt, seed, 2)[:, None], products + groups["product_alt_offset"], products)
        before = capture_rng()

        def compute(attempt):
            nonlocal micro
            if attempt:
                restore_rng(before)
            while True:
                optimizer.zero_grad(set_to_none=True)
                model.train()
                total = 0.0
                try:
                    for start in range(0, len(rows), micro):
                        block = slice(start, start + micro)
                        count = len(rows[block])
                        inputs = pair_inputs(tokens["query"], tokens["query_lengths"], tokens["product"], tokens["product_lengths"],
                                             np.repeat(queries[block], group_size), products[block].reshape(-1), layout, sep_id, device)
                        with precision_context(device):
                            logits = model(**inputs).view(count, group_size)
                        loss = F.cross_entropy(logits, torch.zeros(count, dtype=torch.long, device=device)) * count / len(rows)
                        if not torch.isfinite(loss):
                            raise ValueError("Nonfinite cross-encoder loss")
                        scaler.scale(loss).backward()
                        total += float(loss.detach())
                    return total
                except torch.cuda.OutOfMemoryError:
                    if micro == 1:
                        raise
                    micro = max(1, micro // 2)
                    optimizer.zero_grad(set_to_none=True)
                    inputs = logits = loss = None
                    gc.collect()
                    torch.cuda.empty_cache()
                    restore_rng(before)

        total, retried = apply_update(compute, optimizer, scaler, model)
        overflow_retries += retried
        scheduler.step()
        step = update + 1
        history.append(total)
        seconds += time.perf_counter() - begin
        if step % updates_per_epoch == 0 or (step % 100 == 0 if every is None else time.time() - last_save >= every):
            save()
            last_save = time.time()
        if progress is not None:
            progress(step, total_steps, total, step * per_update * group_size / seconds if seconds else None)
    pointer = Path(output) / "current.json"
    path = Path(output) / read_json(pointer)["file"] if pointer.exists() and read_json(pointer)["step"] == step else save()
    return model, {"complete": step == total_steps, "completed_steps": step, "target_steps": total_steps, "checkpoint_sha256": sha256_file(path),
                   "loss_history": history, "microbatch_queries": micro, "queries_per_update": per_update, "group_size": group_size,
                   "amp_overflow_retries": overflow_retries, "training_seconds": round(seconds, 1), "pairs_per_second": round(step * per_update * group_size / seconds, 1) if seconds else None}


def score_candidates(model, tokens, query_rows, candidate_rows, layout, sep_id, output, identity, device, pairs_per_batch=256, shard_queries=256, stop_at=None, progress=None):
    """Score every (query, candidate) pair in resumable shards; returns a float32 [queries, depth] array."""
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    binding = {"identity": identity, "queries": int(len(query_rows)), "depth": int(candidate_rows.shape[1]), "device": device.type, "torch": torch.__version__,
               "transformers": importlib.metadata.version("transformers"), "precision": precision_name(device), "batching": "length_sorted"}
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
    pin = device.type == "cuda"
    build = lambda q, p: pair_arrays(tokens["query"], tokens["query_lengths"], tokens["product"], tokens["product_lengths"], q, p, layout, sep_id)
    total_queries, done = len(query_rows), 0
    with ThreadPoolExecutor(max_workers=1) as pool:
        for start in range(0, len(query_rows), shard_queries):
            path, receipt = output / f"shard_{start:08d}.npy", output / f"shard_{start:08d}.json"
            stop = min(len(query_rows), start + shard_queries)
            if receipt.exists():
                if not path.exists() or sha256_file(path) != read_json(receipt)["sha256"]:
                    raise ValueError("Completed score shard changed")
                done = stop
                continue
            if stop_at is not None and time.time() >= stop_at:
                raise TimeoutError("Session reserve reached before next score shard")
            flat_queries = np.repeat(np.asarray(query_rows[start:stop]), depth)
            flat_products = np.asarray(candidate_rows[start:stop]).reshape(-1)
            # Longest pairs first, so batches share a padded width and an OOM shows up on the first batch.
            pair_length = np.asarray(tokens["query_lengths"][flat_queries]) + np.asarray(tokens["product_lengths"][flat_products])
            order = np.argsort(-pair_length, kind="stable")
            scores = np.empty(len(flat_queries), dtype=np.float32)
            pending = [order[i : i + pairs_per_batch] for i in range(0, len(order), pairs_per_batch)]
            ahead = None
            begin = time.perf_counter()
            with torch.inference_mode():
                while pending:
                    indices = pending.pop(0)
                    arrays = ahead[1].result() if ahead is not None and ahead[0] is indices else build(flat_queries[indices], flat_products[indices])
                    ahead = (pending[0], pool.submit(build, flat_queries[pending[0]], flat_products[pending[0]])) if pending else None
                    try:
                        with precision_context(device):
                            scores[indices] = model(**to_device(arrays, device, pin)).cpu().numpy()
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
            done = stop
            if progress is not None:
                progress(done, total_queries, len(flat_queries) / (time.perf_counter() - begin))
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
