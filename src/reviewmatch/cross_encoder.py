"""Cross-encoder over cached token IDs: BERT/RoBERTa/DeBERTa pair building, resumable listwise training and sharded scoring."""

from concurrent.futures import ThreadPoolExecutor
import gc
import importlib.metadata
import inspect
import os
from pathlib import Path
import re
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .artifacts import read_json, seed_everything, write_json
from .data import sha256_file
from .neural import apply_update, capture_rng, checkpoint_read, checkpoint_write, load_weights_only, native_bf16, precision_context, precision_name, restore_rng, save_weights_only
from .preparation import digest_object


_LAYER_RE = re.compile(r"\.layer\.(\d+)\.")


def load_encoder(model_dir, prefer_sdpa=True):
    """Load a local Hugging Face encoder safely across BERT, RoBERTa and DeBERTa-v2/v3 backbones."""
    from transformers import AutoConfig, AutoModel

    config = AutoConfig.from_pretrained(str(model_dir), local_files_only=True, trust_remote_code=False)
    model_cls = AutoModel._model_mapping[type(config)]
    kwargs = {"local_files_only": True, "trust_remote_code": False}
    if "add_pooling_layer" in inspect.signature(model_cls.__init__).parameters:
        kwargs["add_pooling_layer"] = config.model_type == "bert"
    if prefer_sdpa and getattr(model_cls, "_supports_sdpa", False):
        kwargs["attn_implementation"] = "sdpa"
    return AutoModel.from_pretrained(str(model_dir), **kwargs)


class CrossEncoder(nn.Module):
    """Encoder with pretrained pooler (BERT) or CLS dense+tanh head (RoBERTa/DeBERTa), dropout and linear relevance head."""

    def __init__(self, encoder, dropout, gradient_checkpointing=False):
        super().__init__()
        self.encoder = encoder
        self.use_token_type_ids = getattr(encoder.config, "type_vocab_size", 0) > 1
        init_std = float(getattr(encoder.config, "initializer_range", 0.02))
        if getattr(encoder, "pooler", None) is None:
            self.pooler_dense = nn.Linear(encoder.config.hidden_size, encoder.config.hidden_size)
            nn.init.normal_(self.pooler_dense.weight, std=init_std)
            nn.init.zeros_(self.pooler_dense.bias)
        else:
            self.pooler_dense = None
        self.dropout = nn.Dropout(dropout)
        self.head = nn.Linear(encoder.config.hidden_size, 1)
        nn.init.normal_(self.head.weight, std=init_std)
        nn.init.zeros_(self.head.bias)
        if gradient_checkpointing:
            self.encoder.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    def forward(self, input_ids, attention_mask, token_type_ids=None):
        kwargs = {"input_ids": input_ids, "attention_mask": attention_mask}
        if self.use_token_type_ids and token_type_ids is not None:
            kwargs["token_type_ids"] = token_type_ids
        outputs = self.encoder(**kwargs)
        if self.pooler_dense is None:
            pooled = outputs.pooler_output
        else:
            pooled = torch.tanh(self.pooler_dense(self.dropout(outputs.last_hidden_state[:, 0])))
        return self.head(self.dropout(pooled)).squeeze(-1).float()


def build_optimizer_groups(model, learning_rate, weight_decay, layer_decay=1.0):
    """AdamW parameter groups with standard bias/LayerNorm exclusion and optional layer-wise learning rate decay (LLRD)."""
    if not 0.0 < layer_decay <= 1.0:
        raise ValueError("layer_decay must be in (0, 1]")
    is_no_decay = lambda name: name.endswith("bias") or "LayerNorm" in name or "layer_norm" in name
    if layer_decay == 1.0:
        decay = [p for name, p in model.named_parameters() if p.requires_grad and not is_no_decay(name)]
        no_decay = [p for name, p in model.named_parameters() if p.requires_grad and is_no_decay(name)]
        return [{"params": decay, "weight_decay": weight_decay}, {"params": no_decay, "weight_decay": 0.0}]
    num_layers = int(getattr(model.encoder.config, "num_hidden_layers", 12))
    buckets = {}
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        match = _LAYER_RE.search(name)
        if match is not None:
            depth = max(1, num_layers - int(match.group(1)))
        elif name.startswith(("head.", "pooler_dense.", "encoder.pooler.")):
            depth = 0
        elif name.startswith("encoder.embeddings.") or "rel_embeddings" in name:
            depth = num_layers + 1
        else:
            depth = 1
        decay_flag = not is_no_decay(name)
        buckets.setdefault((depth, decay_flag), []).append(param)
    groups = []
    for (depth, decay_flag) in sorted(buckets):
        groups.append({
            "params": buckets[(depth, decay_flag)],
            "lr": learning_rate * (layer_decay ** depth),
            "weight_decay": weight_decay if decay_flag else 0.0,
        })
    return groups


def pair_arrays(query_tokens, query_lengths, product_tokens, product_lengths, query_rows, product_rows, layout, sep_id, pad_multiple=8, pad_id=0, double_sep=False):
    """[CLS] review [SEP] product [SEP] (or <s> review </s></s> product </s> when double_sep=True) from cached sequences.

    Vectorized over all pairs. A segment longer than its limit keeps its first limit - 1 tokens and ends with [SEP].
    Returns int64 numpy arrays (input_ids, attention_mask, token_type_ids) padded with pad_id to a multiple of pad_multiple.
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
    extra_sep = 1 if double_sep else 0
    first = np.minimum(query_len, query_limit)
    second = np.minimum(product_len - 1, product_limit)
    second_start = first + extra_sep
    lengths = second_start + second
    if lengths.max() > layout["max_pair_tokens"]:
        raise ValueError("A pair exceeds the planned pair length")
    width = int(((lengths.max() + pad_multiple - 1) // pad_multiple) * pad_multiple)
    position = np.broadcast_to(np.arange(width), (len(q), width))
    in_first = position < first[:, None]
    in_second = (position >= second_start[:, None]) & (position < lengths[:, None])
    from_query = np.take_along_axis(queries, np.minimum(position, queries.shape[1] - 1), axis=1)
    from_product = np.take_along_axis(products, np.clip(position - second_start[:, None] + 1, 0, products.shape[1] - 1), axis=1)
    ids = np.where(in_first, from_query, np.where(in_second, from_product, pad_id)).astype(np.int64)
    if double_sep:
        ids[rows, first] = sep_id
    cut = query_len > query_limit
    ids[rows[cut], first[cut] - 1] = sep_id
    cut = product_len - 1 > product_limit
    ids[rows[cut], lengths[cut] - 1] = sep_id
    return ids, (position < lengths[:, None]).astype(np.int64), in_second.astype(np.int64)


def to_device(arrays, device, pin=False):
    ids, mask, types = (torch.from_numpy(a) for a in arrays)
    if pin:
        ids, mask, types = ids.pin_memory(), mask.pin_memory(), types.pin_memory()
    return {"input_ids": ids.to(device, non_blocking=pin), "attention_mask": mask.to(device, non_blocking=pin), "token_type_ids": types.to(device, non_blocking=pin)}


def pair_inputs(query_tokens, query_lengths, product_tokens, product_lengths, query_rows, product_rows, layout, sep_id, device, pad_multiple=8, pad_id=0, double_sep=False, pin=False):
    return to_device(pair_arrays(query_tokens, query_lengths, product_tokens, product_lengths, query_rows, product_rows, layout, sep_id, pad_multiple, pad_id=pad_id, double_sep=double_sep), device, pin=pin)


def dynamic_pair_batches(pair_lengths, max_pairs, token_budget=None, pad_multiple=8):
    """Order pairs longest-first (so OOM surfaces on batch 0) and pack either fixed max_pairs or dynamic token_budget."""
    pair_lengths = np.asarray(pair_lengths, dtype=np.int64)
    order = np.argsort(-pair_lengths, kind="stable")
    if token_budget is None:
        return [order[i : i + max_pairs] for i in range(0, len(order), max_pairs)]
    if token_budget < 1 or max_pairs < 1:
        raise ValueError("token_budget and max_pairs must be positive")
    batches = []
    batch = []
    max_padded = 0
    for idx in order:
        padded = int(((int(pair_lengths[idx]) + pad_multiple - 1) // pad_multiple) * pad_multiple)
        if padded > token_budget:
            raise ValueError("A single pair exceeds scoring token_budget")
        next_padded = max(max_padded, padded)
        if batch and (len(batch) >= max_pairs or next_padded * (len(batch) + 1) > token_budget):
            batches.append(np.asarray(batch, dtype=np.int64))
            batch = []
            max_padded = 0
            next_padded = padded
        batch.append(int(idx))
        max_padded = next_padded
    if batch:
        batches.append(np.asarray(batch, dtype=np.int64))
    return batches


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


def train_cross_encoder(model, tokens, groups, config, layout, sep_id, output, device, binding, seed=42, stop_after=None, stop_at=None, progress=None, pad_id=0, double_sep=False, deterministic=None, on_step_debug=None):
    """Listwise softmax loss over (gold, negatives) per query. groups: query_rows, gold_rows, negative_pool (token-cache rows).
    Optional masking augmentation, drawn per (epoch, query): with config query_alt_probability the query uses groups alt_query_rows;
    with config product_alt_probability every product of the group uses its row + groups product_alt_offset."""
    det = bool(config.get("deterministic", True) if deterministic is None else deterministic)
    seed_everything(seed, warn_only=bool(config.get("deterministic_warn_only", False)), deterministic=det)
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
    layer_decay = float(config.get("layer_decay", 1.0))
    keep_checkpoints = int(config.get("keep_checkpoints", 2))
    save_final_optimizer = bool(config.get("save_final_optimizer", True))
    if not save_final_optimizer and not config.get("weights_only_dtype"):
        raise ValueError("save_final_optimizer=False requires weights_only_dtype")
    optimizer = torch.optim.AdamW(build_optimizer_groups(model, config["learning_rate"], config["weight_decay"], layer_decay=layer_decay), lr=config["learning_rate"])
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, schedule(total_steps, config["warmup_fraction"]))
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda" and not native_bf16())
    identity = digest_object({"kind": "cross_encoder", "binding": binding, "config": config, "layout": layout, "seed": seed, "queries": n})
    step, history, seconds, overflow_retries = 0, [], 0.0, 0
    weights_only_path = Path(output) / "weights_only.pt"
    if not save_final_optimizer and weights_only_path.exists():
        w_state = load_weights_only(weights_only_path, model)
        if w_state.get("binding") != identity or int(w_state.get("step", -1)) != total_steps:
            raise ValueError("Final weights_only checkpoint binding or step mismatch on resume")
        w_sha = sha256_file(weights_only_path)
        w_meta = {"file": weights_only_path.name, "sha256": w_sha, "bytes": weights_only_path.stat().st_size,
                  "dtype": w_state.get("dtype", config["weights_only_dtype"]), "step": int(total_steps)}
        return model, {"complete": True, "completed_steps": total_steps, "target_steps": total_steps, "checkpoint_sha256": w_sha,
                       "final_checkpoint_weights_only": True, "weights_only": w_meta, "resumed_from_weights_only": True,
                       "loss_history": list(w_state.get("loss_history", [])), "microbatch_queries": micro, "queries_per_update": per_update,
                       "group_size": 1 + config["negatives"], "deterministic": det,
                       "amp_overflow_retries": int(w_state.get("amp_overflow_retries", 0)),
                       "training_seconds": float(w_state.get("training_seconds", 0.0)),
                       "pairs_per_second": w_state.get("pairs_per_second")}
    if (Path(output) / "current.json").exists():
        state = checkpoint_read(output, identity)
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        scaler.load_state_dict(state["scaler"])
        step, history, micro, seconds = state["step"], state["history"], state["actual_microbatch"], state["seconds"]
        overflow_retries = state.get("overflow_retries", 0)
        restore_rng(state["rng"])
    if on_step_debug is not None:
        on_step_debug("init", step, optimizer, scheduler, model)

    def save():
        return checkpoint_write(output, {"binding": identity, "step": step, "model": model.state_dict(), "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
                                         "scaler": scaler.state_dict(), "rng": capture_rng(), "history": history, "actual_microbatch": micro, "seconds": seconds,
                                         "overflow_retries": overflow_retries}, keep=keep_checkpoints)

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
        if config.get("sort_update_queries") and len(rows) > micro:
            # Grouping similar-length queries into the same microbatch trims padding waste without changing the mean loss.
            q_order = np.argsort(-(np.asarray(tokens["query_lengths"][queries]) + np.asarray(tokens["product_lengths"][products]).max(axis=1)), kind="stable")
            rows, queries, products = rows[q_order], queries[q_order], products[q_order]
        before = capture_rng()
        pin = device.type == "cuda"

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
                                             np.repeat(queries[block], group_size), products[block].reshape(-1), layout, sep_id, device, pad_id=pad_id, double_sep=double_sep, pin=pin)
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

        if on_step_debug is not None:
            on_step_debug("update", update + 1, optimizer, scheduler, model)
        total, retried = apply_update(compute, optimizer, scaler, model)
        overflow_retries += retried
        scheduler.step()
        step = update + 1
        history.append(total)
        seconds += time.perf_counter() - begin
        if (step < total_steps or save_final_optimizer) and (
            step % updates_per_epoch == 0 or (step % 100 == 0 if every is None else time.time() - last_save >= every)
        ):
            save()
            last_save = time.time()
        if progress is not None:
            progress(step, total_steps, total, step * per_update * group_size / seconds if seconds else None)
    receipt = {"complete": step == total_steps, "completed_steps": step, "target_steps": total_steps,
               "loss_history": history, "microbatch_queries": micro, "queries_per_update": per_update, "group_size": group_size,
               "deterministic": det,
               "amp_overflow_retries": overflow_retries, "training_seconds": round(seconds, 1), "pairs_per_second": round(step * per_update * group_size / seconds, 1) if seconds else None}
    if step == total_steps and not save_final_optimizer:
        w_meta = save_weights_only(
            weights_only_path,
            model,
            step,
            identity,
            dtype_name=config["weights_only_dtype"],
            extra={
                "loss_history": list(history),
                "training_seconds": receipt["training_seconds"],
                "pairs_per_second": receipt["pairs_per_second"],
                "amp_overflow_retries": overflow_retries,
            },
        )
        receipt["weights_only"] = w_meta
        receipt["checkpoint_sha256"] = w_meta["sha256"]
        receipt["final_checkpoint_weights_only"] = True
    else:
        pointer = Path(output) / "current.json"
        path = Path(output) / read_json(pointer)["file"] if pointer.exists() and read_json(pointer)["step"] == step else save()
        receipt["checkpoint_sha256"] = sha256_file(path)
        if step == total_steps and config.get("weights_only_dtype"):
            receipt["weights_only"] = save_weights_only(weights_only_path, model, step, identity, dtype_name=config["weights_only_dtype"])
    return model, receipt


def score_candidates(model, tokens, query_rows, candidate_rows, layout, sep_id, output, identity, device, pairs_per_batch=256, shard_queries=256, stop_at=None, progress=None, pad_id=0, double_sep=False, token_budget=None):
    """Score every (query, candidate) pair in resumable shards; returns a float32 [queries, depth] array."""
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    binding = {"identity": identity, "queries": int(len(query_rows)), "depth": int(candidate_rows.shape[1]), "device": device.type, "torch": torch.__version__,
               "transformers": importlib.metadata.version("transformers"), "precision": precision_name(device), "batching": "length_sorted"}
    if pad_id != 0:
        binding["pad_id"] = int(pad_id)
    if double_sep:
        binding["double_sep"] = True
    if token_budget is not None:
        binding["token_budget"] = int(token_budget)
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
    build = lambda q, p: pair_arrays(tokens["query"], tokens["query_lengths"], tokens["product"], tokens["product_lengths"], q, p, layout, sep_id, pad_id=pad_id, double_sep=double_sep)
    q_limit, p_limit, extra_sep = layout["query_tokens"], layout["product_tokens"] - 1, (1 if double_sep else 0)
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
            # Exact capped length, longest-first: tight padding buckets and immediate OOM detection on batch 0.
            pair_length = np.minimum(np.asarray(tokens["query_lengths"][flat_queries]), q_limit) + extra_sep + np.minimum(np.asarray(tokens["product_lengths"][flat_products]) - 1, p_limit)
            scores = np.empty(len(flat_queries), dtype=np.float32)
            pending = dynamic_pair_batches(pair_length, pairs_per_batch, token_budget=token_budget)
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
