from contextlib import nullcontext
import gc
import hashlib
import importlib.metadata
import os
from pathlib import Path
import random
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .artifacts import read_json, seed_everything, write_json
from .batching import length_batches
from .data import sha256_file
from .preparation import digest_object


def precision_context(device):
    if device.type != "cuda":
        return nullcontext()
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    return torch.autocast("cuda", dtype=dtype)


def batch_inputs(tokens, lengths, indices, device, pad_multiple=8):
    indices = np.asarray(indices, dtype=np.int64)
    lengths = np.asarray(lengths[indices], dtype=np.int64)
    width = min(tokens.shape[1], ((int(lengths.max()) + pad_multiple - 1) // pad_multiple) * pad_multiple)
    ids = torch.tensor(np.asarray(tokens[indices, :width]), dtype=torch.long, device=device)
    mask = torch.arange(width, device=device)[None, :] < torch.tensor(lengths, device=device)[:, None]
    return {"input_ids": ids, "attention_mask": mask.long()}


def pooled(model, inputs):
    hidden = model(**inputs).last_hidden_state
    mask = inputs["attention_mask"].unsqueeze(-1).to(hidden.dtype)
    mean = (hidden * mask).sum(1) / mask.sum(1).clamp_min(1)
    return {"mean": F.normalize(mean.float(), dim=-1), "cls": F.normalize(hidden[:, 0].float(), dim=-1)}


def encode_sharded(model, tokens, lengths, output, identity, device, token_budget=8192, max_batch_size=128, shard_rows=2048, stop_at=None):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    binding = {"identity": identity, "rows": len(tokens), "width": tokens.shape[1], "hidden": model.config.hidden_size, "device": device.type, "precision": "float32" if device.type != "cuda" else "bf16" if torch.cuda.is_bf16_supported() else "fp16", "torch": torch.__version__, "transformers": importlib.metadata.version("transformers")}
    if (output / "binding.json").exists():
        if read_json(output / "binding.json") != binding:
            raise ValueError("Embedding cache binding changed; use a fresh output")
    else:
        write_json(output / "binding.json", binding)
    if (output / "manifest.json").exists():
        manifest = read_json(output / "manifest.json")
        for name, digest in manifest["artifact_sha256"].items():
            if sha256_file(output / name) != digest:
                raise ValueError("Embedding cache is damaged")
        return {pool: np.load(output / f"{pool}.npy", mmap_mode="r", allow_pickle=False) for pool in ("mean", "cls")}
    model.eval()
    for start in range(0, len(tokens), shard_rows):
        path = output / f"shard_{start:08d}.npz"
        receipt = output / f"shard_{start:08d}.json"
        if receipt.exists():
            if not path.exists() or sha256_file(path) != read_json(receipt)["sha256"]:
                raise ValueError("Completed embedding shard changed")
            continue
        if stop_at is not None and time.time() >= stop_at:
            raise TimeoutError("Session reserve reached before next embedding shard")
        end = min(len(tokens), start + shard_rows)
        arrays = {pool: np.empty((end - start, model.config.hidden_size), dtype=np.float32) for pool in ("mean", "cls")}
        pending = [indices + start for indices in length_batches(lengths[start:end], token_budget, max_batch_size)]
        started = time.perf_counter()
        with torch.inference_mode():
            while pending:
                indices = pending.pop(0)
                try:
                    with precision_context(device):
                        result = pooled(model, batch_inputs(tokens, lengths, indices, device))
                    for pool, values in result.items():
                        arrays[pool][indices - start] = values.cpu().numpy()
                except torch.cuda.OutOfMemoryError:
                    if len(indices) == 1:
                        raise
                    torch.cuda.empty_cache()
                    middle = len(indices) // 2
                    pending = [indices[:middle], indices[middle:]] + pending
        if not all(np.isfinite(array).all() for array in arrays.values()):
            raise ValueError("Nonfinite embeddings")
        temporary = output / f".shard_{start:08d}.npz"
        np.savez(temporary, **arrays)
        os.replace(temporary, path)
        write_json(receipt, {"sha256": sha256_file(path), "rows": end - start, "seconds": time.perf_counter() - started})
    final = {pool: np.lib.format.open_memmap(output / f"{pool}.npy", mode="w+", dtype=np.float32, shape=(len(tokens), model.config.hidden_size)) for pool in ("mean", "cls")}
    for start in range(0, len(tokens), shard_rows):
        with np.load(output / f"shard_{start:08d}.npz", allow_pickle=False) as shard:
            for pool in final:
                final[pool][start:start + len(shard[pool])] = shard[pool]
    for array in final.values():
        array.flush()
    files = {f"{pool}.npy": sha256_file(output / f"{pool}.npy") for pool in final}
    write_json(output / "manifest.json", {"complete": True, "binding": binding, "artifact_sha256": files})
    return final


class Projection(nn.Module):
    def __init__(self, dimension):
        super().__init__()
        self.query = nn.Linear(dimension, dimension, bias=False)
        self.product = nn.Linear(dimension, dimension, bias=False)
        with torch.no_grad():
            self.query.weight.copy_(torch.eye(dimension))
            self.product.weight.copy_(torch.eye(dimension))

    def forward(self, queries, products):
        return F.normalize(self.query(queries), dim=-1), F.normalize(self.product(products), dim=-1)


def retrieval_loss(queries, products, targets, temperature):
    if temperature <= 0:
        raise ValueError("Temperature must be positive")
    return F.cross_entropy(queries.float() @ products.float().T / temperature, targets)


def checkpoint_write(folder, payload):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    name = f"state_{payload['step']:08d}_{time.time_ns()}.pt"
    target = folder / name
    temporary = folder / ("." + name)
    torch.save(payload, temporary)
    os.replace(temporary, target)
    write_json(folder / "current.json", {"file": name, "sha256": sha256_file(target), "step": payload["step"]})
    files = sorted(folder.glob("state_*.pt"), key=lambda p: p.stat().st_mtime_ns)
    for old in files[:-2]:
        old.unlink()
    return target


def checkpoint_read(folder, binding):
    folder = Path(folder)
    pointer = read_json(folder / "current.json")
    path = folder / pointer["file"]
    if path.parent != folder or sha256_file(path) != pointer["sha256"]:
        raise ValueError("Training checkpoint checksum mismatch")
    state = torch.load(path, map_location="cpu", weights_only=False)
    if state["binding"] != binding:
        raise ValueError("Training inputs/config changed on resume")
    return state


def capture_rng():
    return {"python": random.getstate(), "numpy": np.random.get_state(), "torch": torch.get_rng_state(), "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None}


def restore_rng(state):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"].cpu())
    if state["cuda"] is not None:
        torch.cuda.set_rng_state_all([value.cpu() for value in state["cuda"]])


def train_projection(query_features, product_features, pairs, config, output, device, seed=42, stop_after=None, stop_at=None):
    binding = digest_object({"kind": "projection", "config": config, "seed": seed, "pairs": hashlib.sha256(np.ascontiguousarray(pairs).view(np.uint8)).hexdigest(), "query_features": hashlib.sha256(np.ascontiguousarray(query_features).view(np.uint8)).hexdigest(), "product_features": hashlib.sha256(np.ascontiguousarray(product_features).view(np.uint8)).hexdigest()})
    seed_everything(seed)
    model = Projection(query_features.shape[1]).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config["learning_rate"], weight_decay=0.01)
    steps = config["steps"]
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: max(0.0, 1 - step / max(steps, 1)))
    step = 0
    history = []
    if (Path(output) / "current.json").exists():
        state = checkpoint_read(output, binding)
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        step, history = state["step"], state["history"]
        restore_rng(state["rng"])
    batch_size = min(config["batch_size"], len(pairs))
    for update in range(step, steps):
        if (stop_after is not None and update >= stop_after) or (stop_at is not None and time.time() >= stop_at):
            break
        chosen = np.random.choice(len(pairs), size=batch_size, replace=False)
        batch = pairs[chosen]
        candidates, target = np.unique(batch[:, 1:3].ravel(), return_inverse=True)
        targets = torch.tensor(target.reshape(-1, 2)[:, 0], dtype=torch.long, device=device)
        q = torch.tensor(np.asarray(query_features[batch[:, 0]]), device=device)
        d = torch.tensor(np.asarray(product_features[candidates]), device=device)
        model.train()
        queries, products = model(q, d)
        loss = retrieval_loss(queries, products, targets, config["temperature"])
        if not torch.isfinite(loss):
            raise ValueError("Nonfinite projection loss")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()
        step = update + 1
        history.append(float(loss.detach()))
        if step % 100 == 0:
            checkpoint_write(output, {"binding": binding, "step": step, "model": model.state_dict(), "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(), "rng": capture_rng(), "history": history})
    checkpoint_write(output, {"binding": binding, "step": step, "model": model.state_dict(), "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(), "rng": capture_rng(), "history": history})
    return model, {"completed_steps": step, "target_steps": steps, "complete": step == steps, "loss_history": history, "binding": binding}


def finetune_encoder(model, query_tokens, query_lengths, product_tokens, product_lengths, pairs, config, output, device, binding, seed=42, stop_after=None, stop_at=None):
    seed_everything(seed)
    for parameter in model.parameters():
        parameter.requires_grad = False
    for layer in model.encoder.layer[-config["unfreeze_last_layers"]:]:
        for parameter in layer.parameters():
            parameter.requires_grad = True
    model.to(device)
    optimizer = torch.optim.AdamW([parameter for parameter in model.parameters() if parameter.requires_grad], lr=config["learning_rate"], weight_decay=0.01)
    micro = config["microbatch"]
    accumulation = config["accumulation"]
    effective_batch = micro * accumulation
    updates_per_epoch = (len(pairs) + effective_batch - 1) // effective_batch
    total_steps = updates_per_epoch * config["epochs"]
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: min((step + 1) / max(1, int(total_steps * 0.1)), max(0, (total_steps - step) / max(1, total_steps - int(total_steps * 0.1)))))
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda" and not torch.cuda.is_bf16_supported())
    identity = digest_object({"kind": "bert_finetune", "binding": binding, "config": config, "seed": seed})
    step = 0
    history = []
    if (Path(output) / "current.json").exists():
        state = checkpoint_read(output, identity)
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        scaler.load_state_dict(state["scaler"])
        step, history = state["step"], state["history"]
        micro = state.get("actual_microbatch", micro)
        restore_rng(state["rng"])
    for update in range(step, total_steps):
        if (stop_after is not None and update >= stop_after) or (stop_at is not None and time.time() >= stop_at):
            break
        epoch = update // updates_per_epoch
        cursor = update % updates_per_epoch
        order = np.random.default_rng(seed + epoch).permutation(len(pairs))
        update_rows = order[cursor * effective_batch:(cursor + 1) * effective_batch]
        total_rows = len(update_rows)
        before_update_rng = capture_rng()
        while True:
            optimizer.zero_grad(set_to_none=True)
            model.train()
            total_loss = 0.0
            try:
                for start in range(0, total_rows, micro):
                    group = update_rows[start:start + micro]
                    batch = pairs[group]
                    candidates, target = np.unique(batch[:, 1:3].ravel(), return_inverse=True)
                    targets = torch.tensor(target.reshape(-1, 2)[:, 0], device=device, dtype=torch.long)
                    q_inputs = batch_inputs(query_tokens, query_lengths, batch[:, 0], device)
                    d_inputs = batch_inputs(product_tokens, product_lengths, candidates, device)
                    with precision_context(device):
                        q = pooled(model, q_inputs)["mean"]
                        d = pooled(model, d_inputs)["mean"]
                        loss = retrieval_loss(q, d, targets, config["temperature"]) * len(group) / total_rows
                    if not torch.isfinite(loss):
                        raise ValueError("Nonfinite encoder loss")
                    scaler.scale(loss).backward()
                    total_loss += float(loss.detach())
                break
            except torch.cuda.OutOfMemoryError:
                if micro == 1:
                    raise
                micro = max(1, micro // 2)
                optimizer.zero_grad(set_to_none=True)
                q = d = loss = q_inputs = d_inputs = None
                gc.collect()
                torch.cuda.empty_cache()
                restore_rng(before_update_rng)
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
        old_scale = scaler.get_scale()
        scaler.step(optimizer)
        scaler.update()
        if scaler.get_scale() < old_scale:
            raise RuntimeError("AMP overflow; checkpoint retained before this optimizer update")
        scheduler.step()
        step = update + 1
        history.append(total_loss)
        if step % 100 == 0 or step % updates_per_epoch == 0:
            checkpoint_write(output, {"binding": identity, "step": step, "model": model.state_dict(), "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(), "scaler": scaler.state_dict(), "rng": capture_rng(), "history": history, "actual_microbatch": micro})
    pointer_path = Path(output) / "current.json"
    if pointer_path.exists() and read_json(pointer_path)["step"] == step:
        path = Path(output) / read_json(pointer_path)["file"]
    else:
        path = checkpoint_write(output, {"binding": identity, "step": step, "model": model.state_dict(), "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(), "scaler": scaler.state_dict(), "rng": capture_rng(), "history": history, "actual_microbatch": micro})
    return model, {"complete": step == total_steps, "completed_steps": step, "target_steps": total_steps, "checkpoint_sha256": sha256_file(path), "loss_history": history, "microbatch": micro, "accumulation": (effective_batch + micro - 1) // micro, "effective_optimizer_batch": effective_batch, "loss_candidate_scope": "each microbatch's deduplicated positives plus one BM25 hard negative per query; OOM fallback changes this scope and is recorded"}
