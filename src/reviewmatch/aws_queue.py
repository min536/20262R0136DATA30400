import argparse
from contextlib import contextmanager
import json
import os
from pathlib import Path
import re
import shutil
import time

import numpy as np
import torch

from .artifacts import environment_snapshot, read_json, seed_everything, source_fingerprint, write_json
from .batching import block_topk, reciprocal_rank_fusion
from .data import sha256_file
from .metrics import evaluate_retrieval
from .neural import encode_sharded, finetune_encoder, train_projection
from .predictions import write_predictions
from .preparation import digest_object
from .token_cache import validate_model, verify_tokens


@contextmanager
def exclusive_queue(path):
    import fcntl
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+") as stream:
        try:
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError("Another worker owns this experiment queue") from None
        try:
            yield
        finally:
            fcntl.flock(stream, fcntl.LOCK_UN)


def preparation_binding(path):
    path = Path(path)
    manifest = read_json(path / "preparation_manifest.json")
    if not manifest.get("complete"):
        raise ValueError("CPU preparation is incomplete")
    for name, expected in manifest["artifact_sha256"].items():
        if sha256_file(path / name) != expected:
            raise ValueError("CPU preparation artifact changed")
    return manifest


def link_feature_cache(source, destination):
    source, destination = Path(source), Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    manifest = read_json(source / "manifest.json")
    for name in [*manifest["artifact_sha256"], "manifest.json", "binding.json"]:
        target = destination / name
        if target.exists():
            if sha256_file(target) != sha256_file(source / name):
                raise ValueError("Shared embedding reference changed")
            continue
        try:
            os.link(source / name, target)
        except OSError:
            shutil.copyfile(source / name, target)


def queue_schedule(plan, include_optional=False):
    from .token_cache import MODEL_ID, REVISION
    if plan.get("model_id") != MODEL_ID or plan.get("revision") != REVISION:
        raise ValueError("Plan must use the reviewed immutable model revision")
    if not 0 < plan["reserve_seconds"] < plan["max_session_seconds"]:
        raise ValueError("Session requires a positive reserve smaller than its budget")
    identifiers = []
    for section in ("dense_variants", "projection_trials", "finetune_trials"):
        for trial in plan[section]:
            if not re.fullmatch(r"[a-z][a-z0-9_]*", trial["id"]):
                raise ValueError("Experiment IDs must be safe directory names")
            identifiers.append(trial["id"])
    if len(set(identifiers)) != len(identifiers):
        raise ValueError("Experiment IDs must be unique")
    for trial in plan["finetune_trials"]:
        if trial["hard_negatives"] != 1 or min(trial["microbatch"], trial["accumulation"], trial["epochs"], trial["learning_rate"], trial["temperature"], trial["unfreeze_last_layers"]) <= 0:
            raise ValueError("Invalid encoder training configuration")
    steps = []
    for variant in plan["dense_variants"]:
        if include_optional or variant["tier"] == "core":
            steps.append({"id": "encode_" + variant["id"], "type": "encoding", "variant": variant["id"], "poolings_per_forward": ["mean", "cls"]})
    steps.extend({"id": trial["id"], "type": "cached_projection", "variant": "balanced128"} for trial in plan["projection_trials"])
    steps.extend({"id": trial["id"], "type": "encoder_finetuning", "variant": "balanced128"} for trial in plan["finetune_trials"] if include_optional or trial["tier"] == "core")
    return steps


def evaluate_features(query_features, product_features, prep, output, label, feature_query_ids=None):
    prep, output = Path(prep), Path(output)
    output.mkdir(parents=True, exist_ok=True)
    query_ids = read_json(prep / "query_ids.json")
    catalog_ids = read_json(prep / "catalog_ids.json")
    if catalog_ids != sorted(catalog_ids):
        raise ValueError("Exact dense tie ordering requires sorted official catalog IDs")
    pairs = np.load(prep / "train_pairs.npy", allow_pickle=False)
    split = read_json(prep / "split.json")
    query_positions = {value: i for i, value in enumerate(query_ids)}
    validation_ids = split["validation_query_ids"]
    validation_positions = np.asarray([query_positions[qid] for qid in validation_ids])
    feature_positions = {qid: i for i, qid in enumerate(feature_query_ids if feature_query_ids is not None else query_ids)}
    feature_validation_positions = np.asarray([feature_positions[qid] for qid in validation_ids])
    label_map = read_json(prep / "validation_gold.json")
    gold = [label_map[qid] for qid in validation_ids]
    rows = block_topk(query_features[feature_validation_positions], product_features, k=min(100, len(catalog_ids)), query_batch=64)
    predictions = [[catalog_ids[i] for i in row[:10]] for row in rows]
    metrics = evaluate_retrieval(predictions, gold)
    np.save(output / "validation_top100.npy", rows, allow_pickle=False)
    write_json(output / "validation_metrics.json", {"label": label, "role": "reused_selection_dev", "metrics": metrics})
    write_predictions(output / "validation_predictions.csv", validation_ids, predictions, catalog_ids)
    bm25 = np.load(prep / "bm25_top100.npy", mmap_mode="r", allow_pickle=False)[validation_positions]
    fusions = []
    for weight in (0.25, 0.5, 0.75):
        fused = reciprocal_rank_fusion(bm25, rows, weight)
        fusions.append({"bm25_weight": weight, "metrics": evaluate_retrieval([[catalog_ids[i] for i in row] for row in fused], gold)})
    write_json(output / "fusion_trials.json", {"trials": fusions, "role": "reused_selection_dev"})
    return metrics


def project_all(model, queries, products, device):
    result = []
    model.eval()
    with torch.inference_mode():
        for values, layer in ((queries, model.query), (products, model.product)):
            output = np.empty(values.shape, dtype=np.float32)
            for start in range(0, len(values), 1024):
                tensor = torch.tensor(np.asarray(values[start:start + 1024]), device=device)
                output[start:start + len(tensor)] = torch.nn.functional.normalize(layer(tensor), dim=-1).cpu().numpy()
            result.append(output)
    return result


def commit_job(folder, config, metrics):
    folder = Path(folder)
    files = {path.relative_to(folder).as_posix(): sha256_file(path) for path in folder.rglob("*") if path.is_file() and path.name != "complete.json" and not path.name.startswith(".")}
    gpu = None
    if torch.cuda.is_available():
        gpu = {"device": torch.cuda.get_device_name(), "torch_cuda_build": torch.version.cuda, "session_lifetime_peak_allocated_bytes_so_far": torch.cuda.max_memory_allocated(), "session_lifetime_peak_reserved_bytes_so_far": torch.cuda.max_memory_reserved()}
    write_json(folder / "complete.json", {"complete": True, "config": config, "metrics": metrics, "artifact_sha256": files, "gpu_observation": gpu})


def completed_job(folder, config):
    folder = Path(folder)
    if not (folder / "complete.json").exists():
        return False
    manifest = read_json(folder / "complete.json")
    if manifest["config"] != config:
        raise ValueError("Completed experiment config changed")
    for name, expected in manifest["artifact_sha256"].items():
        if sha256_file(folder / name) != expected:
            raise ValueError("Completed experiment artifact changed")
    return True


def run(args):
    from transformers import AutoModel
    if not torch.cuda.is_available():
        raise RuntimeError("The full experiment queue requires CUDA on the course AWS; CPU checks use synthetic tests")
    plan = read_json(args.plan)
    queue_schedule(plan, args.include_optional)
    prep, tokens, output = Path(args.prepared), Path(args.tokens), Path(args.output)
    prepped = preparation_binding(prep)
    token_manifest = verify_tokens(tokens)
    model_provenance = validate_model(args.model_dir)
    if token_manifest["dataset"] != prepped["data"] or token_manifest["query_ids"] != read_json(prep / "query_ids.json") or token_manifest["catalog_ids"] != read_json(prep / "catalog_ids.json"):
        raise ValueError("Token and CPU-preparation data/order do not match")
    if model_provenance["files"] != token_manifest["model"]["files"]:
        raise ValueError("Model/tokenizer provenance changed")
    binding = {"plan": plan, "preparation": digest_object(prepped), "tokens": token_manifest["cache_identity"], "model": model_provenance, "source": source_fingerprint(), "optional": args.include_optional}
    output.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda")
    with exclusive_queue(output / "queue.lock"):
        if (output / "session.json").exists():
            session = read_json(output / "session.json")
            if session["binding"] != binding:
                raise ValueError("Queue source/config/input binding changed")
            if args.new_session:
                write_json(output / "session_history" / f"session_{int(session['started'])}.json", session)
                session = {"binding": binding, "started": time.time(), "deadline": time.time() + plan["max_session_seconds"], "environment": environment_snapshot(), "device": torch.cuda.get_device_name(), "completed_jobs": [], "previous_session_started": session["started"]}
                write_json(output / "session.json", session)
        else:
            session = {"binding": binding, "started": time.time(), "deadline": time.time() + plan["max_session_seconds"], "environment": environment_snapshot(), "device": torch.cuda.get_device_name(), "completed_jobs": []}
            write_json(output / "session.json", session)
        stop_at = session["deadline"] - plan["reserve_seconds"]
        seed_everything(plan["seed"])
        model = AutoModel.from_pretrained(str(args.model_dir), local_files_only=True, trust_remote_code=False, add_pooling_layer=False).to(device)
        pairs = np.load(prep / "train_pairs.npy", allow_pickle=False)
        inference = plan["inference"]
        frozen = {}
        for variant in plan["dense_variants"]:
            if variant["tier"] != "core" and not args.include_optional:
                continue
            features = {}
            for group in ("catalog", "queries"):
                matrix = np.load(tokens / variant["id"] / f"{group}.npy", mmap_mode="r", allow_pickle=False)
                lengths = np.load(tokens / variant["id"] / f"{group}_lengths.npy", mmap_mode="r", allow_pickle=False)
                identity = digest_object({"tokens_sha256": token_manifest["artifact_sha256"][f"{variant['id']}/{group}.npy"], "lengths_sha256": token_manifest["artifact_sha256"][f"{variant['id']}/{group}_lengths.npy"], "model": model_provenance["files"], "group": group})
                shared = output / "shared_features" / identity
                features[group] = encode_sharded(model, matrix, lengths, shared, identity, device, inference["token_budget"], inference["max_batch_size"], inference["shard_rows"], stop_at)
                link_feature_cache(shared, output / "features" / variant["id"] / group)
            frozen[variant["id"]] = features
            for pool in ("mean", "cls"):
                target = output / "results" / (variant["id"] + "_" + pool)
                config = {"variant": variant, "pool": pool}
                if not completed_job(target, config):
                    if (target / "validation_predictions.csv").exists():
                        (target / "validation_predictions.csv").unlink()
                    metrics = evaluate_features(features["queries"][pool], features["catalog"][pool], prep, target, variant["id"] + "_" + pool)
                    commit_job(target, config, metrics)
        features = frozen["balanced128"]
        for trial in plan["projection_trials"]:
            folder = output / "results" / trial["id"]
            if completed_job(folder, trial):
                continue
            head, receipt = train_projection(features["queries"]["mean"], features["catalog"]["mean"], pairs, trial, folder / "checkpoint", device, plan["seed"], stop_at=stop_at)
            write_json(folder / "training.json", receipt)
            if not receipt["complete"]:
                raise TimeoutError("Projection paused with checkpoint at session reserve")
            queries, products = project_all(head, features["queries"]["mean"], features["catalog"]["mean"], device)
            np.save(folder / "queries.npy", queries, allow_pickle=False)
            np.save(folder / "catalog.npy", products, allow_pickle=False)
            if (folder / "validation_predictions.csv").exists():
                (folder / "validation_predictions.csv").unlink()
            metrics = evaluate_features(queries, products, prep, folder, trial["id"])
            commit_job(folder, trial, metrics)
            del head, queries, products
        del model
        torch.cuda.empty_cache()
        for trial in plan["finetune_trials"]:
            if trial["tier"] != "core" and not args.include_optional:
                continue
            folder = output / "results" / trial["id"]
            if completed_job(folder, trial):
                continue
            seed_everything(plan["seed"])
            model = AutoModel.from_pretrained(str(args.model_dir), local_files_only=True, trust_remote_code=False, add_pooling_layer=False)
            matrix = {group: np.load(tokens / "balanced128" / f"{group}.npy", mmap_mode="r", allow_pickle=False) for group in ("catalog", "queries")}
            lengths = {group: np.load(tokens / "balanced128" / f"{group}_lengths.npy", mmap_mode="r", allow_pickle=False) for group in ("catalog", "queries")}
            model, receipt = finetune_encoder(model, matrix["queries"], lengths["queries"], matrix["catalog"], lengths["catalog"], pairs, trial, folder / "checkpoint", device, binding, plan["seed"], stop_at=stop_at)
            write_json(folder / "training.json", receipt)
            if not receipt["complete"]:
                raise TimeoutError("Encoder training paused with checkpoint at session reserve")
            adapted = {}
            all_query_ids = token_manifest["query_ids"]
            validation_ids = set(read_json(prep / "split.json")["validation_query_ids"])
            active = np.asarray([i for i, qid in enumerate(all_query_ids) if qid in validation_ids or qid.startswith("TE")])
            active_ids = [all_query_ids[i] for i in active]
            for group in ("catalog", "queries"):
                identity = digest_object({"checkpoint": receipt["checkpoint_sha256"], "token_cache": token_manifest["cache_identity"], "group": group})
                input_tokens = matrix[group][active] if group == "queries" else matrix[group]
                input_lengths = lengths[group][active] if group == "queries" else lengths[group]
                adapted[group] = encode_sharded(model, input_tokens, input_lengths, folder / "features" / group, identity, device, inference["token_budget"], inference["max_batch_size"], inference["shard_rows"], stop_at)
            write_json(folder / "features" / "queries" / "query_ids.json", active_ids)
            if (folder / "validation_predictions.csv").exists():
                (folder / "validation_predictions.csv").unlink()
            metrics = evaluate_features(adapted["queries"]["mean"], adapted["catalog"]["mean"], prep, folder, trial["id"], active_ids)
            commit_job(folder, trial, metrics)
            del model
            torch.cuda.empty_cache()
        write_json(output / "queue_complete.json", {"complete": True, "gpu_executed": True, "session_seconds": time.time() - session["started"], "schedule": queue_schedule(plan, args.include_optional)})
        print("Queue complete; stop the assigned notebook after saving and transferring results", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--plan", type=Path, default=Path("configs/aws_experiments.json"))
    parser.add_argument("--prepared", type=Path)
    parser.add_argument("--tokens", type=Path)
    parser.add_argument("--model-dir", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--include-optional", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--new-session", action="store_true")
    args = parser.parse_args()
    if args.dry_run:
        plan = read_json(args.plan)
        print(json.dumps({"schedule": queue_schedule(plan, args.include_optional), "max_session_seconds": plan["max_session_seconds"], "reserve_seconds": plan["reserve_seconds"], "gpu_executed": False}, indent=2))
        return
    if any(getattr(args, key) is None for key in ("prepared", "tokens", "model_dir", "output")):
        parser.error("--prepared, --tokens, --model-dir and --output are required for execution")
    try:
        run(args)
    except TimeoutError as error:
        print(str(error), flush=True)
        raise SystemExit(75)


if __name__ == "__main__":
    main()
