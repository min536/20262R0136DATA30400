"""Cross-encoder queue for the course AWS GPU: verify inputs, train, score DEV then test; resumable across sessions."""

import argparse
import json
from pathlib import Path
import re
import time

import numpy as np
import torch

from .artifacts import environment_snapshot, read_json, seed_everything, source_fingerprint, write_json
from .aws_queue import commit_job, completed_job, exclusive_queue, preparation_binding
from .data import sha256_file
from .cross_encoder import CrossEncoder, load_encoder, score_candidates, train_cross_encoder
from .neural import load_weights_only
from .preparation import digest_object
from .token_cache import REVIEWED, tokenizer_files_for, validate_model, verify_tokens


ARRAYS = ("train_query_rows", "train_gold_rows", "train_negative_pool", "dev_query_rows", "dev_candidate_rows", "dev_gold_rows", "test_query_rows", "test_candidate_rows")


def validate_plan(plan, include_optional=False):
    if plan.get("model_id") not in REVIEWED or plan.get("revision") != REVIEWED[plan["model_id"]]:
        raise ValueError("Plan must use the reviewed immutable model revision")
    if not 0 < plan["reserve_seconds"] < plan["max_session_seconds"]:
        raise ValueError("Session requires a positive reserve smaller than its budget")
    ids = [trial["id"] for trial in plan["trials"]]
    if len(set(ids)) != len(ids) or not all(re.fullmatch(r"[a-z][a-z0-9_]*", i) for i in ids):
        raise ValueError("Trial IDs must be unique safe directory names")
    for trial in plan["trials"]:
        if min(trial["learning_rate"], trial["epochs"], trial["negatives"], trial["queries_per_update"], trial["microbatch_queries"]) <= 0:
            raise ValueError("Invalid cross-encoder training configuration")
        if trial["microbatch_queries"] > trial["queries_per_update"] or trial.get("checkpoint_seconds", 1) <= 0:
            raise ValueError("Microbatch must fit in one update and checkpoint interval must be positive")
        if not 0 < trial.get("layer_decay", 1.0) <= 1.0:
            raise ValueError("layer_decay must be in (0, 1]")
        if trial.get("keep_checkpoints", 2) < 1:
            raise ValueError("keep_checkpoints must be at least 1")
        if trial.get("save_final_optimizer") is False and not trial.get("weights_only_dtype"):
            raise ValueError("save_final_optimizer=False requires weights_only_dtype")
        if trial.get("continue_from"):
            if trial.get("init_checkpoint"):
                raise ValueError("Trial cannot specify both init_checkpoint and continue_from")
            spec = trial["continue_from"]
            if not all(k in spec for k in ("glob", "sha256", "step")):
                raise ValueError("continue_from requires glob, sha256, and step")
            if bool(spec.get("fallback_glob")) != bool(spec.get("fallback_sha256")):
                raise ValueError("continue_from fallback requires both fallback_glob and fallback_sha256")
    layout = plan["input"]
    extra_sep = 1 if layout.get("double_sep") else 0
    if layout["query_tokens"] + layout["product_tokens"] - 1 + extra_sep != layout["max_pair_tokens"]:
        raise ValueError("Pair length must equal query plus product tokens minus the dropped [CLS] (plus extra [SEP] when double_sep=True)")
    return [trial for trial in plan["trials"] if include_optional or trial["tier"] == "core"]


def candidate_metrics(scores, candidate_rows, gold_rows):
    """Order the candidates by cross-encoder score (ties keep candidate order) and count gold hits."""
    order = np.lexsort((np.broadcast_to(np.arange(scores.shape[1]), scores.shape), -scores), axis=1)
    ranked = np.take_along_axis(candidate_rows, order, axis=1)
    match = ranked == gold_rows[:, None]
    ranks = np.where(match.any(axis=1), match.argmax(axis=1) + 1, scores.shape[1] + 1)
    pool = candidate_rows == gold_rows[:, None]
    pool_ranks = np.where(pool.any(axis=1), pool.argmax(axis=1) + 1, scores.shape[1] + 1)
    summary = {"n_queries": int(len(ranks))}
    cutoffs = [k for k in (1, 5, 10, 20) if k < scores.shape[1]] + [scores.shape[1]]  # a missing gold (depth + 1) never counts
    for name, values in (("cross_encoder", ranks), ("candidate_order", pool_ranks)):
        summary[name] = {f"hits_at_{k}": int((values <= k).sum()) for k in cutoffs}
        summary[name]["mrr_at_10"] = float(np.where(values <= 10, 1.0 / values, 0.0).mean())
    return summary, ranks


class Status:
    """Small JSON heartbeat (stage, progress, throughput, ETA) that can be read through the Jupyter contents API."""

    def __init__(self, path, every=15.0):
        self.path, self.every, self.last, self.state = Path(path), every, 0.0, {}

    def __call__(self, force=False, **fields):
        self.state.update(fields, updated_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
        if force or time.time() - self.last >= self.every:
            write_json(self.path, self.state)
            self.last = time.time()


def query_supplement(tokens_dir, layout, token_manifest, key="query_variant"):
    """A query (or, with key product_variant, catalog) variant stored beside the cache with its own supplement.json; None when the
    plan uses the base variant."""
    name = layout.get(key, layout["variant"])
    if name == layout["variant"]:
        return None
    supplement = read_json(tokens_dir / name / "supplement.json")
    if supplement["base_cache_identity"] != token_manifest["cache_identity"] or supplement["base_variant"] != layout["variant"] or supplement["variant"] != name:
        raise ValueError("Query window supplement belongs to a different token cache")
    for file, digest in supplement["files"].items():
        if sha256_file(tokens_dir / name / file) != digest:
            raise ValueError("Query window supplement checksum mismatch")
    return supplement


def load_initial_model(model, spec, root):
    """Weights of an earlier finished training run (score-only trial): full checkpoint or weights-only file matching SHA-256."""
    if root is None:
        raise ValueError("A score-only trial needs --checkpoint-root")
    found = [path for path in sorted(Path(root).glob(spec["glob"])) if path.is_file() and sha256_file(path) == spec["sha256"]]
    if not found:
        raise FileNotFoundError(f"No checkpoint {spec['sha256'][:12]} under {root}")
    state = load_weights_only(found[0], model)
    if state["step"] != spec["step"]:
        raise ValueError("Initial checkpoint is not the planned training step")
    return {"complete": True, "score_only": True, "init_checkpoint": {"file": found[0].name, "sha256": spec["sha256"], "step": state["step"]},
            "checkpoint_sha256": spec["sha256"], "completed_steps": 0, "pairs_per_second": None}


def resolve_continue_checkpoint(spec, root):
    """Locate and SHA-verify a parent checkpoint for weight-only continuation (fp32 full state preferred, bf16 weights_only fallback)."""
    if root is None:
        raise ValueError("A continue_from trial needs --checkpoint-root")
    root_path = Path(root)
    primary = [path for path in sorted(root_path.glob(spec["glob"])) if path.is_file() and sha256_file(path) == spec["sha256"]]
    if primary:
        return {"path": primary[0], "file": primary[0].name, "sha256": spec["sha256"], "step": int(spec["step"]), "weights_only_fallback": False}
    if spec.get("fallback_glob") and spec.get("fallback_sha256"):
        fallback = [path for path in sorted(root_path.glob(spec["fallback_glob"])) if path.is_file() and sha256_file(path) == spec["fallback_sha256"]]
        if fallback:
            return {"path": fallback[0], "file": fallback[0].name, "sha256": spec["fallback_sha256"], "step": int(spec["step"]), "weights_only_fallback": True}
    raise FileNotFoundError(f"No continue_from checkpoint {spec['sha256'][:12]} under {root}")


def load_continue_model(model, resolved):
    """Load ONLY model weights from resolved parent checkpoint (never optimizer/scheduler/scaler/RNG state)."""
    state = load_weights_only(resolved["path"], model)
    if int(state.get("step", -1)) != resolved["step"]:
        raise ValueError("Continue checkpoint step does not match plan")
    return {"file": resolved["file"], "sha256": resolved["sha256"], "step": int(state["step"]),
            "weights_only_fallback": bool(resolved["weights_only_fallback"])}


def query_subset(folder, query_rows, query_lengths, empty_length):
    """Rows of the split whose query window has tokens; saved (with SHA-256) beside the scores so fusion can put them back."""
    index = np.flatnonzero(np.asarray(query_lengths[query_rows]) > empty_length).astype(np.int64)
    folder.mkdir(parents=True, exist_ok=True)
    if (folder / "query_index.npy").exists():
        if not np.array_equal(np.load(folder / "query_index.npy", allow_pickle=False), index):
            raise ValueError("Saved query subset differs")
    else:
        np.save(folder / "query_index.npy", index, allow_pickle=False)
        write_json(folder / "query_index.json", {"sha256": sha256_file(folder / "query_index.npy"), "queries_total": int(len(query_rows)), "queries_scored": int(len(index)),
                                                 "rule": f"query window length > {empty_length} (more than [CLS] and five [SEP])"})
    return index


def load_inputs(prep, smoke):
    arrays = {name: np.load(prep / f"{name}.npy", allow_pickle=False) for name in ARRAYS}
    if (prep / "train_alt_query_rows.npy").exists():  # masked alternate of each training query (operations/build_masked_inputs.py)
        arrays["train_alt_query_rows"] = np.load(prep / "train_alt_query_rows.npy", allow_pickle=False)
    if smoke:
        arrays = {name: value[:smoke] for name, value in arrays.items()}
    return arrays


def candidate_columns(arrays, columns, depth):
    """Keep candidate columns [start, stop) of DEV and test, so two GPUs can score halves of one candidate list; None keeps all."""
    if columns is None:
        return arrays
    start, stop = columns
    if not 0 <= start < stop <= depth:
        raise ValueError("Candidate columns must be a non-empty slice of the prepared depth")
    return {name: value[:, start:stop] if name in ("dev_candidate_rows", "test_candidate_rows") else value for name, value in arrays.items()}


def run(args):
    from transformers import AutoTokenizer

    if not torch.cuda.is_available() and not args.smoke:
        raise RuntimeError("The cross-encoder queue requires CUDA; use --smoke N for a small CPU check")
    plan = read_json(args.plan)
    trials = validate_plan(plan, args.include_optional)
    prep, tokens_dir, output = Path(args.prepared), Path(args.tokens), Path(args.output)
    prepped = preparation_binding(prep)
    token_manifest = verify_tokens(tokens_dir)
    provenance = validate_model(args.model_dir)
    if prepped["token_cache_identity"] != token_manifest["cache_identity"]:
        raise ValueError("Cross-encoder inputs were prepared for a different token cache")
    if (provenance["model_id"], provenance["revision"]) != (plan["model_id"], plan["revision"]):
        raise ValueError("The staged model is not the plan's model")
    req_tok_files = tokenizer_files_for(provenance["model_id"])
    if any(provenance["files"].get(name) != token_manifest["model"]["files"].get(name) for name in req_tok_files):
        raise ValueError("The model's tokenizer differs from the token cache's")
    if prepped["candidate_depth"] != plan["candidates"]["depth"] or prepped["negative_pool"] < max(t["negatives"] for t in plan["trials"]):
        raise ValueError("Prepared candidates do not match the plan")
    tokenizer = AutoTokenizer.from_pretrained(str(args.model_dir), local_files_only=True, trust_remote_code=False)
    sep_id = tokenizer.sep_token_id if tokenizer.sep_token_id is not None else tokenizer.eos_token_id
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0
    double_sep = bool(plan["input"].get("double_sep", False))
    variant = plan["input"]["variant"]
    supplement = query_supplement(tokens_dir, plan["input"], token_manifest)
    product_supplement = query_supplement(tokens_dir, plan["input"], token_manifest, "product_variant")
    query_variant = plan["input"].get("query_variant", variant)
    product_variant = plan["input"].get("product_variant", variant)
    tokens = {"query": np.load(tokens_dir / query_variant / "queries.npy", mmap_mode="r", allow_pickle=False),
              "query_lengths": np.load(tokens_dir / query_variant / "queries_lengths.npy", mmap_mode="r", allow_pickle=False),
              "product": np.load(tokens_dir / product_variant / "catalog.npy", mmap_mode="r", allow_pickle=False),
              "product_lengths": np.load(tokens_dir / product_variant / "catalog_lengths.npy", mmap_mode="r", allow_pickle=False)}
    arrays = candidate_columns(load_inputs(prep, args.smoke), plan["candidates"].get("columns"), prepped["candidate_depth"])
    binding = {"plan": plan, "preparation": digest_object(prepped), "tokens": token_manifest["cache_identity"], "model": provenance, "source": source_fingerprint(),
               "optional": args.include_optional, "smoke": args.smoke}
    if supplement is not None:
        binding["query_supplement"] = supplement["files"]
    if product_supplement is not None:
        binding["product_supplement"] = product_supplement["files"]
    prep_split_sha = prepped.get("sources", {}).get("split_sha256")
    plan_split_sha = plan["candidates"].get("split_sha256")
    if plan_split_sha and prep_split_sha != plan_split_sha:
        raise ValueError("Prepared split_sha256 does not match plan")
    if prep_split_sha:
        binding["split_sha256"] = prep_split_sha
    continue_resolved = {}
    for trial in trials:
        if trial.get("continue_from"):
            spec = trial["continue_from"]
            if spec.get("split_sha256") and prep_split_sha != spec["split_sha256"]:
                raise ValueError(f"Trial {trial['id']} continue_from split_sha256 does not match prepared split")
            continue_resolved[trial["id"]] = resolve_continue_checkpoint(spec, args.checkpoint_root)
    if continue_resolved:
        binding["continue_from"] = {
            tid: {
                "parent_file": r["file"],
                "parent_sha256": r["sha256"],
                "parent_step": r["step"],
                "weights_only_fallback": r["weights_only_fallback"],
                **({"split_sha256": prep_split_sha} if prep_split_sha else {}),
            }
            for tid, r in continue_resolved.items()
        }
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    output.mkdir(parents=True, exist_ok=True)
    status = Status(output / "status.json")
    status(force=True, stage="starting", device=str(device))
    with exclusive_queue(output / "queue.lock"):
        if (output / "session.json").exists():
            session = read_json(output / "session.json")
            if session["binding"] != binding:
                raise ValueError("Queue source/config/input binding changed")
            if args.new_session:
                write_json(output / "session_history" / f"session_{int(session['started'])}.json", session)
                session = {**session, "started": time.time(), "deadline": time.time() + plan["max_session_seconds"], "previous_session_started": session["started"]}
                write_json(output / "session.json", session)
        else:
            session = {"binding": binding, "started": time.time(), "deadline": time.time() + plan["max_session_seconds"], "environment": environment_snapshot(),
                       "device": torch.cuda.get_device_name() if device.type == "cuda" else "cpu"}
            write_json(output / "session.json", session)
        stop_at = session["deadline"] - plan["reserve_seconds"]
        layout = plan["input"]
        deferred, trained = [], []
        for trial in trials:
            folder = output / "results" / trial["id"]
            if completed_job(folder, trial):
                continue
            det = bool(trial.get("deterministic", plan.get("deterministic", True)))
            seed_everything(plan["seed"], warn_only=bool(trial.get("deterministic_warn_only", plan.get("deterministic_warn_only", False))), deterministic=det)
            encoder = load_encoder(args.model_dir)
            model = CrossEncoder(encoder, trial["dropout"], gradient_checkpointing=bool(trial.get("gradient_checkpointing", False)))
            groups = {"query_rows": arrays["train_query_rows"], "gold_rows": arrays["train_gold_rows"], "negative_pool": arrays["train_negative_pool"],
                      "alt_query_rows": arrays.get("train_alt_query_rows"), "product_alt_offset": prepped.get("product_alt_offset") if product_supplement is not None else None}
            started = time.time()

            def on_update(step, total, loss, pairs_per_second, trial_id=trial["id"]):
                if step == 1 or step % 50 == 0:
                    print(f"{trial_id}: update {step}/{total} loss {loss:.4f} pairs/s {pairs_per_second or 0:.1f}", flush=True)
                rate = (time.time() - started) / max(1, step)
                status(force=step == 1, stage="train", trial=trial_id, step=step, total_steps=total, loss=loss, pairs_per_second=pairs_per_second,
                       train_eta_seconds=round(rate * (total - step)))

            if trial.get("init_checkpoint"):
                receipt = load_initial_model(model, trial["init_checkpoint"], args.checkpoint_root)
                model.to(device)
                print(f"{trial['id']}: score-only, weights from {receipt['init_checkpoint']['file']} (step {receipt['init_checkpoint']['step']})", flush=True)
            else:
                continue_meta = None
                if trial.get("continue_from"):
                    resolved = continue_resolved[trial["id"]]
                    ckpt_dir = folder / "checkpoint"
                    resuming_self = (ckpt_dir / "current.json").exists() or (
                        not bool(trial.get("save_final_optimizer", True)) and (ckpt_dir / "weights_only.pt").exists()
                    )
                    if not resuming_self:
                        continue_meta = load_continue_model(model, resolved)
                        print(f"{trial['id']}: continue_from {continue_meta['file']} (sha {continue_meta['sha256'][:12]}, step {continue_meta['step']}, fallback={continue_meta['weights_only_fallback']})", flush=True)
                    else:
                        continue_meta = {k: resolved[k] for k in ("file", "sha256", "step", "weights_only_fallback")}
                        continue_meta["resumed_from_self_checkpoint"] = True
                    if prep_split_sha:
                        continue_meta["split_sha256"] = prep_split_sha
                model, receipt = train_cross_encoder(model, tokens, groups, trial, layout, sep_id, folder / "checkpoint", device, digest_object(binding), plan["seed"],
                                                     stop_at=stop_at, progress=on_update, pad_id=pad_id, double_sep=double_sep, deterministic=det)
                if continue_meta is not None:
                    receipt["continue_from"] = continue_meta
            training_path = folder / "training.json"
            if receipt.get("resumed_from_weights_only") and training_path.exists():
                prev_receipt = read_json(training_path)
                if prev_receipt.get("complete") is True and prev_receipt.get("checkpoint_sha256") == receipt["checkpoint_sha256"]:
                    receipt = {**prev_receipt, "resumed_from_weights_only": True}
            write_json(training_path, receipt)
            if not receipt["complete"]:
                raise TimeoutError("Cross-encoder training paused with checkpoint at session reserve")
            if not receipt.get("score_only"):
                print(f"{trial['id']}: trained {receipt['completed_steps']} updates, {receipt['pairs_per_second']} pairs/s", flush=True)
            if args.train_only:
                trained.append(trial["id"])
                del model, encoder
                if device.type == "cuda":
                    torch.cuda.empty_cache()
                continue
            if receipt.get("final_checkpoint_weights_only"):
                w_path = folder / "checkpoint" / receipt["weights_only"]["file"]
                if not w_path.exists() or sha256_file(w_path) != receipt["checkpoint_sha256"]:
                    raise ValueError("Final weights_only checkpoint missing or checksum mismatch before scoring")
            identity = digest_object({"checkpoint": receipt["checkpoint_sha256"], "tokens": token_manifest["cache_identity"], "layout": layout,
                                      **({"query_supplement": supplement["files"]} if supplement is not None else {})})
            if trial.get("skip_empty_queries") and supplement is None:
                raise ValueError("skip_empty_queries applies to a later query window only")
            def rows_for(split):
                if not trial.get("skip_empty_queries"):
                    return np.arange(len(arrays[f"{split}_query_rows"]))
                return query_subset(folder / split, arrays[f"{split}_query_rows"], tokens["query_lengths"], supplement["empty_length"])
            scoring = plan["scoring"]
            def on_shard(split):
                def report(done, total, pairs_per_second):
                    print(f"{trial['id']}: {split} {done}/{total} queries, {pairs_per_second:.1f} pairs/s", flush=True)
                    status(force=True, stage=f"score_{split}", trial=trial["id"], queries_done=done, queries_total=total, scoring_pairs_per_second=round(pairs_per_second, 1))
                return report

            dev_rows = rows_for("dev")
            dev_scores, dev_manifest = score_candidates(model, tokens, arrays["dev_query_rows"][dev_rows], arrays["dev_candidate_rows"][dev_rows], layout, sep_id, folder / "dev",
                                                        identity + ":dev", device, scoring["pairs_per_batch"], scoring["shard_queries"], stop_at, on_shard("dev"),
                                                        pad_id=pad_id, double_sep=double_sep, token_budget=scoring.get("token_budget"))
            metrics, _ = candidate_metrics(dev_scores, arrays["dev_candidate_rows"][dev_rows], arrays["dev_gold_rows"][dev_rows])
            metrics["role"] = plan["evaluation"]["dev_role"]
            metrics["scoring_pairs_per_second"] = dev_manifest["pairs_per_second"]
            write_json(folder / "dev_metrics.json", metrics)
            print(f"{trial['id']}: DEV hits@10 candidate order {metrics['candidate_order']['hits_at_10']} -> cross-encoder {metrics['cross_encoder']['hits_at_10']}", flush=True)
            if args.dev_only:
                deferred.append(trial["id"])
                del model, encoder
                if device.type == "cuda":
                    torch.cuda.empty_cache()
                continue
            test_rows = rows_for("test")
            _, test_manifest = score_candidates(model, tokens, arrays["test_query_rows"][test_rows], arrays["test_candidate_rows"][test_rows], layout, sep_id, folder / "test",
                                                identity + ":test", device, scoring["pairs_per_batch"], scoring["shard_queries"], stop_at, on_shard("test"),
                                                pad_id=pad_id, double_sep=double_sep, token_budget=scoring.get("token_budget"))
            commit_job(folder, trial, {"dev": metrics, "test_pairs_per_second": test_manifest["pairs_per_second"]})
            del model, encoder
            if device.type == "cuda":
                torch.cuda.empty_cache()
        if trained:
            write_json(output / "train_complete.json", {"train_complete": True, "trials": trained, "session_seconds": time.time() - session["started"]})
            status(force=True, stage="train_complete")
            print(f"Trained {trained}; nothing scored (--train-only). Score with score-only trials that name the checkpoint", flush=True)
            return
        if deferred:
            write_json(output / "dev_complete.json", {"dev_complete": True, "test_deferred": deferred, "session_seconds": time.time() - session["started"]})
            status(force=True, stage="dev_complete")
            print(f"DEV scored; test scoring deferred for {deferred}; rerun without --dev-only (with --new-session) to finish", flush=True)
            return
        (output / "dev_complete.json").unlink(missing_ok=True)
        write_json(output / "queue_complete.json", {"complete": True, "gpu_executed": device.type == "cuda", "smoke": args.smoke, "session_seconds": time.time() - session["started"],
                                                    "trials": [t["id"] for t in trials]})
        status(force=True, stage="complete")
        print("Cross-encoder queue complete; save and transfer results, then stop the notebook", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--plan", type=Path, default=Path("configs/aws_cross_encoder.json"))
    parser.add_argument("--prepared", type=Path)
    parser.add_argument("--tokens", type=Path)
    parser.add_argument("--model-dir", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--include-optional", action="store_true")
    parser.add_argument("--new-session", action="store_true")
    parser.add_argument("--dev-only", action="store_true", help="Train and score DEV; leave test scoring to a later run on the same output")
    parser.add_argument("--train-only", action="store_true", help="Train and keep the checkpoint; score nothing (score-only trials on other candidate folders follow)")
    parser.add_argument("--smoke", type=int, default=0, help="CPU check on the first N rows of every input array")
    parser.add_argument("--checkpoint-root", type=Path, help="Folder searched for a score-only trial's planned checkpoint (Kaggle: /kaggle/input)")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if args.dry_run:
        plan = read_json(args.plan)
        trials = validate_plan(plan, args.include_optional)
        print(json.dumps({"trials": [t["id"] for t in trials], "max_session_seconds": plan["max_session_seconds"], "reserve_seconds": plan["reserve_seconds"],
                          "depth": plan["candidates"]["depth"], "gpu_executed": False}, indent=2))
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
