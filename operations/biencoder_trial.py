"""One bi-encoder fine-tuning trial with a chosen token variant and number of unfrozen layers.

The AWS queue (reviewmatch.aws_queue) fine-tunes on the balanced128 tokens only. This runner reuses the same training,
encoding and DEV evaluation functions and changes only which token cache is read and how many top layers are unfrozen,
so a result is comparable with results/bert_top2 of runs/aws_core_20261105 (balanced128, 2 layers, R@10 27.575%).
Precision differs by device (bf16 on L4, fp16 on T4, float32 on MPS/CPU) and is recorded.

  PYTHONPATH=src .venv-neural/bin/python operations/biencoder_trial.py --variant balanced256 --unfreeze 2 \
      --output runs/biencoder_b256_top2_<date>
  add --smoke N to time N updates and one encoding shard without writing a result.
"""

import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch

from reviewmatch.artifacts import read_json, seed_everything, source_fingerprint, write_json
from reviewmatch.aws_queue import evaluate_features, preparation_binding
from reviewmatch.neural import encode_sharded, finetune_encoder, precision_name
from reviewmatch.preparation import digest_object
from reviewmatch.token_cache import validate_model, verify_tokens

BASE_TRIAL = {"learning_rate": 0.00002, "epochs": 2, "microbatch": 32, "accumulation": 1, "temperature": 0.07, "hard_negatives": 1}


def pick_device(name):
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("mps" if torch.backends.mps.is_available() else "cpu")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--plan", type=Path, default=Path("configs/aws_experiments.json"))
    parser.add_argument("--prepared", type=Path, default=Path("prepared/preaws_20261102_ready"))
    parser.add_argument("--tokens", type=Path, default=Path("prepared/tokens_20261102_clean"))
    parser.add_argument("--model-dir", type=Path, default=Path("caches/bert_base_86b5e093"))
    parser.add_argument("--variant", required=True, choices=["balanced128", "balanced256"])
    parser.add_argument("--unfreeze", type=int, required=True)
    parser.add_argument("--epochs", type=int, default=BASE_TRIAL["epochs"])
    parser.add_argument("--device", default="auto")
    parser.add_argument("--smoke", type=int, default=0)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    from transformers import AutoModel
    plan = read_json(args.plan)
    prepped = preparation_binding(args.prepared)
    manifest = verify_tokens(args.tokens)
    provenance = validate_model(args.model_dir)
    if manifest["dataset"] != prepped["data"] or manifest["query_ids"] != read_json(args.prepared / "query_ids.json") or manifest["catalog_ids"] != read_json(args.prepared / "catalog_ids.json"):
        raise ValueError("Token and CPU-preparation data/order do not match")
    if provenance["files"] != manifest["model"]["files"]:
        raise ValueError("Model/tokenizer provenance changed")
    device = pick_device(args.device)
    trial = {**BASE_TRIAL, "id": f"{args.variant}_top{args.unfreeze}", "variant": args.variant, "unfreeze_last_layers": args.unfreeze, "epochs": args.epochs}
    binding = {"trial": trial, "preparation": digest_object(prepped), "tokens": manifest["cache_identity"], "model": provenance,
               "source": source_fingerprint(), "runner": "operations/biencoder_trial.py", "seed": plan["seed"]}
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    if (output / "binding.json").exists():
        if read_json(output / "binding.json") != binding:
            raise ValueError("Trial binding changed; use a fresh output folder")
    else:
        write_json(output / "binding.json", binding)

    matrix = {g: np.load(args.tokens / args.variant / f"{g}.npy", mmap_mode="r", allow_pickle=False) for g in ("catalog", "queries")}
    lengths = {g: np.load(args.tokens / args.variant / f"{g}_lengths.npy", mmap_mode="r", allow_pickle=False) for g in ("catalog", "queries")}
    pairs = np.load(args.prepared / "train_pairs.npy", allow_pickle=False)
    seed_everything(plan["seed"])
    model = AutoModel.from_pretrained(str(args.model_dir), local_files_only=True, trust_remote_code=False, add_pooling_layer=False)
    inference = plan["inference"]

    if args.smoke:
        started = time.perf_counter()
        model, receipt = finetune_encoder(model, matrix["queries"], lengths["queries"], matrix["catalog"], lengths["catalog"], pairs, trial,
                                          output / "smoke_checkpoint", device, binding, plan["seed"], stop_after=args.smoke)
        train_seconds = time.perf_counter() - started
        rows = min(256, len(matrix["catalog"]))
        started = time.perf_counter()
        encode_sharded(model, matrix["catalog"][:rows], lengths["catalog"][:rows], output / "smoke_features", "smoke", device,
                       inference["token_budget"], inference["max_batch_size"], inference["shard_rows"])
        encode_seconds = time.perf_counter() - started
        total_rows = len(matrix["catalog"]) + sum(1 for q in manifest["query_ids"] if q.startswith("TE")) + len(read_json(args.prepared / "split.json")["validation_query_ids"])
        report = {"smoke": True, "trial": trial, "device": device.type, "precision": precision_name(device), "updates": receipt["completed_steps"],
                  "target_updates": receipt["target_steps"], "seconds_per_update": train_seconds / max(1, receipt["completed_steps"]),
                  "microbatch": receipt["microbatch"], "loss_first_last": [receipt["loss_history"][0], receipt["loss_history"][-1]],
                  "encode_rows_per_second": rows / encode_seconds, "rows_to_encode": total_rows}
        report["estimated_hours"] = (report["seconds_per_update"] * receipt["target_steps"] + total_rows / report["encode_rows_per_second"]) / 3600
        write_json(output / "smoke.json", report)
        print(json.dumps(report, indent=2))
        return

    started = time.time()
    model, receipt = finetune_encoder(model, matrix["queries"], lengths["queries"], matrix["catalog"], lengths["catalog"], pairs, trial,
                                      output / "checkpoint", device, binding, plan["seed"])
    write_json(output / "training.json", {**receipt, "device": device.type, "precision": precision_name(device), "train_seconds": time.time() - started})
    if not receipt["complete"]:
        raise RuntimeError("Training did not complete")
    all_ids = manifest["query_ids"]
    validation = set(read_json(args.prepared / "split.json")["validation_query_ids"])
    active = np.asarray([i for i, qid in enumerate(all_ids) if qid in validation or qid.startswith("TE")])
    active_ids = [all_ids[i] for i in active]
    features = {}
    for group in ("catalog", "queries"):
        identity = digest_object({"checkpoint": receipt["checkpoint_sha256"], "token_cache": manifest["cache_identity"], "variant": args.variant, "group": group})
        tokens = matrix[group][active] if group == "queries" else matrix[group]
        size = lengths[group][active] if group == "queries" else lengths[group]
        features[group] = encode_sharded(model, tokens, size, output / "features" / group, identity, device,
                                         inference["token_budget"], inference["max_batch_size"], inference["shard_rows"])
    write_json(output / "features" / "queries" / "query_ids.json", active_ids)
    metrics = evaluate_features(features["queries"]["mean"], features["catalog"]["mean"], args.prepared, output, trial["id"], active_ids)
    write_json(output / "complete.json", {"complete": True, "trial": trial, "metrics": metrics, "seconds": time.time() - started})
    print(json.dumps({"trial": trial["id"], "metrics": metrics, "seconds": round(time.time() - started, 1)}, indent=2))


if __name__ == "__main__":
    main()
