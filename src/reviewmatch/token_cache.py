import argparse
from pathlib import Path

import numpy as np

from .artifacts import read_json, write_json
from .batching import pack_reviews
from .data import load_dataset, sha256_file
from .preparation import digest_object
from .text import clean_for_encoder, combine_metadata


MODEL_ID = "google-bert/bert-base-uncased"
REVISION = "86b5e0934494bd15c9632b12f734a8a67f723594"
# Checkpoints whose model card names the pretraining data and objectives (docs/LMS_QA_PRETRAINED_MODELS_20261106.md). The token
# cache is built with MODEL_ID; another reviewed checkpoint may read it only if its tokenizer files are byte-identical.
REVIEWED = {MODEL_ID: REVISION, "google-bert/bert-large-uncased": "6da4b6a26a1877e173fca3225479512db81a5e5b"}
TOKENIZER_FILES = ("tokenizer.json", "tokenizer_config.json", "vocab.txt")
MODEL_FILES = ["config.json", "tokenizer.json", "tokenizer_config.json", "vocab.txt", "model.safetensors"]


def stage_model(output, weights=True):
    from huggingface_hub import snapshot_download
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    patterns = MODEL_FILES if weights else MODEL_FILES[:-1]
    snapshot_download(MODEL_ID, revision=REVISION, allow_patterns=patterns + ["README.md", "LICENSE"], local_dir=output, token=False)
    files = {name: sha256_file(output / name) for name in patterns}
    provenance = {
        "model_id": MODEL_ID,
        "revision": REVISION,
        "training_corpus_per_model_card": ["BookCorpus", "English Wikipedia"],
        "task_specific_finetuning": "none; original masked-language-model checkpoint",
        "source_url": f"https://huggingface.co/{MODEL_ID}/blob/{REVISION}/README.md",
        "files": files,
        "weights_staged": weights,
        "weight_memory_lower_bound_bytes_fp32": 110106428 * 4,
        "training_fit_guaranteed": False,
    }
    write_json(output / "provenance.json", provenance)
    return provenance


def validate_model(path):
    path = Path(path)
    provenance = read_json(path / "provenance.json")
    if REVIEWED.get(provenance["model_id"]) != provenance["revision"]:
        raise ValueError("Model identity does not match a reviewed BERT revision")
    for name, digest in provenance["files"].items():
        if sha256_file(path / name) != digest:
            raise ValueError("A staged model asset changed")
    return provenance


def build_tokens(data_dir, model_dir, output, variants):
    from transformers import AutoTokenizer
    dataset = load_dataset(data_dir)
    provenance = validate_model(model_dir)
    tokenizer = AutoTokenizer.from_pretrained(str(model_dir), local_files_only=True, trust_remote_code=False)
    tokenizer.model_max_length = 10 ** 9
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    queries = dataset.train + dataset.test
    groups = (("catalog", dataset.catalog), ("queries", queries))
    all_arrays = {}
    for variant in variants:
        name = variant["id"]
        (output / name).mkdir()
        for group, rows in groups:
            path = output / name / f"{group}.npy"
            all_arrays[name, group] = np.lib.format.open_memmap(path, mode="w+", dtype=np.int32, shape=(len(rows), variant["max_length"]))
            all_arrays[name, group][:] = tokenizer.pad_token_id
    lengths = {variant["id"]: {} for variant in variants}
    raw_lengths = {"catalog": [], "reviews": []}
    for group, rows in groups:
        for start in range(0, len(rows), 256):
            batch = rows[start:start + 256]
            texts = [combine_metadata(row) for row in batch] if group == "catalog" else [review["text"] for row in batch for review in row["reviews"]]
            encoded = tokenizer([clean_for_encoder(text) for text in texts], add_special_tokens=False, truncation=False, padding=False)["input_ids"]
            raw_lengths["catalog" if group == "catalog" else "reviews"].extend(map(len, encoded))
            for variant in variants:
                actual = lengths[variant["id"]].setdefault(group, [])
                maximum = variant["max_length"]
                for i in range(len(batch)):
                    if group == "catalog":
                        packed = [tokenizer.cls_token_id] + encoded[i][:maximum - 2] + [tokenizer.sep_token_id]
                    else:
                        packed = pack_reviews(encoded[5 * i:5 * i + 5], maximum, tokenizer.cls_token_id, tokenizer.sep_token_id, variant["review_mode"])
                    all_arrays[variant["id"], group][start + i, :len(packed)] = packed
                    actual.append(len(packed))
        print(f"Token cache: {group}={len(rows)} rows", flush=True)
    for array in all_arrays.values():
        array.flush()
    for variant in variants:
        for group in ("catalog", "queries"):
            np.save(output / variant["id"] / f"{group}_lengths.npy", np.asarray(lengths[variant["id"]][group], dtype=np.int32), allow_pickle=False)
    files = {path.relative_to(output).as_posix(): sha256_file(path) for path in output.rglob("*.npy")}
    manifest = {
        "complete": True,
        "dataset": dataset.manifest(),
        "model": provenance,
        "variants": variants,
        "encoder_text_version": "html-video-nfkc-preserve-punctuation-v1",
        "query_ids": [row["query_id"] for row in queries],
        "catalog_ids": [row["item_id"] for row in dataset.catalog],
        "artifact_sha256": files,
        "wordpiece_quantiles": {key: {str(q): float(np.quantile(values, q)) for q in (0.5, 0.9, 0.95, 0.99, 1)} for key, values in raw_lengths.items()},
        "catalog_over_126_tokens": sum(value > 126 for value in raw_lengths["catalog"]),
        "catalog_over_254_tokens": sum(value > 254 for value in raw_lengths["catalog"]),
        "privacy": "Token IDs are reversible review-derived private data; never include this cache in public source archives or LLM inputs",
    }
    manifest["cache_identity"] = digest_object({"dataset": manifest["dataset"], "model": provenance["files"], "revision": REVISION, "variants": variants, "encoder_text_version": manifest["encoder_text_version"], "artifact_sha256": files})
    write_json(output / "manifest.json", manifest)
    return manifest


def verify_tokens(path):
    path = Path(path)
    manifest = read_json(path / "manifest.json")
    if not manifest.get("complete"):
        raise ValueError("Token cache is incomplete")
    for name, digest in manifest["artifact_sha256"].items():
        if sha256_file(path / name) != digest:
            raise ValueError("Token cache checksum mismatch")
    return manifest


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    stage = sub.add_parser("stage-model")
    stage.add_argument("--output", type=Path, required=True)
    stage.add_argument("--tokenizer-only", action="store_true")
    build = sub.add_parser("build")
    build.add_argument("--data-dir", type=Path, required=True)
    build.add_argument("--model-dir", type=Path, required=True)
    build.add_argument("--output", type=Path, required=True)
    build.add_argument("--plan", type=Path, default=Path("configs/aws_experiments.json"))
    args = parser.parse_args()
    if args.command == "stage-model":
        result = stage_model(args.output, not args.tokenizer_only)
        print("Model assets staged:", len(result["files"]))
    else:
        result = build_tokens(args.data_dir, args.model_dir, args.output, read_json(args.plan)["dense_variants"])
        print("Token variants prepared:", len(result["variants"]))


if __name__ == "__main__":
    main()
