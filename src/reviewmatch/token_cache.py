import argparse
from pathlib import Path

import numpy as np

from .artifacts import read_json, write_json
from .batching import pack_reviews
from .data import load_dataset, sha256_file
from .preparation import digest_object
from .text import clean_for_encoder, combine_metadata, combine_metadata_structured


MODEL_ID = "google-bert/bert-base-uncased"
REVISION = "86b5e0934494bd15c9632b12f734a8a67f723594"
# Checkpoints whose official model card / paper documents the pretraining corpora and general-LM objectives
# (no Amazon QA/retrieval downstream training; see docs/LMS_QA_PRETRAINED_MODELS_20261106.md).
MODEL_SPECS = {
    "google-bert/bert-base-uncased": {
        "revision": "86b5e0934494bd15c9632b12f734a8a67f723594",
        "tokenizer_files": ("tokenizer.json", "tokenizer_config.json", "vocab.txt"),
        "weight_file": "model.safetensors",
        "training_corpus": ["BookCorpus", "English Wikipedia"],
        "objective": "none; original masked-language-model checkpoint",
        "documentation": "Official Hugging Face model card",
        "weight_memory_lower_bound_bytes_fp32": 110106428 * 4,
    },
    "google-bert/bert-large-uncased": {
        "revision": "6da4b6a26a1877e173fca3225479512db81a5e5b",
        "tokenizer_files": ("tokenizer.json", "tokenizer_config.json", "vocab.txt"),
        "weight_file": "model.safetensors",
        "training_corpus": ["BookCorpus", "English Wikipedia"],
        "objective": "none; original masked-language-model checkpoint",
        "documentation": "Official Hugging Face model card",
        "weight_memory_lower_bound_bytes_fp32": 335141888 * 4,
    },
    "FacebookAI/roberta-base": {
        "revision": "e2da8e2f811d1448a5b465c236feacd80ffbac7b",
        "tokenizer_files": ("tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt"),
        "weight_file": "model.safetensors",
        "training_corpus": ["BookCorpus", "English Wikipedia", "CC-News", "OpenWebText", "Stories"],
        "objective": "none; original masked-language-model checkpoint (160GB)",
        "documentation": "Official Hugging Face model card (Training data section) + Liu et al. 2019",
        "weight_memory_lower_bound_bytes_fp32": 124645632 * 4,
    },
    "FacebookAI/roberta-large": {
        "revision": "722cf37b1afa9454edce342e7895e588b6ff1d59",
        "tokenizer_files": ("tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt"),
        "weight_file": "model.safetensors",
        "training_corpus": ["BookCorpus", "English Wikipedia", "CC-News", "OpenWebText", "Stories"],
        "objective": "none; original masked-language-model checkpoint (160GB)",
        "documentation": "Official Hugging Face model card (Training data section) + Liu et al. 2019",
        "weight_memory_lower_bound_bytes_fp32": 355359744 * 4,
    },
    "microsoft/deberta-v3-large": {
        "revision": "64a8c8eab3e352a784c658aef62be1662607476f",
        "tokenizer_files": ("spm.model", "tokenizer_config.json"),
        "weight_file": "pytorch_model.bin",
        "training_corpus": ["English Wikipedia", "BookCorpus", "CC-News", "Stories", "OpenWebText"],
        "objective": "none; original replaced-token-detection (RTD) general LM checkpoint (160GB)",
        "documentation": "Official Hugging Face model card + He et al., arXiv:2111.09543 Appendix A.2 & Table 8",
        "weight_memory_lower_bound_bytes_fp32": 435061760 * 4,
    },
    "google/electra-large-discriminator": {
        "revision": "c13c3df7efadc2162f42588bd28eb4e187d602a5",
        "tokenizer_files": ("tokenizer.json", "tokenizer_config.json", "vocab.txt"),
        "weight_file": "pytorch_model.bin",
        "training_corpus": ["English Wikipedia", "BookCorpus", "Giga5", "ClueWeb 2012-B", "Common Crawl (XLNet 33B tokens)"],
        "objective": "none; original replaced-token-detection (RTD) general LM discriminator checkpoint (33B tokens)",
        "documentation": "Official Hugging Face model card + Clark et al., ICLR 2020 (arXiv:2003.10555) Section 3.1",
        "weight_memory_lower_bound_bytes_fp32": 334092288 * 4,
    },
    "FacebookAI/xlm-roberta-large": {
        "revision": "c23d21b0620b635a76227c604d44e43a9f0ee389",
        "tokenizer_files": ("sentencepiece.bpe.model", "tokenizer.json", "tokenizer_config.json"),
        "weight_file": "model.safetensors",
        "training_corpus": ["CC-100 filtered CommonCrawl (2.5TB, 100 languages)"],
        "objective": "none; original masked-language-model (MLM) general LM checkpoint (2.5TB)",
        "documentation": "Official Hugging Face model card + Conneau et al., ACL 2020 (arXiv:1911.02116) Section 3",
        "weight_memory_lower_bound_bytes_fp32": 558840832 * 4,
    },
}
REVIEWED = {model_id: spec["revision"] for model_id, spec in MODEL_SPECS.items()}
TOKENIZER_FILES = MODEL_SPECS[MODEL_ID]["tokenizer_files"]
MODEL_FILES = ["config.json", *TOKENIZER_FILES, MODEL_SPECS[MODEL_ID]["weight_file"]]


def tokenizer_files_for(model_id):
    if model_id not in MODEL_SPECS:
        raise ValueError(f"Unreviewed model ID: {model_id}")
    return MODEL_SPECS[model_id]["tokenizer_files"]


def model_files_for(model_id, weights=True):
    if model_id not in MODEL_SPECS:
        raise ValueError(f"Unreviewed model ID: {model_id}")
    spec = MODEL_SPECS[model_id]
    files = ["config.json", *spec["tokenizer_files"]]
    if weights:
        files.append(spec["weight_file"])
    return files


def stage_model(output, weights=True, model_id=MODEL_ID):
    from huggingface_hub import snapshot_download
    if model_id not in MODEL_SPECS:
        raise ValueError(f"Model {model_id} is not in REVIEWED MODEL_SPECS")
    spec = MODEL_SPECS[model_id]
    revision = spec["revision"]
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    patterns = model_files_for(model_id, weights=weights)
    snapshot_download(model_id, revision=revision, allow_patterns=patterns + ["README.md", "LICENSE"], local_dir=output, token=False)
    files = {name: sha256_file(output / name) for name in patterns}
    provenance = {
        "model_id": model_id,
        "revision": revision,
        "training_corpus_per_model_card": list(spec["training_corpus"]),
        "task_specific_finetuning": spec["objective"],
        "documentation": spec["documentation"],
        "source_url": f"https://huggingface.co/{model_id}/blob/{revision}/README.md",
        "files": files,
        "weights_staged": weights,
        "weight_memory_lower_bound_bytes_fp32": spec["weight_memory_lower_bound_bytes_fp32"],
        "training_fit_guaranteed": False,
    }
    write_json(output / "provenance.json", provenance)
    return provenance


def validate_model(path):
    path = Path(path)
    provenance = read_json(path / "provenance.json")
    if REVIEWED.get(provenance["model_id"]) != provenance["revision"]:
        raise ValueError("Model identity does not match a reviewed model revision")
    for name, digest in provenance["files"].items():
        if sha256_file(path / name) != digest:
            raise ValueError("A staged model asset changed")
    return provenance


def build_tokens(data_dir, model_dir, output, variants, structured_metadata=False):
    from transformers import AutoTokenizer
    dataset = load_dataset(data_dir)
    provenance = validate_model(model_dir)
    tokenizer = AutoTokenizer.from_pretrained(str(model_dir), local_files_only=True, trust_remote_code=False)
    tokenizer.model_max_length = 10 ** 9
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0
    cls_id = tokenizer.cls_token_id if tokenizer.cls_token_id is not None else tokenizer.bos_token_id
    sep_id = tokenizer.sep_token_id if tokenizer.sep_token_id is not None else tokenizer.eos_token_id
    if cls_id is None or sep_id is None:
        raise ValueError("Tokenizer must define cls/bos and sep/eos token IDs")
    metadata_fn = combine_metadata_structured if structured_metadata else combine_metadata
    encoder_text_version = "html-video-nfkc-structured-pipe-v1" if structured_metadata else "html-video-nfkc-preserve-punctuation-v1"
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
            all_arrays[name, group][:] = pad_id
    lengths = {variant["id"]: {} for variant in variants}
    raw_lengths = {"catalog": [], "reviews": []}
    for group, rows in groups:
        for start in range(0, len(rows), 256):
            batch = rows[start:start + 256]
            texts = [metadata_fn(row) for row in batch] if group == "catalog" else [review["text"] for row in batch for review in row["reviews"]]
            encoded = tokenizer([clean_for_encoder(text) for text in texts], add_special_tokens=False, truncation=False, padding=False)["input_ids"]
            raw_lengths["catalog" if group == "catalog" else "reviews"].extend(map(len, encoded))
            for variant in variants:
                actual = lengths[variant["id"]].setdefault(group, [])
                maximum = variant["max_length"]
                for i in range(len(batch)):
                    if group == "catalog":
                        packed = [cls_id] + encoded[i][:maximum - 2] + [sep_id]
                    else:
                        packed = pack_reviews(encoded[5 * i:5 * i + 5], maximum, cls_id, sep_id, variant["review_mode"])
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
        "encoder_text_version": encoder_text_version,
        "special_token_ids": {"cls": int(cls_id), "sep": int(sep_id), "pad": int(pad_id)},
        "query_ids": [row["query_id"] for row in queries],
        "catalog_ids": [row["item_id"] for row in dataset.catalog],
        "artifact_sha256": files,
        "wordpiece_quantiles": {key: {str(q): float(np.quantile(values, q)) for q in (0.5, 0.9, 0.95, 0.99, 1)} for key, values in raw_lengths.items()},
        "catalog_over_126_tokens": sum(value > 126 for value in raw_lengths["catalog"]),
        "catalog_over_254_tokens": sum(value > 254 for value in raw_lengths["catalog"]),
        "privacy": "Token IDs are reversible review-derived private data; never include this cache in public source archives or LLM inputs",
    }
    manifest["cache_identity"] = digest_object({"dataset": manifest["dataset"], "model": provenance["files"], "revision": provenance["revision"], "variants": variants, "encoder_text_version": manifest["encoder_text_version"], "artifact_sha256": files})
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
    stage.add_argument("--model-id", default=MODEL_ID, choices=sorted(MODEL_SPECS))
    stage.add_argument("--tokenizer-only", action="store_true")
    build = sub.add_parser("build")
    build.add_argument("--data-dir", type=Path, required=True)
    build.add_argument("--model-dir", type=Path, required=True)
    build.add_argument("--output", type=Path, required=True)
    build.add_argument("--plan", type=Path, default=Path("configs/aws_experiments.json"))
    build.add_argument("--structured-metadata", action="store_true")
    args = parser.parse_args()
    if args.command == "stage-model":
        result = stage_model(args.output, not args.tokenizer_only, model_id=args.model_id)
        print("Model assets staged:", len(result["files"]))
    else:
        result = build_tokens(args.data_dir, args.model_dir, args.output, read_json(args.plan)["dense_variants"], structured_metadata=args.structured_metadata)
        print("Token variants prepared:", len(result["variants"]))


if __name__ == "__main__":
    main()
