"""How long the reviews are that the cross-encoder sees, for real training queries and for synthetic reviews.

    real       balanced256 query rows of the 16,000 training-split queries -> visible WordPiece per review and per query,
               plus raw word counts (clean_for_encoder, whitespace split) and WordPiece per word on a seeded sample.
    synthetic  items.jsonl of api_synthetic_reviews_v2.py collect -> the same numbers after the same cleaning, tokenizer
               and balanced256 packing, side by side with a saved real reference.

Counts only: no review text, query ID, product ID or token ID is written. Sending nothing anywhere.

  PYTHONPATH=src HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 .venv-neural/bin/python operations/synthetic_review_length_reference.py real \
      --data-dir ../project_release --output runs/<new folder>
"""

import argparse
import json
from pathlib import Path
import sys

import numpy as np

from reviewmatch.artifacts import write_json
from reviewmatch.batching import pack_reviews
from reviewmatch.data import sha256_file
from reviewmatch.text import clean_for_encoder

TOKENS = Path("prepared/tokens_20261102_clean")
VARIANT = "balanced256"
SPLIT = Path("prepared/preaws_20261102/split.json")
MODEL = Path("caches/bert_base_86b5e093")
SAMPLE_SEED, SAMPLE_REVIEWS = 0, 5000


def visible(rows, lengths, sep_id):
    """Visible tokens per review (between [SEP]s, after [CLS]) and per query (everything but [CLS] and the five [SEP]s)."""
    per_review, per_query = [], []
    for row, length in zip(rows, lengths):
        body = np.asarray(row[1:int(length)])
        cuts = np.flatnonzero(body == sep_id)
        if len(cuts) != 5:
            raise ValueError("A packed query does not hold five [SEP]")
        starts = np.concatenate(([0], cuts[:-1] + 1))
        per_review.extend((cuts - starts).tolist())
        per_query.append(int(length) - 6)
    return np.asarray(per_review), np.asarray(per_query)


def summary(per_review, per_query, max_length):
    q = lambda values, p: float(np.quantile(values, p))
    full = max_length - 6
    return {"reviews": int(len(per_review)), "queries": int(len(per_query)),
            "visible_wordpiece_per_review": {"q10": q(per_review, 0.1), "q50": q(per_review, 0.5), "q90": q(per_review, 0.9), "mean": round(float(per_review.mean()), 1)},
            "visible_wordpiece_per_query": {"mean": round(float(per_query.mean()), 1), "q10": q(per_query, 0.1), "q50": q(per_query, 0.5),
                                            "share_filling_the_window": round(float((per_query == full).mean()), 4), "window": full}}


def words(texts):
    return np.asarray([len(clean_for_encoder(text).split()) for text in texts])


def tokenizer():
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(str(MODEL), local_files_only=True, trust_remote_code=False)
    tok.model_max_length = 10 ** 9
    return tok


def real(args):
    manifest = json.loads((TOKENS / "manifest.json").read_text(encoding="utf-8"))
    maximum = next(v["max_length"] for v in manifest["variants"] if v["id"] == VARIANT)
    split = json.loads(SPLIT.read_text(encoding="utf-8"))
    row_of = {query_id: i for i, query_id in enumerate(manifest["query_ids"])}
    train_ids = split["train_query_ids"]
    picked = np.asarray([row_of[query_id] for query_id in train_ids])
    rows = np.load(TOKENS / VARIANT / "queries.npy", mmap_mode="r")
    lengths = np.load(TOKENS / VARIANT / "queries_lengths.npy", mmap_mode="r")
    tok = tokenizer()
    per_review, per_query = visible(rows[picked], lengths[picked], tok.sep_token_id)
    wanted = set(train_ids)
    gold = json.loads((Path(args.data_dir) / "train_gold.json").read_text(encoding="utf-8"))
    texts = [review["text"] for row in gold if row["query_id"] in wanted for review in row["reviews"]]
    counts = words(texts)
    sample = np.random.default_rng(SAMPLE_SEED).choice(len(texts), SAMPLE_REVIEWS, replace=False)
    cleaned = [clean_for_encoder(texts[i]) for i in sample]
    pieces = sum(len(ids) for ids in tok(cleaned, add_special_tokens=False, truncation=False, padding=False)["input_ids"])
    result = {"kind": "real_review_length_reference", "api_calls": 0, "split": str(SPLIT), "split_sha256": sha256_file(SPLIT),
              "token_cache": str(TOKENS / VARIANT), "token_cache_identity": manifest["cache_identity"], "sep_id": tok.sep_token_id,
              "tokenizer": str(MODEL), "max_length": maximum, **summary(per_review, per_query, maximum),
              "raw_words_per_review": {"q10": float(np.quantile(counts, 0.1)), "median": float(np.median(counts)), "q90": float(np.quantile(counts, 0.9)),
                                       "mean": round(float(counts.mean()), 1), "cleaning": "clean_for_encoder, whitespace split"},
              "wordpiece_per_word": {"value": round(pieces / sum(len(text.split()) for text in cleaned), 3), "sample_reviews": SAMPLE_REVIEWS, "sample_seed": SAMPLE_SEED},
              "operation_sha256": sha256_file(__file__)}
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "summary.json", result)
    print(json.dumps(result, indent=2), flush=True)


def synthetic(args):
    reference = json.loads(Path(args.reference).read_text(encoding="utf-8"))
    items = [json.loads(line) for line in Path(args.items).read_text(encoding="utf-8").splitlines() if line.strip()]
    items = [item for item in items if len(item["reviews"]) == 5]
    tok = tokenizer()
    maximum = reference["max_length"]
    rows, lengths = [], []
    for start in range(0, len(items), 256):
        batch = items[start:start + 256]
        encoded = tok([clean_for_encoder(text) for item in batch for text in item["reviews"]], add_special_tokens=False, truncation=False, padding=False)["input_ids"]
        for i in range(len(batch)):
            packed = pack_reviews(encoded[5 * i:5 * i + 5], maximum, tok.cls_token_id, tok.sep_token_id, "balanced5")
            rows.append(packed + [tok.pad_token_id] * (maximum - len(packed)))
            lengths.append(len(packed))
    per_review, per_query = visible(rows, lengths, tok.sep_token_id)
    counts = words([text for item in items for text in item["reviews"]])
    result = {"kind": "synthetic_review_length_check", "api_calls": 0, "items_sha256": sha256_file(args.items), "reference_sha256": sha256_file(args.reference),
              "synthetic": {**summary(per_review, per_query, maximum), "raw_words_per_review": {"median": float(np.median(counts)), "mean": round(float(counts.mean()), 1)}},
              "real": {key: reference[key] for key in ("visible_wordpiece_per_review", "visible_wordpiece_per_query", "raw_words_per_review")}}
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "length_check.json", result)
    print(json.dumps(result, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    command = commands.add_parser("real")
    command.add_argument("--data-dir", required=True)
    command.add_argument("--output", required=True)
    command = commands.add_parser("synthetic")
    command.add_argument("--items", required=True)
    command.add_argument("--reference", required=True)
    command.add_argument("--output", required=True)
    args = parser.parse_args()
    (real if args.command == "real" else synthetic)(args)


if __name__ == "__main__":
    sys.exit(main())
