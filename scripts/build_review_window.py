"""Query tokens of a later review window, added as a supplement folder inside an existing token cache.

Window 1 is the cached balanced5 packing (each of the five reviews gets an equal share of max_length - 6 positions, from
its start). Window 2 packs what window 1 left of each review the same way. The script re-tokenizes every review with the
cache's tokenizer and text cleaning, rebuilds window 1 and requires it to equal the cached rows byte for byte before it
writes window 2, so both windows come from one tokenization. The base cache files and manifest are not changed; the new
folder carries its own supplement.json (base cache identity, file SHA-256) that the cross-encoder queue checks.

Token IDs are review-derived private data, like the base cache.

  .venv-neural/bin/python scripts/build_review_window.py --data-dir ../project_release --tokens prepared/tokens_20261102_clean \
    --model-dir caches/bert_base_86b5e093 --base-variant balanced256 --window 2
"""

import argparse
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from reviewmatch.artifacts import write_json  # noqa: E402
from reviewmatch.batching import review_window_tokens  # noqa: E402
from reviewmatch.data import load_dataset, sha256_file  # noqa: E402
from reviewmatch.text import clean_for_encoder  # noqa: E402
from reviewmatch.token_cache import validate_model, verify_tokens  # noqa: E402


def main():
    from transformers import AutoTokenizer

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--tokens", type=Path, required=True)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--base-variant", default="balanced256")
    parser.add_argument("--window", type=int, default=2)
    args = parser.parse_args()
    manifest = verify_tokens(args.tokens)
    variant = next(v for v in manifest["variants"] if v["id"] == args.base_variant)
    if variant["review_mode"] != "balanced5" or args.window < 2:
        raise ValueError("Later windows are defined for the balanced5 packing only")
    provenance = validate_model(args.model_dir)
    if provenance["files"] != manifest["model"]["files"]:
        raise ValueError("Tokenizer files differ from those the cache was built with")
    name = f"{args.base_variant}_w{args.window}"
    output = args.tokens / name
    if output.exists():
        raise FileExistsError(f"{output} already exists")
    dataset = load_dataset(args.data_dir)
    queries = dataset.train + dataset.test
    if [row["query_id"] for row in queries] != manifest["query_ids"]:
        raise ValueError("Query order differs from the cache")
    tokenizer = AutoTokenizer.from_pretrained(str(args.model_dir), local_files_only=True, trust_remote_code=False)
    tokenizer.model_max_length = 10 ** 9
    maximum = variant["max_length"]
    cached = np.load(args.tokens / args.base_variant / "queries.npy", mmap_mode="r", allow_pickle=False)
    cached_lengths = np.load(args.tokens / args.base_variant / "queries_lengths.npy", allow_pickle=False)
    window = np.full((len(queries), maximum), tokenizer.pad_token_id, dtype=np.int32)
    lengths = np.empty(len(queries), dtype=np.int32)
    cls_id, sep_id = tokenizer.cls_token_id, tokenizer.sep_token_id
    for start in range(0, len(queries), 256):
        batch = queries[start:start + 256]
        texts = [review["text"] for row in batch for review in row["reviews"]]
        encoded = tokenizer([clean_for_encoder(text) for text in texts], add_special_tokens=False, truncation=False, padding=False)["input_ids"]
        for i in range(len(batch)):
            reviews = encoded[5 * i:5 * i + 5]
            first = review_window_tokens(reviews, maximum, cls_id, sep_id, 1)
            row = start + i
            if len(first) != cached_lengths[row] or not np.array_equal(np.asarray(first, dtype=np.int32), cached[row, :len(first)]):
                raise ValueError(f"Window 1 of query {queries[row]['query_id']} does not reproduce the cached tokens")
            packed = review_window_tokens(reviews, maximum, cls_id, sep_id, args.window)
            window[row, :len(packed)] = packed
            lengths[row] = len(packed)
        if start % 8192 == 0:
            print(f"window {args.window}: {start + len(batch)}/{len(queries)} queries", flush=True)
    output.mkdir()
    np.save(output / "queries.npy", window, allow_pickle=False)
    np.save(output / "queries_lengths.npy", lengths, allow_pickle=False)
    empty = 6  # [CLS] and five [SEP]: nothing left for this window
    supplement = {
        "kind": "review_window_supplement", "variant": name, "base_variant": args.base_variant, "window": args.window, "max_length": maximum,
        "review_mode": f"balanced5_window{args.window}", "empty_length": empty, "base_cache_identity": manifest["cache_identity"],
        "window1_reproduced": True, "queries": len(queries), "queries_with_tokens": int((lengths > empty).sum()),
        "files": {n: sha256_file(output / n) for n in ("queries.npy", "queries_lengths.npy")},
        "privacy": "Token IDs are reversible review-derived private data; never include this cache in public source archives or LLM inputs",
    }
    write_json(output / "supplement.json", supplement)
    print({k: supplement[k] for k in ("variant", "queries", "queries_with_tokens")}, flush=True)


if __name__ == "__main__":
    main()
