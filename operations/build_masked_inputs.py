"""Two training-time masking augmentations for the cross-encoder, as token supplements plus training inputs.

  title-word masking (query side)   every training query gets an alternate row: its five reviews with the distinctive words of
                                    its gold product's title removed, then packed like the cached row (balanced5 window).
                                    Distinctive = in fewer than --df-share of all catalog titles (0.01, the 2026-11-10 threshold).
  title dropping (product side)     every product gets an alternate row: store, features and description without the title.
                                    A product with nothing else keeps its original row.

Words are the tokenizer's own pre-tokenized words (WordPiece pieces joined), alphanumeric only, for titles and reviews alike.
Only training labels are used (the gold product of a training query). DEV and test inputs are not touched.

  <tokens>/<variant>_tm/   queries.npy = cached rows, then one masked row per training query; supplement.json
  <tokens>/<variant>_nt/   catalog.npy = cached rows, then one title-less row per product; supplement.json
  <output>/                the base folder's arrays unchanged plus train_alt_query_rows.npy

  PYTHONPATH=src HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 .venv-neural/bin/python operations/build_masked_inputs.py --data-dir ../project_release \
      --baseline runs/bm25_baseline_20261028 --output prepared/ce_20261117_masked
"""

import argparse
from collections import Counter
from pathlib import Path
import shutil

import numpy as np

from reviewmatch.artifacts import write_json
from reviewmatch.aws_queue import preparation_binding
from reviewmatch.batching import pack_reviews
from reviewmatch.data import sha256_file
from reviewmatch.preparation import load_frozen
from reviewmatch.text import clean_for_encoder, combine_metadata
from reviewmatch.token_cache import validate_model, verify_tokens


def words_of(encoding, pieces):
    """[(word text, token positions)] of one encoding: pieces of a pre-tokenized word joined, '##' removed."""
    words, last = [], None
    for position, (word, token) in enumerate(zip(encoding.word_ids, encoding.ids)):
        if word != last:
            words.append(["", []])
            last = word
        words[-1][0] += pieces[token].removeprefix("##")
        words[-1][1].append(position)
    return words


def main():
    from transformers import AutoTokenizer

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--baseline", required=True)
    parser.add_argument("--tokens", type=Path, default=Path("prepared/tokens_20261102_clean"))
    parser.add_argument("--model-dir", type=Path, default=Path("caches/bert_base_86b5e093"))
    parser.add_argument("--base", type=Path, default=Path("prepared/ce_20261106_d100"))
    parser.add_argument("--base-variant", default="balanced256")
    parser.add_argument("--df-share", type=float, default=0.01)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    manifest, base = verify_tokens(args.tokens), preparation_binding(args.base)
    if validate_model(args.model_dir)["files"] != manifest["model"]["files"] or base["token_cache_identity"] != manifest["cache_identity"]:
        raise ValueError("Tokenizer or base inputs belong to a different token cache")
    query_dir, catalog_dir = args.tokens / f"{args.base_variant}_tm", args.tokens / f"{args.base_variant}_nt"
    if query_dir.exists() or catalog_dir.exists() or args.output.exists():
        raise FileExistsError("A supplement or the output folder already exists")
    dataset, _, training, _ = load_frozen(args.data_dir, args.baseline)
    catalog = dataset.catalog
    if [item["item_id"] for item in catalog] != manifest["catalog_ids"]:
        raise ValueError("Catalog order differs from the token cache")
    maximum = next(v["max_length"] for v in manifest["variants"] if v["id"] == args.base_variant)
    tokenizer = AutoTokenizer.from_pretrained(str(args.model_dir), local_files_only=True, trust_remote_code=False)
    tokenizer.model_max_length = 10 ** 9
    pieces = tokenizer.convert_ids_to_tokens(list(range(tokenizer.vocab_size)))
    cls_id, sep_id, pad_id = tokenizer.cls_token_id, tokenizer.sep_token_id, tokenizer.pad_token_id
    encode = lambda texts: tokenizer(texts, add_special_tokens=False, truncation=False, padding=False).encodings

    # Product side: title words of every product, and the title-less alternate row.
    cached_catalog = np.load(args.tokens / args.base_variant / "catalog.npy", allow_pickle=False)
    catalog_lengths = np.load(args.tokens / args.base_variant / "catalog_lengths.npy", allow_pickle=False)
    title_words, alternate = [], np.full_like(cached_catalog, pad_id)
    alternate_lengths, kept_original = np.empty(len(catalog), dtype=np.int32), 0
    for start in range(0, len(catalog), 512):
        batch = catalog[start:start + 512]
        titles = encode([clean_for_encoder(item["title"]) for item in batch])
        rest = encode([clean_for_encoder(combine_metadata({**item, "title": None})) for item in batch])
        full = encode([clean_for_encoder(combine_metadata(item)) for item in batch[:1]])[0].ids
        first = [cls_id] + full[:maximum - 2] + [sep_id]
        if cached_catalog[start, :len(first)].tolist() != first or catalog_lengths[start] != len(first):
            raise ValueError("Catalog tokenization does not reproduce the cached row")
        for i, (title, body) in enumerate(zip(titles, rest)):
            title_words.append(frozenset(word for word, _ in words_of(title, pieces) if word.isalnum()))
            if body.ids:
                packed = [cls_id] + body.ids[:maximum - 2] + [sep_id]
            else:
                packed, kept_original = cached_catalog[start + i, :catalog_lengths[start + i]].tolist(), kept_original + 1
            alternate[start + i, :len(packed)] = packed
            alternate_lengths[start + i] = len(packed)
    frequency = Counter(word for words in title_words for word in words)
    limit = args.df_share * len(catalog)
    cues = [frozenset(word for word in words if frequency[word] < limit) for words in title_words]

    # Query side: remove the gold product's distinctive title words from each review, then pack like the cached row.
    positions = {item["item_id"]: i for i, item in enumerate(catalog)}
    train_rows = np.load(args.base / "train_query_rows.npy", allow_pickle=False).astype(np.int64)
    token_row = {qid: i for i, qid in enumerate(manifest["query_ids"])}
    if [token_row[row["query_id"]] for row in training] != train_rows.tolist():
        raise ValueError("Training rows of the base folder differ from the frozen split")
    cached = np.load(args.tokens / args.base_variant / "queries.npy", allow_pickle=False)
    cached_lengths = np.load(args.tokens / args.base_variant / "queries_lengths.npy", allow_pickle=False)
    masked = np.full((len(training), maximum), pad_id, dtype=np.int32)
    masked_lengths = np.empty(len(training), dtype=np.int32)
    present_before, removed_tokens, changed = np.zeros(len(training), dtype=np.int64), np.zeros(len(training), dtype=np.int64), 0
    cue_counts = np.asarray([len(cues[positions[row["item_id"]]]) for row in training])
    for start in range(0, len(training), 256):
        batch = training[start:start + 256]
        encodings = encode([clean_for_encoder(review["text"]) for row in batch for review in row["reviews"]])
        for i, row in enumerate(batch):
            reviews = encodings[5 * i:5 * i + 5]
            original = pack_reviews([review.ids for review in reviews], maximum, cls_id, sep_id, "balanced5")
            cache_row = train_rows[start + i]
            if cached_lengths[cache_row] != len(original) or cached[cache_row, :len(original)].tolist() != original:
                raise ValueError("Review tokenization does not reproduce the cached row")
            cue, found, kept = cues[positions[row["item_id"]]], set(), []
            for review in reviews:
                drop = set()
                for word, where in words_of(review, pieces):
                    if word in cue:
                        found.add(word)
                        drop.update(where)
                kept.append([token for position, token in enumerate(review.ids) if position not in drop])
                removed_tokens[start + i] += len(drop)
            packed = pack_reviews(kept, maximum, cls_id, sep_id, "balanced5")
            masked[start + i, :len(packed)] = packed
            masked_lengths[start + i] = len(packed)
            present_before[start + i] = len(found)
            changed += packed != original

    def supplement(folder, group, base_rows, extra, extra_lengths, base_lengths, mode):
        folder.mkdir()
        np.save(folder / f"{group}.npy", np.concatenate([base_rows, extra]), allow_pickle=False)
        np.save(folder / f"{group}_lengths.npy", np.concatenate([base_lengths, extra_lengths]).astype(np.int32), allow_pickle=False)
        record = {"kind": "masking_supplement", "variant": folder.name, "base_variant": args.base_variant, "group": group, "max_length": maximum, "review_mode": mode,
                  "empty_length": 6, "base_cache_identity": manifest["cache_identity"], "base_rows": int(len(base_rows)), "alternate_rows": int(len(extra)),
                  "files": {f"{group}{suffix}.npy": sha256_file(folder / f"{group}{suffix}.npy") for suffix in ("", "_lengths")},
                  "privacy": "Token IDs are reversible review-derived private data; never include this cache in public source archives or LLM inputs"}
        write_json(folder / "supplement.json", record)
        return record

    query_record = supplement(query_dir, "queries", cached, masked, masked_lengths, cached_lengths,
                              "cached rows unchanged, then one row per training query with its gold product's distinctive title words removed")
    catalog_record = supplement(catalog_dir, "catalog", cached_catalog, alternate, alternate_lengths, catalog_lengths,
                                "cached rows unchanged, then one row per product without its title (row = product row + base_rows)")
    args.output.mkdir(parents=True)
    for path in sorted(args.base.glob("*.npy")):
        shutil.copyfile(path, args.output / path.name)
    np.save(args.output / "train_alt_query_rows.npy", (len(cached) + np.arange(len(training))).astype(np.int32), allow_pickle=False)
    files = sorted(path.name for path in args.output.glob("*.npy"))
    gate = {"training_queries": len(training), "distinctive_title_words_per_gold_mean": round(float(cue_counts.mean()), 2),
            "distinctive_words_in_reviews_mean": round(float(present_before.mean()), 2),
            "queries_with_no_distinctive_word_in_reviews_before": int((present_before == 0).sum()),
            "queries_changed_by_masking": int(changed), "tokens_removed_per_changed_query_mean": round(float(removed_tokens[removed_tokens > 0].mean()), 1),
            "products": len(catalog), "products_with_no_text_besides_title": int(kept_original),
            "title_less_rows_filling_the_window": int((alternate_lengths == maximum).sum()), "original_rows_filling_the_window": int((catalog_lengths == maximum).sum())}
    result = {**{k: base[k] for k in ("data", "token_cache_identity", "candidate_depth", "negative_pool", "privacy")}, "kind": "cross_encoder_inputs_masking", "complete": True,
              "query_variant": query_dir.name, "product_variant": catalog_dir.name,
              "supplement_sha256": {query_dir.name: sha256_file(query_dir / "supplement.json"), catalog_dir.name: sha256_file(catalog_dir / "supplement.json")},
              "product_alt_offset": catalog_record["base_rows"], "df_share": args.df_share, "gate": gate,
              "train": "base training rows unchanged; train_alt_query_rows[i] is the masked row of training query i; a product's title-less row is its row + product_alt_offset",
              "dev_test": "copied unchanged from the base folder", "sources": {"base_preparation_manifest_sha256": sha256_file(args.base / "preparation_manifest.json")},
              "counts": {n[:-4]: list(np.load(args.output / n, mmap_mode="r").shape) for n in files}, "artifact_sha256": {n: sha256_file(args.output / n) for n in files}}
    write_json(args.output / "preparation_manifest.json", result)
    print(gate, query_record["alternate_rows"], flush=True)


if __name__ == "__main__":
    main()
