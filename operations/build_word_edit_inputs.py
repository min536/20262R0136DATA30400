"""Contextual word replacement or insertion for training reviews, done with the pinned BERT's own masked-language head.

Every training query gets one alternate row made from its cached window (the input the cross-encoder sees):

  --mode swap     a share (--rate) of the eligible words is masked and each is replaced by a word the model predicts there,
                  sampled from its --top-k predictions without the original word. Eligible = a whole word that is one
                  alphabetic vocabulary token, so one token is replaced by one token and the length does not change.
  --mode insert   a mask is inserted before a share (--rate) of the words and filled the same way (the original is not
                  excluded, nothing is removed). The longer reviews are packed again with the cached rule (balanced5 window).

No new model or external resource: the weights are those of caches/bert_base_86b5e093. Only training reviews are edited; the
gold product is used only to count how often an edit removes or adds one of its title words. DEV and test inputs are not touched.
Printed output is counts and shares only: no text and no token IDs.

  <tokens>/<variant>_ws or _wi/   queries.npy = cached rows, then one edited row per training query; supplement.json
  <output>/                        the base folder's arrays unchanged plus train_alt_query_rows.npy

  PYTHONPATH=src HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 .venv-neural/bin/python operations/build_word_edit_inputs.py --mode swap \
      --data-dir ../project_release --baseline runs/bm25_baseline_20261028 --output prepared/ce_20261117_wordswap
"""

import argparse
from collections import Counter
from pathlib import Path
import shutil

import numpy as np

from build_masked_inputs import words_of
from reviewmatch.artifacts import write_json
from reviewmatch.aws_queue import preparation_binding
from reviewmatch.batching import pack_reviews
from reviewmatch.data import sha256_file
from reviewmatch.preparation import load_frozen
from reviewmatch.text import clean_for_encoder
from reviewmatch.token_cache import validate_model, verify_tokens

SUFFIX = {"swap": "ws", "insert": "wi"}


def chosen(rng, positions, rate):
    """A seeded sample of round(rate * n) positions, at least one when any exists, in ascending order."""
    if not len(positions):
        return np.empty(0, dtype=np.int64)
    return np.sort(rng.choice(positions, size=min(len(positions), max(1, round(rate * len(positions)))), replace=False))


def split_reviews(tokens, sep_id):
    """[CLS] r1 [SEP] ... r5 [SEP] -> the five review token lists."""
    reviews, current = [], []
    for token in tokens[1:]:
        if token == sep_id:
            reviews.append(current)
            current = []
        else:
            current.append(token)
    if current or len(reviews) != 5:
        raise ValueError("A query window is not five reviews closed by separators")
    return reviews


def main():
    import torch
    from transformers import AutoModelForMaskedLM, AutoTokenizer

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--mode", choices=sorted(SUFFIX), required=True)
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--baseline", required=True)
    parser.add_argument("--tokens", type=Path, default=Path("prepared/tokens_20261102_clean"))
    parser.add_argument("--model-dir", type=Path, default=Path("caches/bert_base_86b5e093"))
    parser.add_argument("--base", type=Path, default=Path("prepared/ce_20261106_d100"))
    parser.add_argument("--base-variant", default="balanced256")
    parser.add_argument("--rate", type=float, default=0.15)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--df-share", type=float, default=0.01)
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--rows", type=int, default=0, help="Edit only the first N training queries and write nothing (gate on a sample)")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    manifest, base = verify_tokens(args.tokens), preparation_binding(args.base)
    if validate_model(args.model_dir)["files"] != manifest["model"]["files"] or base["token_cache_identity"] != manifest["cache_identity"]:
        raise ValueError("Tokenizer or base inputs belong to a different token cache")
    query_dir = args.tokens / f"{args.base_variant}_{SUFFIX[args.mode]}"
    if not args.rows and (query_dir.exists() or args.output.exists()):
        raise FileExistsError("The supplement or the output folder already exists")
    dataset, _, training, _ = load_frozen(args.data_dir, args.baseline)
    catalog = dataset.catalog
    maximum = next(v["max_length"] for v in manifest["variants"] if v["id"] == args.base_variant)
    tokenizer = AutoTokenizer.from_pretrained(str(args.model_dir), local_files_only=True, trust_remote_code=False)
    tokenizer.model_max_length = 10 ** 9
    pieces = tokenizer.convert_ids_to_tokens(list(range(tokenizer.vocab_size)))
    cls_id, sep_id, pad_id, mask_id = tokenizer.cls_token_id, tokenizer.sep_token_id, tokenizer.pad_token_id, tokenizer.mask_token_id
    allowed = np.asarray([piece.isascii() and piece.isalpha() for piece in pieces])
    continuation = np.asarray([piece.startswith("##") for piece in pieces])

    # Title words of every product (same rule as the masking builder), to count edits that touch the gold product's words.
    title_words = []
    for start in range(0, len(catalog), 512):
        encodings = tokenizer([clean_for_encoder(item["title"]) for item in catalog[start:start + 512]], add_special_tokens=False, truncation=False, padding=False).encodings
        title_words.extend(frozenset(word for word, _ in words_of(encoding, pieces) if word.isalnum()) for encoding in encodings)
    frequency = Counter(word for words in title_words for word in words)
    positions = {item["item_id"]: i for i, item in enumerate(catalog)}

    train_rows = np.load(args.base / "train_query_rows.npy", allow_pickle=False).astype(np.int64)
    token_row = {qid: i for i, qid in enumerate(manifest["query_ids"])}
    if [token_row[row["query_id"]] for row in training] != train_rows.tolist():
        raise ValueError("Training rows of the base folder differ from the frozen split")
    cached = np.load(args.tokens / args.base_variant / "queries.npy", allow_pickle=False)
    cached_lengths = np.load(args.tokens / args.base_variant / "queries_lengths.npy", allow_pickle=False)
    count = args.rows or len(training)
    device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    model = AutoModelForMaskedLM.from_pretrained(str(args.model_dir), local_files_only=True, trust_remote_code=False).eval().to(device)

    edited = np.full((count, maximum), pad_id, dtype=np.int32)
    edited_lengths = np.empty(count, dtype=np.int32)
    totals = Counter()
    new_tokens = Counter()
    for start in range(0, count, args.batch):
        inputs, slots, originals = [], [], []
        for i in range(start, min(start + args.batch, count)):
            row = cached[train_rows[i], :cached_lengths[train_rows[i]]].astype(np.int64)
            rng = np.random.default_rng([args.seed, int(train_rows[i])])
            word_start = ~continuation[row]
            word_start[0] = False
            if args.mode == "swap":
                single = word_start & allowed[row] & np.append(~continuation[row[1:]], True)
                picked = chosen(rng, np.flatnonzero(single), args.rate)
                originals.append(row[picked])
                row = row.copy()
                row[picked] = mask_id
                slots.append(picked)
                totals["eligible_words"] += int(single.sum())
            else:
                picked = chosen(rng, np.flatnonzero(word_start), args.rate)  # a mask goes in front of each picked word (or separator)
                originals.append(np.full(len(picked), -1))
                row = np.insert(row, picked, mask_id)
                slots.append(picked + np.arange(len(picked)))
                totals["eligible_words"] += int(word_start.sum())
            inputs.append(row)
        width = max(len(row) for row in inputs)
        ids = np.full((len(inputs), width), pad_id, dtype=np.int64)
        for j, row in enumerate(inputs):
            ids[j, :len(row)] = row
        tensor = torch.from_numpy(ids).to(device)
        with torch.no_grad():
            logits = model(input_ids=tensor, attention_mask=(tensor != pad_id).long()).logits
        for j, (row, where, original) in enumerate(zip(inputs, slots, originals)):
            i = start + j
            rng = np.random.default_rng([args.seed, int(train_rows[i]), 1])
            gold = positions[training[i]["item_id"]]
            gold_words = title_words[gold]
            cue = {word for word in gold_words if frequency[word] < args.df_share * len(catalog)}
            if len(where):
                scores = logits[j, torch.from_numpy(where).to(device)].float().cpu().numpy()
                if args.mode == "swap":
                    totals["top1_is_original"] += int((scores.argmax(axis=1) == original).sum())
                    scores[np.arange(len(where)), original] = -np.inf
                scores[:, ~allowed] = -np.inf
                top = np.argpartition(-scores, args.top_k, axis=1)[:, :args.top_k]
                for slot, candidates, values, before in zip(where, top, np.take_along_axis(scores, top, axis=1), original):
                    weights = np.exp(values - values.max())
                    token = int(rng.choice(candidates, p=weights / weights.sum()))
                    row[slot] = token
                    new_tokens[token] += 1
                    totals["edits"] += 1
                    totals["new_word_in_gold_title"] += pieces[token] in gold_words
                    totals["new_word_is_gold_distinctive"] += pieces[token] in cue
                    if before >= 0:
                        totals["old_word_in_gold_title"] += pieces[before] in gold_words
                        totals["old_word_is_gold_distinctive"] += pieces[before] in cue
            packed = pack_reviews(split_reviews(row.tolist(), sep_id), maximum, cls_id, sep_id, "balanced5")
            if args.mode == "swap" and packed != row.tolist():
                raise ValueError("A replacement changed the window layout")
            before_row = cached[train_rows[i], :cached_lengths[train_rows[i]]]
            totals["queries_changed"] += len(packed) != len(before_row) or packed != before_row.tolist()
            totals["original_tokens_pushed_out"] += len(row) - len(packed)
            totals["window_tokens"] += len(before_row)
            edited[i, :len(packed)] = packed
            edited_lengths[i] = len(packed)
        if start % (args.batch * 50) == 0:
            print(f"{start}/{count}", flush=True)

    ranked = [n for _, n in new_tokens.most_common()]
    edits = max(totals["edits"], 1)
    gate = {"mode": args.mode, "training_queries": count, "rate": args.rate, "top_k": args.top_k, "seed": args.seed, "device": device,
            "eligible_words_per_query_mean": round(totals["eligible_words"] / count, 1), "edits_per_query_mean": round(totals["edits"] / count, 1),
            "edits_share_of_window_tokens": round(totals["edits"] / totals["window_tokens"], 4), "queries_changed": int(totals["queries_changed"]),
            "distinct_new_words": len(ranked), "share_of_edits_by_20_most_used_new_words": round(sum(ranked[:20]) / edits, 4),
            "new_word_in_gold_title_share": round(totals["new_word_in_gold_title"] / edits, 4),
            "new_word_is_gold_distinctive_title_word_share": round(totals["new_word_is_gold_distinctive"] / edits, 4),
            "original_tokens_pushed_out_per_query_mean": round(totals["original_tokens_pushed_out"] / count, 1)}
    if args.mode == "swap":
        gate.update({"model_top1_equals_original_share": round(totals["top1_is_original"] / edits, 4),
                     "old_word_in_gold_title_share": round(totals["old_word_in_gold_title"] / edits, 4),
                     "old_word_is_gold_distinctive_title_word_share": round(totals["old_word_is_gold_distinctive"] / edits, 4)})
    print(gate, flush=True)
    if args.rows:
        return

    query_dir.mkdir()
    np.save(query_dir / "queries.npy", np.concatenate([cached, edited]), allow_pickle=False)
    np.save(query_dir / "queries_lengths.npy", np.concatenate([cached_lengths, edited_lengths]).astype(np.int32), allow_pickle=False)
    record = {"kind": "word_edit_supplement", "variant": query_dir.name, "base_variant": args.base_variant, "group": "queries", "max_length": maximum,
              "review_mode": f"cached rows unchanged, then one row per training query edited by masked-language {args.mode} (rate {args.rate}, top {args.top_k}, seed {args.seed})",
              "empty_length": 6, "base_cache_identity": manifest["cache_identity"], "base_rows": int(len(cached)), "alternate_rows": int(len(edited)),
              "files": {f"queries{suffix}.npy": sha256_file(query_dir / f"queries{suffix}.npy") for suffix in ("", "_lengths")},
              "privacy": "Token IDs are reversible review-derived private data; never include this cache in public source archives or LLM inputs"}
    write_json(query_dir / "supplement.json", record)
    args.output.mkdir(parents=True)
    for path in sorted(args.base.glob("*.npy")):
        shutil.copyfile(path, args.output / path.name)
    np.save(args.output / "train_alt_query_rows.npy", (len(cached) + np.arange(len(training))).astype(np.int32), allow_pickle=False)
    files = sorted(path.name for path in args.output.glob("*.npy"))
    result = {**{k: base[k] for k in ("data", "token_cache_identity", "candidate_depth", "negative_pool", "privacy")}, "kind": "cross_encoder_inputs_word_edit", "complete": True,
              "query_variant": query_dir.name, "supplement_sha256": {query_dir.name: sha256_file(query_dir / "supplement.json")}, "gate": gate,
              "operation_sha256": sha256_file(__file__), "model_files": manifest["model"]["files"],
              "train": "base training rows unchanged; train_alt_query_rows[i] is the edited row of training query i",
              "dev_test": "copied unchanged from the base folder", "sources": {"base_preparation_manifest_sha256": sha256_file(args.base / "preparation_manifest.json")},
              "counts": {n[:-4]: list(np.load(args.output / n, mmap_mode="r").shape) for n in files}, "artifact_sha256": {n: sha256_file(args.output / n) for n in files}}
    write_json(args.output / "preparation_manifest.json", result)


if __name__ == "__main__":
    main()
