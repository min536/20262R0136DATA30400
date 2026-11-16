"""Training views made of 3 of a query's 5 reviews: a query-token supplement plus cross-encoder training inputs.

For every training-split query one 3-review view is added: the 3-review subset whose window holds the most tokens that lie
outside the 5-review window (ties: seeded draw per query). The window is dealt over the kept reviews one token at a time,
like the cached balanced5 packing. No label is used to choose a view. DEV and test inputs are not touched.

  tokens/<variant>_v3/   queries.npy = the cached rows unchanged, then one view row per training query; supplement.json
  <output>/              train rows interleaved (original, its view, ...), gold and negative pool repeated for the view;
                         DEV and test arrays copied from the base folder

Token IDs are review-derived private data, like the base cache.

  PYTHONPATH=src HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 .venv-neural/bin/python operations/build_review_views.py --data-dir ../project_release \
      --tokens prepared/tokens_20261102_clean --model-dir caches/bert_base_86b5e093 --base prepared/ce_20261106_d100 --output prepared/ce_20261116_views3
"""

import argparse
from itertools import combinations
from pathlib import Path
import shutil
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from review_subset_gate import subset_quotas  # noqa: E402

from reviewmatch.artifacts import write_json  # noqa: E402
from reviewmatch.aws_queue import preparation_binding  # noqa: E402
from reviewmatch.batching import balanced_quotas, pack_reviews  # noqa: E402
from reviewmatch.data import load_dataset, sha256_file  # noqa: E402
from reviewmatch.text import clean_for_encoder  # noqa: E402
from reviewmatch.token_cache import validate_model, verify_tokens  # noqa: E402

KEEP, SEED = 3, 42


def main():
    from transformers import AutoTokenizer

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--tokens", type=Path, required=True)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--base-variant", default="balanced256")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    manifest = verify_tokens(args.tokens)
    if validate_model(args.model_dir)["files"] != manifest["model"]["files"]:
        raise ValueError("Tokenizer files differ from those the cache was built with")
    base = preparation_binding(args.base)
    if base["token_cache_identity"] != manifest["cache_identity"]:
        raise ValueError("Base inputs belong to a different token cache")
    maximum = next(v["max_length"] for v in manifest["variants"] if v["id"] == args.base_variant)
    name = f"{args.base_variant}_v{KEEP}"
    supplement_dir = args.tokens / name
    if supplement_dir.exists() or args.output.exists():
        raise FileExistsError("Supplement or output folder already exists")
    queries = load_dataset(args.data_dir)
    queries = queries.train + queries.test
    if [row["query_id"] for row in queries] != manifest["query_ids"]:
        raise ValueError("Query order differs from the cache")
    train_rows = np.load(args.base / "train_query_rows.npy", allow_pickle=False).astype(np.int64)
    cached = np.load(args.tokens / args.base_variant / "queries.npy", allow_pickle=False)
    cached_lengths = np.load(args.tokens / args.base_variant / "queries_lengths.npy", allow_pickle=False)
    tokenizer = AutoTokenizer.from_pretrained(str(args.model_dir), local_files_only=True, trust_remote_code=False)
    tokenizer.model_max_length = 10 ** 9
    cls_id, sep_id = tokenizer.cls_token_id, tokenizer.sep_token_id
    views = np.full((len(train_rows), maximum), tokenizer.pad_token_id, dtype=np.int32)
    view_lengths = np.empty(len(train_rows), dtype=np.int32)
    new_tokens, with_new = np.empty(len(train_rows), dtype=np.int64), 0
    subsets = list(combinations(range(5), KEEP))
    for start in range(0, len(train_rows), 256):
        batch = train_rows[start:start + 256]
        encoded = tokenizer([clean_for_encoder(review["text"]) for row in batch for review in queries[row]["reviews"]],
                            add_special_tokens=False, truncation=False, padding=False)["input_ids"]
        for i, row in enumerate(batch):
            reviews = encoded[5 * i:5 * i + 5]
            first = pack_reviews(reviews, maximum, cls_id, sep_id, "balanced5")
            if len(first) != cached_lengths[row] or cached[row, :len(first)].tolist() != first:
                raise ValueError("The 5-review window does not reproduce the cached tokens")
            lengths, full = [len(tokens) for tokens in reviews], balanced_quotas(reviews, maximum)
            quotas = [subset_quotas(lengths, kept, maximum) for kept in subsets]
            gain = np.asarray([sum(q[j] - full[j] for j in kept) for q, kept in zip(quotas, subsets)])
            best = np.flatnonzero(gain == gain.max())
            choice = int(np.random.default_rng([SEED, int(row)]).choice(best))
            packed = [cls_id]
            for j in subsets[choice]:
                packed += reviews[j][:quotas[choice][j]] + [sep_id]
            if len(packed) > maximum:
                raise ValueError("View exceeds the window")
            views[start + i, :len(packed)] = packed
            view_lengths[start + i] = len(packed)
            new_tokens[start + i] = gain[choice]
            with_new += gain[choice] > 0
    supplement_dir.mkdir()
    np.save(supplement_dir / "queries.npy", np.concatenate([cached, views]), allow_pickle=False)
    np.save(supplement_dir / "queries_lengths.npy", np.concatenate([cached_lengths, view_lengths]).astype(np.int32), allow_pickle=False)
    supplement = {"kind": "review_subset_view_supplement", "variant": name, "base_variant": args.base_variant, "max_length": maximum,
                  "review_mode": f"cached rows unchanged, then one {KEEP}-review view per training query (most tokens outside the 5-review window; ties by seeded draw)",
                  "empty_length": 1 + KEEP, "base_cache_identity": manifest["cache_identity"], "base_rows": int(len(cached)), "view_rows": int(len(views)),
                  "views_with_new_tokens": int(with_new), "new_tokens_per_view_mean": round(float(new_tokens.mean()), 2), "seed": SEED,
                  "files": {n: sha256_file(supplement_dir / n) for n in ("queries.npy", "queries_lengths.npy")},
                  "privacy": "Token IDs are reversible review-derived private data; never include this cache in public source archives or LLM inputs"}
    write_json(supplement_dir / "supplement.json", supplement)
    args.output.mkdir(parents=True)
    interleave = lambda a, b: np.stack([a, b], axis=1).reshape((-1,) + a.shape[1:])
    gold, pool = (np.load(args.base / f"{n}.npy", allow_pickle=False) for n in ("train_gold_rows", "train_negative_pool"))
    np.save(args.output / "train_query_rows.npy", interleave(train_rows, len(cached) + np.arange(len(train_rows))).astype(train_rows.dtype), allow_pickle=False)
    np.save(args.output / "train_gold_rows.npy", interleave(gold, gold), allow_pickle=False)
    np.save(args.output / "train_negative_pool.npy", interleave(pool, pool), allow_pickle=False)
    for n in ("dev_query_rows", "dev_candidate_rows", "dev_gold_rows", "test_query_rows", "test_candidate_rows"):
        shutil.copyfile(args.base / f"{n}.npy", args.output / f"{n}.npy")
    files = sorted(path.name for path in args.output.glob("*.npy"))
    result = {**{k: base[k] for k in ("data", "token_cache_identity", "candidate_depth", "negative_pool", "privacy")}, "kind": "cross_encoder_inputs_review_views", "complete": True,
              "query_variant": name, "supplement_sha256": sha256_file(supplement_dir / "supplement.json"),
              "train": f"rows 2i = training query i of the base folder, rows 2i+1 = its {KEEP}-review view with the same gold product and negative pool",
              "dev_test": "copied unchanged from the base folder (5-review inputs)",
              "sources": {"base_preparation_manifest_sha256": sha256_file(args.base / "preparation_manifest.json")},
              "counts": {n[:-4]: list(np.load(args.output / n, mmap_mode="r").shape) for n in files},
              "artifact_sha256": {n: sha256_file(args.output / n) for n in files}}
    write_json(args.output / "preparation_manifest.json", result)
    print({"variant": name, "view_rows": len(views), "views_with_new_tokens": int(with_new), "new_tokens_per_view_mean": supplement["new_tokens_per_view_mean"],
           "train_rows": result["counts"]["train_query_rows"]}, flush=True)


if __name__ == "__main__":
    main()
