"""Cross-encoder training inputs with synthetic queries: a query-token supplement plus index arrays.

A synthetic query is the 5 synthetic reviews of one product (items.jsonl of operations/api_synthetic_reviews.py collect),
packed like a real query (balanced5 window); its gold product is that product. Its negative pool is built like a real
training query's: Stage 1 BM25F top-100 for the synthetic reviews with the gold product removed (first 99 kept). The
script first reruns that retrieval for real training queries and requires the saved Stage 1 candidates to come back.

  <supplement>/   queries.npy = the cached rows unchanged, then one row per synthetic query; supplement.json
  <output>/       train rows = synthetic queries first, then the base folder's training rows; DEV and test arrays copied

With --rows N a seeded sample of N products is used (2,000 updates at 16 queries need 32,000 rows = 16,000 real + 16,000
synthetic). No label chooses a product. Token IDs of real reviews stay private; synthetic reviews are LLM output.

  PYTHONPATH=src HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 .venv-neural/bin/python operations/build_synthetic_ce_inputs.py --items <collect>/items.jsonl \
      --data-dir ../project_release --baseline runs/bm25_baseline_20261028 --rows 16000 --supplement <folder>/balanced256_syn --output prepared/<new>
"""

import argparse
from pathlib import Path
import shutil
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from api_enrichment import read_jsonl  # noqa: E402

from reviewmatch.artifacts import read_json, write_json  # noqa: E402
from reviewmatch.aws_queue import preparation_binding  # noqa: E402
from reviewmatch.batching import pack_reviews  # noqa: E402
from reviewmatch.data import sha256_file  # noqa: E402
from reviewmatch.field_bm25 import FieldCounts, query_matrix, rank_queries  # noqa: E402
from reviewmatch.preparation import load_frozen  # noqa: E402
from reviewmatch.text import clean_for_encoder  # noqa: E402
from reviewmatch.token_cache import validate_model, verify_tokens  # noqa: E402

SEED, CHECK = 42, 256


def main():
    from transformers import AutoTokenizer

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--items", type=Path, required=True)
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--baseline", required=True)
    parser.add_argument("--tokens", type=Path, default=Path("prepared/tokens_20261102_clean"))
    parser.add_argument("--model-dir", type=Path, default=Path("caches/bert_base_86b5e093"))
    parser.add_argument("--base", type=Path, default=Path("prepared/ce_20261106_d100"))
    parser.add_argument("--stage1", type=Path, default=Path("runs/stage1_lexical_v3_20261104"))
    parser.add_argument("--base-variant", default="balanced256")
    parser.add_argument("--rows", type=int, help="seeded sample of this many synthetic queries; default: all collected products")
    parser.add_argument("--supplement", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.supplement.exists() or args.output.exists():
        raise FileExistsError("Supplement or output folder already exists")
    manifest, base = verify_tokens(args.tokens), preparation_binding(args.base)
    if validate_model(args.model_dir)["files"] != manifest["model"]["files"] or base["token_cache_identity"] != manifest["cache_identity"]:
        raise ValueError("Tokenizer or base inputs belong to a different token cache")
    dataset, _, training, _ = load_frozen(args.data_dir, args.baseline)
    item_ids = [item["item_id"] for item in dataset.catalog]
    positions = {item_id: i for i, item_id in enumerate(item_ids)}
    token_row = {item_id: i for i, item_id in enumerate(manifest["catalog_ids"])}
    to_token = np.asarray([token_row[item_id] for item_id in item_ids], dtype=np.int64)
    train_gold = {row["item_id"] for row in training}
    items = sorted(read_jsonl(args.items), key=lambda item: item["item_id"])
    if len({item["item_id"] for item in items}) != len(items) or any(item["item_id"] not in positions or item["item_id"] in train_gold or len(item["reviews"]) != 5 for item in items):
        raise ValueError("Items must be distinct catalog products outside the training gold set, with five reviews each")
    if args.rows:
        if args.rows > len(items):
            raise ValueError("Fewer collected products than --rows")
        items = [items[i] for i in np.sort(np.random.default_rng(SEED).permutation(len(items))[:args.rows])]
    instances = [{"reviews": [{"text": text} for text in item["reviews"]]} for item in items]
    gold = np.asarray([positions[item["item_id"]] for item in items])

    # Stage 1 BM25F, the setting that produced the saved training candidates; checked on real training queries first.
    depth = base["negative_pool"] + 1
    setting = read_json(args.stage1 / "selection.json")["selected"]["setting"]
    counts = FieldCounts(dataset.catalog)
    weights = counts.weights(setting)
    if read_json(args.stage1 / "candidates_train_query_ids.json") != [row["query_id"] for row in training]:
        raise ValueError("Stage 1 train candidates use a different query order")
    saved = np.load(args.stage1 / "candidates_top200_train.npy", allow_pickle=False)[:CHECK, :depth]
    _, again = rank_queries(query_matrix(training[:CHECK], counts.vocabulary, setting["query_mode"]), weights, counts.tie_rank, top_k=depth)
    if not np.array_equal(again, saved):
        raise ValueError("Stage 1 retrieval does not reproduce the saved training candidates")
    ranks, top = rank_queries(query_matrix(instances, counts.vocabulary, setting["query_mode"]), weights, counts.tie_rank, gold, top_k=depth)
    pool = np.full((len(items), depth - 1), -1, dtype=np.int64)
    for i, (row, target) in enumerate(zip(top.astype(np.int64), gold)):
        kept = row[row != target][:depth - 1]
        pool[i, :len(kept)] = to_token[kept]

    maximum = next(v["max_length"] for v in manifest["variants"] if v["id"] == args.base_variant)
    tokenizer = AutoTokenizer.from_pretrained(str(args.model_dir), local_files_only=True, trust_remote_code=False)
    tokenizer.model_max_length = 10 ** 9
    cached = np.load(args.tokens / args.base_variant / "queries.npy", allow_pickle=False)
    cached_lengths = np.load(args.tokens / args.base_variant / "queries_lengths.npy", allow_pickle=False)
    rows = np.full((len(items), maximum), tokenizer.pad_token_id, dtype=np.int32)
    lengths = np.empty(len(items), dtype=np.int32)
    for start in range(0, len(items), 256):
        batch = items[start:start + 256]
        encoded = tokenizer([clean_for_encoder(text) for item in batch for text in item["reviews"]], add_special_tokens=False, truncation=False, padding=False)["input_ids"]
        for i in range(len(batch)):
            packed = pack_reviews(encoded[5 * i:5 * i + 5], maximum, tokenizer.cls_token_id, tokenizer.sep_token_id, "balanced5")
            rows[start + i, :len(packed)] = packed
            lengths[start + i] = len(packed)
    name = args.supplement.name
    args.supplement.mkdir(parents=True)
    np.save(args.supplement / "queries.npy", np.concatenate([cached, rows]), allow_pickle=False)
    np.save(args.supplement / "queries_lengths.npy", np.concatenate([cached_lengths, lengths]).astype(np.int32), allow_pickle=False)
    supplement = {"kind": "synthetic_query_supplement", "variant": name, "base_variant": args.base_variant, "max_length": maximum,
                  "review_mode": "cached rows unchanged, then one synthetic query (5 synthetic reviews, balanced5 window) per product", "empty_length": 6,
                  "base_cache_identity": manifest["cache_identity"], "base_rows": int(len(cached)), "synthetic_rows": int(len(rows)), "items_sha256": sha256_file(args.items),
                  "files": {n: sha256_file(args.supplement / n) for n in ("queries.npy", "queries_lengths.npy")},
                  "privacy": "The cached rows are review-derived private token IDs; never include this file in public source archives or LLM inputs"}
    write_json(args.supplement / "supplement.json", supplement)
    args.output.mkdir(parents=True)
    old = {n: np.load(args.base / f"{n}.npy", allow_pickle=False) for n in ("train_query_rows", "train_gold_rows", "train_negative_pool")}
    np.save(args.output / "train_query_rows.npy", np.concatenate([len(cached) + np.arange(len(rows)), old["train_query_rows"]]).astype(old["train_query_rows"].dtype), allow_pickle=False)
    np.save(args.output / "train_gold_rows.npy", np.concatenate([to_token[gold], old["train_gold_rows"]]).astype(old["train_gold_rows"].dtype), allow_pickle=False)
    np.save(args.output / "train_negative_pool.npy", np.concatenate([pool, old["train_negative_pool"]]).astype(old["train_negative_pool"].dtype), allow_pickle=False)
    for n in ("dev_query_rows", "dev_candidate_rows", "dev_gold_rows", "test_query_rows", "test_candidate_rows"):
        shutil.copyfile(args.base / f"{n}.npy", args.output / f"{n}.npy")
    files = sorted(path.name for path in args.output.glob("*.npy"))
    checks = {"synthetic_queries": len(items), "stage1_gold_in_top_100": int((ranks <= depth).sum()), "stage1_gold_rank_1": int((ranks == 1).sum()),
              "negative_pool_min_valid": int((pool >= 0).sum(axis=1).min()), "query_tokens_mean": round(float(lengths.mean()), 1),
              "queries_filling_the_window": int((lengths == maximum).sum()), "stage1_reproduced_on_real_queries": CHECK}
    result = {**{k: base[k] for k in ("data", "token_cache_identity", "candidate_depth", "negative_pool", "privacy")}, "kind": "cross_encoder_inputs_synthetic_queries", "complete": True,
              "query_variant": name, "supplement_sha256": sha256_file(args.supplement / "supplement.json"),
              "train": "synthetic queries first (gold = their product, pool = Stage 1 BM25F top-100 minus gold), then the base folder's training rows unchanged",
              "dev_test": "copied unchanged from the base folder", "synthetic_checks": checks,
              "sources": {"base_preparation_manifest_sha256": sha256_file(args.base / "preparation_manifest.json"), "items_sha256": sha256_file(args.items),
                          "stage1_selection_sha256": sha256_file(args.stage1 / "selection.json"), "sample_seed": SEED if args.rows else None},
              "counts": {n[:-4]: list(np.load(args.output / n, mmap_mode="r").shape) for n in files},
              "artifact_sha256": {n: sha256_file(args.output / n) for n in files}}
    write_json(args.output / "preparation_manifest.json", result)
    print({**checks, "train_rows": result["counts"]["train_query_rows"]}, flush=True)


if __name__ == "__main__":
    main()
