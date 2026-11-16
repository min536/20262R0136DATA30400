"""Review-subset-view gate: how different is a training view built from 3 or 4 of a query's 5 reviews from the 5-review view?

For every training-split query the five reviews are tokenized locally (same cleaning and tokenizer as the token cache; the
5-review packing must equal the cached balanced256 row). A subset view deals the window out over the kept reviews only
(same one-token-at-a-time rule), so a kept review can reach further into its text. Per view the script counts the tokens
that lie outside the 5-review window ("new") and reports aggregates. Outputs are counts and shares only: no text, no token IDs.
Nothing is trained, scored, submitted or sent.

  PYTHONPATH=src HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 .venv-neural/bin/python operations/review_subset_gate.py \
      --data-dir ../project_release --baseline runs/bm25_baseline_20261028 --output runs/review_subset_gate_20261116
"""

import argparse
from itertools import combinations
from pathlib import Path

import numpy as np

from reviewmatch.artifacts import read_json, write_json
from reviewmatch.batching import balanced_quotas, pack_reviews
from reviewmatch.data import sha256_file
from reviewmatch.preparation import load_frozen
from reviewmatch.text import clean_for_encoder
from reviewmatch.token_cache import validate_model, verify_tokens


def subset_quotas(lengths, kept, max_length):
    """balanced_quotas over the kept reviews only: max_length - (1 + len(kept)) positions dealt one at a time."""
    budget = max_length - 1 - len(kept)
    quotas = dict.fromkeys(kept, 0)
    while budget and any(quotas[i] < lengths[i] for i in kept):
        for i in kept:
            if budget and quotas[i] < lengths[i]:
                quotas[i] += 1
                budget -= 1
    return quotas


def describe(values):
    values = np.asarray(values, dtype=np.float64)
    return {"views": len(values), "mean": round(float(values.mean()), 4), "quantiles_10_50_90": [round(float(v), 4) for v in np.quantile(values, [0.1, 0.5, 0.9])],
            "share_zero": round(float((values == 0).mean()), 4), "share_at_least_0.10": round(float((values >= 0.10).mean()), 4),
            "share_at_least_0.25": round(float((values >= 0.25).mean()), 4)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--baseline", required=True)
    parser.add_argument("--tokens", type=Path, default=Path("prepared/tokens_20261102_clean"))
    parser.add_argument("--variant", default="balanced256")
    parser.add_argument("--model-dir", type=Path, default=Path("caches/bert_base_86b5e093"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    from transformers import AutoTokenizer
    dataset, _, train, _ = load_frozen(args.data_dir, args.baseline)
    manifest = verify_tokens(args.tokens)
    validate_model(args.model_dir)
    maximum = next(v["max_length"] for v in manifest["variants"] if v["id"] == args.variant)
    token_row = {qid: i for i, qid in enumerate(manifest["query_ids"])}
    cached = np.load(args.tokens / args.variant / "queries.npy", mmap_mode="r")
    cached_lengths = np.load(args.tokens / args.variant / "queries_lengths.npy")
    tokenizer = AutoTokenizer.from_pretrained(str(args.model_dir), local_files_only=True, trust_remote_code=False)
    tokenizer.model_max_length = 10 ** 9
    views = {4: list(combinations(range(5), 4)), 3: list(combinations(range(5), 3))}
    new_share = {4: [], 3: []}
    lost_share = {4: [], 3: []}  # share of the 5-review window's tokens that the view no longer holds (dropped reviews)
    recovered = {4: [], 3: [], "both": []}
    truncated_queries = 0
    cut_tokens_total = 0
    for start in range(0, len(train), 256):
        batch = train[start:start + 256]
        encoded = tokenizer([clean_for_encoder(review["text"]) for row in batch for review in row["reviews"]],
                            add_special_tokens=False, truncation=False, padding=False)["input_ids"]
        for i, row in enumerate(batch):
            reviews = encoded[5 * i:5 * i + 5]
            packed = pack_reviews(reviews, maximum, tokenizer.cls_token_id, tokenizer.sep_token_id, "balanced5")
            position = token_row[row["query_id"]]
            if cached_lengths[position] != len(packed) or cached[position, :len(packed)].tolist() != packed:
                raise ValueError("Local tokenization differs from the token cache")
            lengths = [len(tokens) for tokens in reviews]
            base = balanced_quotas(reviews, maximum)
            cut = sum(lengths) - sum(base)
            cut_tokens_total += cut
            truncated_queries += cut > 0
            reach = {size: list(base) for size in views}
            for size, subsets in views.items():
                for kept in subsets:
                    quotas = subset_quotas(lengths, kept, maximum)
                    body = sum(quotas.values())
                    new_share[size].append(sum(quotas[j] - base[j] for j in kept) / body if body else 0.0)
                    lost_share[size].append(sum(base[j] for j in range(5) if j not in kept) / sum(base) if sum(base) else 0.0)
                    for j in kept:
                        reach[size][j] = max(reach[size][j], quotas[j])
            if cut:
                both = [max(a, b) for a, b in zip(reach[4], reach[3])]
                for key, reached in ((4, reach[4]), (3, reach[3]), ("both", both)):
                    recovered[key].append((sum(reached) - sum(base)) / cut)
    summary = {"training_queries": len(train), "max_length": maximum, "queries_with_cut_reviews": int(truncated_queries),
               "cut_tokens_per_query_mean": round(cut_tokens_total / len(train), 1),
               "new_token_share_of_view": {"four_reviews_5_views": describe(new_share[4]), "three_reviews_10_views": describe(new_share[3])},
               "lost_share_of_original_window": {"four_reviews_5_views": describe(lost_share[4]), "three_reviews_10_views": describe(lost_share[3])},
               "share_of_cut_tokens_reached_by_views": {str(key): {"queries": len(values), "mean": round(float(np.mean(values)), 4),
                                                                   "quantiles_10_50_90": [round(float(v), 4) for v in np.quantile(values, [0.1, 0.5, 0.9])]}
                                                        for key, values in recovered.items()},
               "token_cache_identity": manifest["cache_identity"], "split_sha256": sha256_file(Path(args.baseline) / "split.json"),
               "operation_sha256": sha256_file(__file__),
               "scope": "Training-split reviews, tokenized locally. Counts and shares only. No training, scoring, submission or LLM API call."}
    args.output.mkdir(parents=True, exist_ok=False)
    write_json(args.output / "summary.json", summary)
    print(read_json(args.output / "summary.json"))


if __name__ == "__main__":
    main()
