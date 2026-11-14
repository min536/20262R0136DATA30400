"""Split the U50 DEV results by measurable conditions and compare failures with hits.

For every DEV query the same four measurements are taken, whatever its outcome (hit, rank failure, outside the 150 candidates):
variants of the gold product in the U50 top 10, distinctive gold-title words that the reviews contain but the 256-token review
window lost, the share of gold-title tokens found in the reviews, and where the gold product ranked. Thresholds and the order of
the exclusive categories come from the plan file and are fixed before the run. Hits are the control group.

    run        needs u50_dev.npz from `u50_feature_eval.py baseline`
    self-test  checks the pure helpers on synthetic data; reads no project data

Outputs are counts, shares, query IDs and hashes. No review text, token ID or product text is printed or written.
"""

import argparse
from collections import Counter
import hashlib
from pathlib import Path
import re
import time
import unicodedata

import numpy as np

OUTCOMES = ("hit", "rank_fail", "outside")
FLAGS = ("variant_confusion", "cue_truncated", "vocabulary_mismatch")
RESIDUAL = "cue_in_input_but_outranked"
RANK_BANDS = (("11_20", 11, 20), ("21_50", 21, 50), ("51_150", 51, 150))
_WORDS = re.compile(r"[^\W_]+", re.UNICODE)
_CJK = ((0x4E00, 0x9FFF), (0x3400, 0x4DBF), (0x20000, 0x2A6DF), (0x2A700, 0x2B73F), (0x2B740, 0x2B81F), (0x2B820, 0x2CEAF), (0xF900, 0xFAFF), (0x2F800, 0x2FA1F))


def bert_words(text):
    """Words of a text the way bert-base-uncased splits them before WordPiece (clean, pad CJK, lowercase, strip accents),
    reduced to their alphanumeric runs. `text` must already have passed clean_for_encoder."""
    chars = []
    for ch in text:
        code = ord(ch)
        if code == 0 or code == 0xFFFD or (unicodedata.category(ch).startswith("C") and ch not in "\t\n\r"):
            continue
        chars.append(f" {ch} " if code >= 0x3400 and any(low <= code <= high for low, high in _CJK) else ch)
    text = unicodedata.normalize("NFD", "".join(chars).lower())
    return _WORDS.findall("".join(ch for ch in text if unicodedata.category(ch) != "Mn"))


def window_words(token_ids, pieces, special, unknown):
    """Alphanumeric words inside one cached token row: WordPiece continuations (##) are joined back to their word.
    Returns the word set and how many [UNK] pieces the row holds (a word that became [UNK] cannot be recovered)."""
    words, current, unknown_count = [], None, 0
    for token in token_ids:
        token = int(token)
        if token in special:
            if current is not None:
                words.append(current)
            current = None
            continue
        if token == unknown:
            if current is not None:
                words.append(current)
            current, unknown_count = None, unknown_count + 1
            continue
        piece = pieces[token]
        if piece.startswith("##"):
            current = (current or "") + piece[2:]
        else:
            if current is not None:
                words.append(current)
            current = piece
    if current is not None:
        words.append(current)
    return {part for word in words for part in _WORDS.findall(word)}, unknown_count


def jaccard(a, b):
    union = len(a | b)
    return len(a & b) / union if union else 0.0


def flags_for(measures, thresholds, jaccard_column=None, minimum=None):
    column = measures["jaccard_grid"].index(thresholds["variant_title_jaccard"]) if jaccard_column is None else jaccard_column
    minimum = thresholds["variant_min_in_top10"] if minimum is None else minimum
    found, lost = measures["cue_in_reviews"], measures["cue_lost"]
    return {"variant_confusion": measures["variants_top10"][:, column] >= minimum,
            "cue_truncated": (lost >= 1) & (lost >= thresholds["cue_truncated_min_lost_share"] * found),
            "vocabulary_mismatch": measures["title_coverage"] < thresholds["vocabulary_mismatch_title_coverage_below"]}


def exclusive_category(flags, priority):
    """Index into priority of the first flag that holds; the last entry (the residual) when none holds."""
    category = np.full(len(next(iter(flags.values()))), len(priority) - 1, dtype=np.int64)
    for index in range(len(priority) - 2, -1, -1):
        category[flags[priority[index]]] = index
    return category


def membership_hash(query_ids):
    return hashlib.sha256("\n".join(sorted(query_ids)).encode()).hexdigest()


def summarize(measures, plan):
    thresholds, priority = plan["thresholds"], plan["priority"]
    if priority[-1] != RESIDUAL or sorted(priority[:-1]) != sorted(FLAGS):
        raise ValueError("Priority must list the three flags and end with the residual category")
    outcome, n = measures["outcome"], len(measures["outcome"])
    flags = flags_for(measures, thresholds)
    category = exclusive_category(flags, priority)
    groups = {name: outcome == index for index, name in enumerate(OUTCOMES)}
    share = lambda mask, group: float(mask[group].mean()) if group.any() else None

    def table(mask):
        row = {name: {"count": int((mask & group).sum()), "share": share(mask, group)} for name, group in groups.items()}
        hit, fail = row["hit"]["share"], row["rank_fail"]["share"]
        row["rank_fail_share_minus_hit_share"] = None if hit is None or fail is None else fail - hit
        return row

    summary = {"queries": n, "outcomes": {name: int(group.sum()) for name, group in groups.items()},
               "flags": {name: table(mask) for name, mask in flags.items()},
               "exclusive": {name: table(category == index) for index, name in enumerate(priority)},
               "flags_held_per_query": {str(count): table(sum(flags.values()) == count) for count in range(len(FLAGS) + 1)}}
    fail = groups["rank_fail"]
    summary["rank_fail_by_gold_rank"] = {band: {name: int((fail & (category == index) & (measures["rank"] >= low) & (measures["rank"] <= high)).sum())
                                                for index, name in enumerate(priority)} for band, low, high in RANK_BANDS}
    summary["rank_fail_by_fold"] = {str(fold): {name: int((fail & (category == index) & (measures["fold_of"] == fold)).sum()) for index, name in enumerate(priority)}
                                    for fold in sorted(set(measures["fold_of"].tolist()))}
    summary["rank_fail_membership_sha256"] = {name: membership_hash([measures["query_ids"][i] for i in np.flatnonzero(fail & (category == index))])
                                              for index, name in enumerate(priority)}
    summary["sensitivity_variant_confusion"] = {
        f"jaccard_{value}_min_{minimum}": table(flags_for(measures, thresholds, column, minimum)["variant_confusion"])
        for column, value in enumerate(measures["jaccard_grid"]) for minimum in plan["sensitivity"]["variant_min_in_top10"]}
    summary["other_measures"] = {
        "variants_above_gold_at_least_1": table(measures["variants_above_gold"] >= 1),
        "variants_in_150_candidates_at_least_2": table(measures["variants_in_candidates"] >= 2),
        "variants_in_catalog_at_least_2": table(measures["variants_in_catalog"] >= 2),
        "review_window_full": table(measures["window_full"]),
        "no_distinctive_title_word": table(measures["cue_words"] == 0),
        "no_distinctive_title_word_in_reviews": table((measures["cue_words"] > 0) & (measures["cue_in_reviews"] == 0)),
        "title_coverage_25_to_50_percent": table((measures["title_coverage"] >= 0.25) & (measures["title_coverage"] < 0.5)),
        "title_coverage_50_percent_or_more": table(measures["title_coverage"] >= 0.5)}
    return summary, category


def self_test():
    pieces = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "blue", "wid", "##get", "100", "##°", "x", "##l"]
    words, unknown = window_words([2, 4, 5, 6, 3, 7, 8, 1, 9, 10, 3, 0, 0], pieces, {0, 2, 3}, 1)
    assert words == {"blue", "widget", "100", "xl"} and unknown == 1, (words, unknown)
    assert bert_words("Café WIDGET_2 100° 中文") == ["cafe", "widget", "2", "100", "中", "文"]
    assert jaccard({"a", "b", "c"}, {"b", "c", "d"}) == 0.5 and jaccard(set(), set()) == 0.0
    plan = {"thresholds": {"variant_title_jaccard": 0.6, "variant_min_in_top10": 2, "cue_truncated_min_lost_share": 0.33,
                           "vocabulary_mismatch_title_coverage_below": 0.25},
            "priority": list(FLAGS) + [RESIDUAL], "sensitivity": {"variant_min_in_top10": [1, 2]}}
    measures = {"query_ids": [f"q{i}" for i in range(6)], "outcome": np.array([0, 0, 1, 1, 1, 2]), "rank": np.array([1, 9, 12, 30, 80, 151]),
                "fold_of": np.array([0, 1, 0, 1, 0, 1]), "jaccard_grid": [0.5, 0.6, 0.7],
                "variants_top10": np.array([[0, 0, 0], [3, 2, 1], [4, 3, 2], [1, 1, 0], [0, 0, 0], [0, 0, 0]]),
                "variants_above_gold": np.array([0, 1, 3, 1, 0, 0]), "variants_in_candidates": np.array([0, 2, 3, 1, 0, 0]),
                "variants_in_catalog": np.array([0, 2, 5, 1, 0, 0]), "cue_words": np.array([3, 3, 3, 3, 3, 0]),
                "cue_in_reviews": np.array([3, 3, 3, 3, 2, 0]), "cue_lost": np.array([0, 0, 2, 1, 0, 0]),
                "title_coverage": np.array([0.8, 0.6, 0.4, 0.3, 0.1, 0.0]), "window_full": np.array([False, False, True, True, False, False])}
    summary, category = summarize(measures, plan)
    assert category.tolist() == [3, 0, 0, 1, 2, 2], category.tolist()
    assert summary["outcomes"] == {"hit": 2, "rank_fail": 3, "outside": 1}
    assert summary["exclusive"]["variant_confusion"]["rank_fail"]["count"] == 1 and summary["exclusive"]["variant_confusion"]["hit"]["count"] == 1
    assert summary["exclusive"]["cue_truncated"]["rank_fail"]["count"] == 1 and summary["flags"]["cue_truncated"]["rank_fail"]["count"] == 2
    assert summary["exclusive"][RESIDUAL]["rank_fail"]["count"] == 0 and summary["exclusive"][RESIDUAL]["hit"]["count"] == 1
    assert summary["rank_fail_by_gold_rank"]["11_20"]["variant_confusion"] == 1 and summary["rank_fail_by_gold_rank"]["51_150"]["vocabulary_mismatch"] == 1
    assert summary["sensitivity_variant_confusion"]["jaccard_0.5_min_1"]["rank_fail"]["count"] == 2
    assert sum(sum(row.values()) for row in summary["rank_fail_by_fold"].values()) == 3
    print("self-test passed")


def run(args):
    from reviewmatch.artifacts import read_json, source_fingerprint, write_json
    from reviewmatch.data import sha256_file
    from reviewmatch.preparation import load_frozen
    from reviewmatch.text import clean_for_encoder, tokenize

    started = time.perf_counter()
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=False)
    plan = read_json(args.plan)
    thresholds = plan["thresholds"]
    grid = [float(value) for value in plan["sensitivity"]["variant_title_jaccard"]]
    if thresholds["variant_title_jaccard"] not in grid or thresholds["variant_min_in_top10"] not in plan["sensitivity"]["variant_min_in_top10"]:
        raise ValueError("The sensitivity grid must contain the primary thresholds")
    dataset, _, _, dev = load_frozen(args.data_dir, args.baseline)
    catalog = dataset.catalog
    with np.load(args.u50, allow_pickle=False) as saved:
        query_ids, fold_of = saved["query_ids"].tolist(), saved["fold_of"]
        candidates, gold, scores, ranks = saved["candidates"].astype(np.int64), saved["gold"].astype(np.int64), saved["scores"], saved["ranks"]
    if query_ids != [row["query_id"] for row in dev]:
        raise ValueError("u50_dev.npz does not follow the DEV query order")
    if [catalog[position]["item_id"] for position in gold.tolist()] != [row["item_id"] for row in dev]:
        raise ValueError("u50_dev.npz gold positions do not match the DEV gold products")
    width = candidates.shape[1]
    order = np.lexsort((np.broadcast_to(np.arange(width), scores.shape), -scores), axis=1)
    ordered = np.take_along_axis(candidates, order, axis=1)
    found = ordered == gold[:, None]
    if not np.array_equal(np.where(found.any(axis=1), found.argmax(axis=1) + 1, width + 1), ranks):
        raise ValueError("Saved scores do not reproduce the saved ranks")
    outcome = np.where(ranks <= 10, 0, np.where(ranks <= width, 1, 2))

    token_dir = Path(args.tokens)
    manifest = read_json(token_dir / "manifest.json")
    window = plan["window"]
    cache = token_dir / window["variant"] / "queries.npy"
    if manifest["dataset"] != dataset.manifest() or sha256_file(cache) != manifest["artifact_sha256"][f"{window['variant']}/queries.npy"]:
        raise ValueError("Token cache does not match the release or changed")
    token_row = {query_id: index for index, query_id in enumerate(manifest["query_ids"])}
    tokens = np.load(cache, mmap_mode="r")
    packed_lengths = np.load(token_dir / window["variant"] / "queries_lengths.npy")
    if tokens.shape[1] != window["max_length"]:
        raise ValueError("Token cache width differs from the plan window")
    pieces = Path(args.vocab).read_text(encoding="utf-8").split("\n")
    if sha256_file(args.vocab) != manifest["model"]["files"]["vocab.txt"]:
        raise ValueError("Vocabulary file is not the one the token cache was built with")
    special = {pieces.index("[PAD]"), pieces.index("[CLS]"), pieces.index("[SEP]")}
    unknown = pieces.index("[UNK]")

    title_tokens = [frozenset(tokenize(item["title"])) for item in catalog]
    store_key = [" ".join(tokenize(item["store"] or "")) for item in catalog]
    by_store = {}
    for position, key in enumerate(store_key):
        if key:
            by_store.setdefault(key, []).append(position)
    title_words = [frozenset(bert_words(clean_for_encoder(item["title"]))) for item in catalog]
    document_frequency = Counter(word for words in title_words for word in words)
    df_limit = thresholds["distinctive_title_df_share"] * len(catalog)
    print(f"Catalog prepared: {len(catalog)} titles, {len(by_store)} stores, {round(time.perf_counter() - started, 1)}s", flush=True)

    n = len(dev)
    measures = {"query_ids": query_ids, "outcome": outcome, "rank": ranks, "fold_of": fold_of, "jaccard_grid": grid,
                "variants_top10": np.zeros((n, len(grid)), dtype=np.int64)}
    for name in ("variants_above_gold", "variants_in_candidates", "variants_in_catalog", "cue_words", "cue_in_reviews", "cue_lost", "unknown_pieces"):
        measures[name] = np.zeros(n, dtype=np.int64)
    measures["title_coverage"] = np.zeros(n, dtype=np.float64)
    measures["window_full"] = np.zeros(n, dtype=bool)
    primary = thresholds["variant_title_jaccard"]
    window_not_subset = 0
    for i, row in enumerate(dev):
        target = int(gold[i])
        store, title = store_key[target], title_tokens[target]
        similarity = lambda position: jaccard(title, title_tokens[position]) if store and store_key[position] == store and position != target else 0.0
        ranked = [similarity(position) for position in ordered[i].tolist()]
        for column, value in enumerate(grid):
            measures["variants_top10"][i, column] = sum(s >= value for s in ranked[:10])
        measures["variants_above_gold"][i] = sum(s >= primary for s in ranked[:int(ranks[i]) - 1]) if ranks[i] <= width else 0
        measures["variants_in_candidates"][i] = sum(s >= primary for s in ranked)
        measures["variants_in_catalog"][i] = sum(similarity(position) >= primary for position in by_store.get(store, []))

        texts = [clean_for_encoder(review["text"]) for review in row["reviews"]]
        full = {word for text in texts for word in bert_words(text)}
        cache_row = token_row[row["query_id"]]
        inside, measures["unknown_pieces"][i] = window_words(tokens[cache_row], pieces, special, unknown)
        measures["window_full"][i] = packed_lengths[cache_row] >= window["max_length"]
        cues = {word for word in title_words[target] if document_frequency[word] < df_limit}
        present = cues & full
        measures["cue_words"][i], measures["cue_in_reviews"][i], measures["cue_lost"][i] = len(cues), len(present), len(present - inside)
        if not measures["window_full"][i] and not full <= inside:
            window_not_subset += 1
        review_tokens = {token for review in row["reviews"] for token in tokenize(review["text"])}
        measures["title_coverage"][i] = len(title & review_tokens) / len(title) if title else 0.0
        if (i + 1) % 1000 == 0:
            print(f"Measured {i + 1}/{n} queries, {round(time.perf_counter() - started, 1)}s", flush=True)

    summary, category = summarize(measures, plan)
    untruncated = ~measures["window_full"]
    summary["checks"] = {
        "outcomes_match_u50_record": summary["outcomes"] == {"hit": 2824, "rank_fail": 824, "outside": 352},
        "queries_with_window_not_full": int(untruncated.sum()),
        "window_not_full_but_review_word_missing": window_not_subset,
        "window_not_full_but_cue_counted_lost": int((untruncated & (measures["cue_lost"] > 0)).sum()),
        "queries_with_unknown_piece_in_window": int((measures["unknown_pieces"] > 0).sum()),
        "note": "The two window_not_full counts estimate how often the word reconstruction miscounts a kept word as lost; they should be near 0.",
        "title_coverage_slices": {"zero": int((measures["title_coverage"] == 0).sum()), "under_25_percent": int(((measures["title_coverage"] > 0) & (measures["title_coverage"] < 0.25)).sum()),
                                  "25_to_under_50_percent": int(((measures["title_coverage"] >= 0.25) & (measures["title_coverage"] < 0.5)).sum()),
                                  "50_percent_or_more": int((measures["title_coverage"] >= 0.5).sum())}}
    summary.update({"plan": plan, "date_run": time.strftime("%Y-%m-%d"),
                    "inputs": {"plan_sha256": sha256_file(args.plan), "u50_dev_npz_sha256": sha256_file(args.u50), "operation_sha256": sha256_file(__file__),
                               "source": source_fingerprint()["sha256"], "data": dataset.manifest(), "token_cache_identity": manifest["cache_identity"]},
                    "scope": "Reused DEV, U50 out-of-fold order. Counts describe association with failure, not its cause. No text is written.",
                    "elapsed_seconds": round(time.perf_counter() - started, 1)})
    np.savez(output / "per_query.npz", query_ids=np.asarray(query_ids), category=category, category_names=np.asarray(plan["priority"]),
             **{name: np.asarray(value) for name, value in measures.items() if name != "query_ids"})
    write_json(output / "summary.json", summary)

    print(f"\nOutcomes: {summary['outcomes']} (match record: {summary['checks']['outcomes_match_u50_record']})")
    line = lambda name, row: print(f"{name:34s} hit {row['hit']['count']:5d} ({100 * (row['hit']['share'] or 0):5.1f}%)  rank_fail {row['rank_fail']['count']:4d} "
                                   f"({100 * (row['rank_fail']['share'] or 0):5.1f}%)  outside {row['outside']['count']:4d} ({100 * (row['outside']['share'] or 0):5.1f}%)")
    print("Exclusive category (priority order):")
    for name in plan["priority"]:
        line("  " + name, summary["exclusive"][name])
    print("Flags (a query may hold several):")
    for name in FLAGS:
        line("  " + name, summary["flags"][name])
    print("Checks:", {name: value for name, value in summary["checks"].items() if name != "note"})
    print(f"elapsed {summary['elapsed_seconds']}s", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("self-test")
    command = commands.add_parser("run")
    for option in ("data-dir", "baseline", "plan", "u50", "tokens", "vocab", "output"):
        command.add_argument("--" + option, required=True)
    args = parser.parse_args()
    self_test() if args.command == "self-test" else run(args)


if __name__ == "__main__":
    main()
