"""FP-8: CPU first gate for two no-API augmentation candidates (saved scores and local text only).

    stages     (가) A1. Where does the lean toward S (the 16,000 train-split gold products) come from? Rebuild each stage's
               top-1 / top-10 from saved scores (no retraining beyond the deterministic U50 refit) on DEV (OOF) and test.
    negatives  (가) A2. Replay the CE training negative draws (same sampler, seeds, pool) and measure S share / exposure.
    ict        (나) Pseudo-reviews cut from product text of non-S products (n0 cut, n1 ICT, n2 ICT + title mask), measured
               with the M5 v2 self-test metrics and the length reference.
    report     merge the three parts into summary.json with the verdicts.

Rules fixed before any result of this run (2026-12-01):
  A1  Metrics per stage: (m1) share of S among wrong top-1, (m2) share of S among non-gold top-10 slots.
      Excess = stage share - BM25F share (BM25F = Stage 1 full-catalog top-200, the label-free control).
      Paired bootstrap over the 4,000 DEV queries, 10,000 resamples, seed 42, percentile 95% interval.
      A learned stage shows "learned lean" if the 95% lower bound of the excess is > 0 for m1 or m2.
      Stage order for "first appears": dense (bert_top2) -> CE alone (base q256, large seed 7) -> U50 stack -> M3 stack
      -> M3+CSLS. First in CE alone: (가) GPU candidate (raise S share of CE negatives, same-update control).
      First in a stack: propose a CPU stack-side fix as the next task (not run here). None: (가) stops.
  나  A variant is a GPU candidate if BM25F top-1 (n1/n2: product text with the cut sentences removed) <= 45.8% AND title
      word rate <= 63.5%. None passes: (나) stops.

Outputs are aggregates, paths and hashes. No review text, query/product IDs or token IDs are printed or written, except the
(나) sample file under runs/ that the user can open locally.

    PYTHONPATH=src .venv-rerank/bin/python operations/noapi_aug_probe.py stages
    PYTHONPATH=src .venv-neural/bin/python operations/noapi_aug_probe.py negatives   # needs torch for the CE sampler import
    PYTHONPATH=src .venv-rerank/bin/python operations/noapi_aug_probe.py ict
    for v in n0 n2: synthetic_review_length_reference.py synthetic --items runs/noapi_aug_probe_20261201/sample_$v.jsonl \
        --reference runs/review_length_reference_20261129/summary.json --output runs/noapi_aug_probe_20261201/length_$v  (.venv-neural)
    PYTHONPATH=src .venv-rerank/bin/python operations/noapi_aug_probe.py report
"""

import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "operations"))
sys.path.insert(0, str(ROOT / "src"))

OUT = Path("runs/noapi_aug_probe_20261201")
RELEASE = "../project_release"
BASELINE = "runs/bm25_baseline_20261028"
STAGE1 = Path("runs/stage1_lexical_v3_20261104")
HUB = Path("runs/hubness_rerank_20261129")
LARGE_DEV = Path("runs/ce_large_ensemble_s7_20261125/add_large_s7.npz")
RETRIEVED = Path("runs/kaggle_large_seed7_test_20261125_retrieved")
DIST = Path("dist/kaggle_large_seed7_test_20261125")
U50_TEST = Path("runs/stage6_kaggle_ce_union_20261107/test_predictions.csv")
M3_TEST = Path("runs/u50_large_seed7_test_20261125/test_predictions.csv")
CSLS_TEST = HUB / "test_top10_positions_candidate.npy"
PREPARED = Path("prepared/ce_20261106_d100")
RESAMPLES, BOOT_SEED = 10000, 42
UNIFORM = 16000 / 49999


def sha(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def write(path, data):
    Path(path).write_text(json.dumps(data, indent=2, ensure_ascii=False, sort_keys=True) + "\n")


def r4(x):
    return round(float(x), 4)


# ------------------------------------------------------------------------------------------------------------- A1 stages

def ordered(scores, candidates):
    """Candidates sorted by descending score (NaN last, ties by column)."""
    s = np.where(np.isfinite(scores), scores, -np.inf)
    return np.take_along_axis(candidates, np.argsort(-s, axis=1, kind="stable"), axis=1)


def per_query_counts(order, gold, in_s):
    """Per-query numerators/denominators for m1, m2 and the rank-based query evidence."""
    top10 = order[:, :10]
    hit = order == gold[:, None]
    present = hit.any(axis=1)
    rank = np.where(present, hit.argmax(axis=1) + 1, 0)  # 0 = gold not in the list
    s_mask = in_s[order]
    wrong1 = top10[:, 0] != gold
    nongold10 = top10 != gold[:, None]
    above = np.arange(order.shape[1])[None, :] < (rank - 1)[:, None]
    s_above = (s_mask & above).sum(axis=1)
    return {
        "m1_num": (wrong1 & in_s[top10[:, 0]]).astype(np.int64), "m1_den": wrong1.astype(np.int64),
        "m2_num": (nongold10 & in_s[top10]).sum(axis=1), "m2_den": nongold10.sum(axis=1),
        "rank": rank, "s_above": s_above,
    }


def share_summary(c):
    rank, s_above = c["rank"], c["s_above"]
    outside = rank > 10
    rescued = outside & (rank - s_above <= 10)
    return {"wrong_top1": int(c["m1_den"].sum()), "wrong_top1_in_S": int(c["m1_num"].sum()),
            "m1_share": r4(c["m1_num"].sum() / c["m1_den"].sum()),
            "nongold_top10_slots": int(c["m2_den"].sum()), "nongold_top10_slots_in_S": int(c["m2_num"].sum()),
            "m2_share": r4(c["m2_num"].sum() / c["m2_den"].sum()),
            "hits_at_10": int(((rank >= 1) & (rank <= 10)).sum()), "hits_at_1": int((rank == 1).sum()),
            "gold_in_list": int((rank >= 1).sum()),
            "queries_with_S_above_gold": int((s_above >= 1).sum()),
            "gold_rank_11_plus_in_list": int(outside.sum()),
            "rescued_if_S_above_removed_upper_bound": int(rescued.sum())}


def bootstrap_excess(stage, control, n):
    rng = np.random.default_rng(BOOT_SEED)
    idx = rng.integers(0, n, size=(RESAMPLES, n))
    out = {}
    for m in ("m1", "m2"):
        def ratio(c):
            return c[f"{m}_num"][idx].sum(axis=1) / c[f"{m}_den"][idx].sum(axis=1)
        diff = ratio(stage) - ratio(control)
        point = stage[f"{m}_num"].sum() / stage[f"{m}_den"].sum() - control[f"{m}_num"].sum() / control[f"{m}_den"].sum()
        out[m] = {"excess": r4(point), "ci95": [r4(np.percentile(diff, 2.5)), r4(np.percentile(diff, 97.5))]}
    return out


def item_lift(top10, gold, in_s, in_d):
    """Slots per item of a group, relative to the rest of the catalog (top-1 and non-gold top-10); D' excludes the own gold."""
    n = len(in_s)
    out = {}
    for label, cols in (("top1", top10[:, :1]), ("top10", top10)):
        keep = np.ones(cols.shape, dtype=bool) if gold is None else cols != gold[:, None]
        items = cols[keep]
        s_slots, d_slots = in_s[items].sum(), in_d[items].sum()
        rest_slots = len(items) - s_slots - d_slots
        n_d = in_d.sum() - (0 if gold is None else 1)
        n_rest = n - in_s.sum() - in_d.sum()
        rest_rate = rest_slots / n_rest
        out[label] = {"S_lift": r4(s_slots / in_s.sum() / rest_rate), "devgold_lift": r4(d_slots / n_d / rest_rate),
                      "S_over_devgold": r4((s_slots / in_s.sum()) / (d_slots / n_d))}
    return out


def csls_dev_scores(z, selections):
    """M3 + CSLS on DEV: primary bank per fold (DEV fold f + test scored by ranker f), nested per-fold params."""
    from hubness_rerank_probe import Bank
    dev_s, dev_c, fold_of, test_s, test_c = z["dev_scores"], z["dev_candidates"], z["fold_of"], z["test_scores"], z["test_candidates"]
    out = np.empty_like(dev_s)
    for sel in selections:
        f = sel["outer_fold"]
        rows = np.flatnonzero(fold_of == f)
        s = np.concatenate([dev_s[rows], test_s[f]])
        bank = Bank(s / s.std(), np.concatenate([dev_c[rows], test_c]))
        out[rows] = bank.csls(**sel["params"])[: len(rows)]
    return out


def read_csv_top10(path, positions, query_order):
    with open(path, newline="") as handle:
        rows = list(csv.reader(handle))[1:]
    if [r[0] for r in rows] != list(query_order):
        raise ValueError(f"{path}: query order differs")
    return np.asarray([[positions[i] for i in r[1:11]] for r in rows])


def stages(args):
    import u50_feature_eval as evaluation
    import u50_score_upgrade as base
    from ce_ensemble_check import triple
    from kaggle_large_test_session import read
    from reviewmatch.ce_fusion import union_features
    from reviewmatch.preparation import load_frozen

    started = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    context = evaluation.load_u50(RELEASE, BASELINE, "experiments/u50_feature_eval.json")
    dataset = context["dataset"]
    item_ids = [row["item_id"] for row in dataset.catalog]
    positions = {item: i for i, item in enumerate(item_ids)}
    _, split, training, dev = load_frozen(RELEASE, BASELINE)
    s_items = np.asarray(sorted({positions[row["item_id"]] for row in training}))
    in_s = np.zeros(len(item_ids), dtype=bool)
    in_s[s_items] = True
    gold, cand = context["gold"], context["candidates"]
    if in_s[gold].any():
        raise ValueError("A DEV gold product is in S")

    # DEV stage orders
    feats = context["features"]
    large_dev, _ = evaluation.read_features(LARGE_DEV, context)
    u50_scores, u50_ranks, _ = evaluation.reproduce(context)
    z = np.load(HUB / "scores.npz", allow_pickle=False)
    if not (np.array_equal(z["dev_candidates"], cand) and np.array_equal(z["dev_gold"], gold)):
        raise ValueError("Hubness cache does not match U50 DEV candidates")
    hub = json.loads((HUB / "summary.json").read_text())
    csls = csls_dev_scores(z, hub["results"]["csls"]["selections"])

    bm25f = np.load(STAGE1 / "candidates_top200_validation.npy", allow_pickle=False).astype(np.int64)
    if json.loads((STAGE1 / "candidates_validation_query_ids.json").read_text()) != list(context["query_ids"]):
        raise ValueError("Stage 1 DEV query order differs")
    bm25f_rank_of = {}
    pool_bm25f = np.full(cand.shape, np.nan)
    for q in range(len(cand)):
        rank_map = {item: r for r, item in enumerate(bm25f[q].tolist())}
        pool_bm25f[q] = [-rank_map[i] if i in rank_map else np.nan for i in cand[q].tolist()]
    orders = {
        "bm25f_full_catalog": bm25f,
        "bm25f_in_pool": ordered(pool_bm25f, cand),
        "v2_lexical_ltr_in_pool": ordered(feats[..., 3], cand),
        "dense_bert_top2_in_pool": ordered(feats[..., 5], cand),
        "ce_base_q256": ordered(feats[..., 0], cand),
        "ce_large_seed7": ordered(large_dev[..., 0], cand),
        "u50_stack": ordered(u50_scores, cand),
        "m3_stack": ordered(z["dev_scores"], cand),
        "m3_csls": ordered(csls, cand),
    }
    counts = {name: per_query_counts(o, gold, in_s) for name, o in orders.items()}
    table = {name: share_summary(c) for name, c in counts.items()}
    checks = {"bm25f_dev_hits_at_10": table["bm25f_full_catalog"]["hits_at_10"], "expected_bm25f": 2056,
              "u50_hits_at_10": table["u50_stack"]["hits_at_10"], "expected_u50": 2824,
              "m3_hits_at_10": table["m3_stack"]["hits_at_10"], "expected_m3": 2853,
              "m3_csls_hits_at_10": table["m3_csls"]["hits_at_10"], "expected_m3_csls_nested": 2879,
              "u50_ranks_equal_reference": bool(np.array_equal(u50_ranks, context["reference"]))}
    for name, row in table.items():
        boot = bootstrap_excess(counts[name], counts["bm25f_full_catalog"], len(gold)) if name != "bm25f_full_catalog" else None
        row["excess_vs_bm25f"] = boot
        if name not in ("bm25f_full_catalog", "bm25f_in_pool", "v2_lexical_ltr_in_pool"):
            row["excess_vs_bm25f_in_pool"] = bootstrap_excess(counts[name], counts["bm25f_in_pool"], len(gold))
    # post-hoc (added after seeing m1/m2): per-item lift of S vs other DEV gold products D' (never a CE positive) vs the rest.
    in_d = np.zeros(len(item_ids), dtype=bool)
    in_d[gold] = True
    for name, o in orders.items():
        table[name]["item_lift_posthoc"] = item_lift(o[:, :10], gold, in_s, in_d)
    pool_nongold = cand != gold[:, None]
    pool_ref = {"dev_pool_nongold_S_share": r4(in_s[cand][pool_nongold].mean()),
                "bm25f_top200_nongold_S_share": r4(in_s[bm25f][bm25f != gold[:, None]].mean()),
                "uniform_16000_over_49999": r4(UNIFORM)}

    # test
    bound = base.bind_inputs(context["plan"], dataset)
    signals = base.load_split(bound, "test", dataset.test)
    tcand, tce, trr, tdense, tpos = base.build_candidates(signals, context["plan"]["screen"])
    if not np.array_equal(tcand, z["test_candidates"]):
        raise ValueError("Test candidates differ from the hubness cache")
    plan = read(DIST / "plan.json")
    tlarge = np.concatenate([np.load(RETRIEVED / "scores" / f"g{g}" / "test" / "scores.npy", allow_pickle=False)
                             for g in range(len(plan["parts"]))], axis=1)
    qids = list(signals["query_ids"])
    tb = np.load(STAGE1 / "candidates_top200_test.npy", allow_pickle=False).astype(np.int64)
    if json.loads((STAGE1 / "candidates_test_query_ids.json").read_text()) != qids:
        raise ValueError("Stage 1 test query order differs")
    test_top = {
        "bm25f_full_catalog": tb[:, :10],
        "dense_bert_top2_in_pool": ordered(tdense, tcand)[:, :10],
        "ce_base_q256": ordered(tce, tcand)[:, :10],
        "ce_large_seed7": ordered(tlarge, tcand)[:, :10],
        "u50_stack": read_csv_top10(U50_TEST, positions, qids),
        "m3_stack": read_csv_top10(M3_TEST, positions, qids),
        "m3_csls": np.load(CSLS_TEST, allow_pickle=False),
    }
    test_table = {name: {"top1_S_share": r4(in_s[t[:, 0]].mean()), "top10_S_share": r4(in_s[t].mean())} for name, t in test_top.items()}
    for name, t in test_top.items():
        test_table[name]["item_lift_posthoc"] = item_lift(t, None, in_s, in_d)
    test_table["test_pool_S_share"] = r4(in_s[tcand].mean())

    record = {"checks": checks, "dev": table, "dev_reference": pool_ref, "test": test_table,
              "pi16_fp3": [0.10, 0.26], "n_S": int(in_s.sum()),
              "csls_dev_params": [s["params"] for s in hub["results"]["csls"]["selections"]],
              "inputs_sha256": {str(p): sha(p) for p in (STAGE1 / "candidates_top200_validation.npy", STAGE1 / "candidates_top200_test.npy",
                                                        LARGE_DEV, HUB / "scores.npz", U50_TEST, M3_TEST, CSLS_TEST)},
              "elapsed_seconds": round(time.time() - started, 1)}
    write(OUT / "stages.json", record)
    print(json.dumps(checks, indent=1))
    for name, row in table.items():
        e = row["excess_vs_bm25f"]
        print(f"{name:26s} m1 {row['m1_share']:.4f} m2 {row['m2_share']:.4f} hits10 {row['hits_at_10']}",
              "" if e is None else f"| ex m1 {e['m1']['excess']:+.4f} {e['m1']['ci95']} m2 {e['m2']['excess']:+.4f} {e['m2']['ci95']}")
    print(json.dumps(pool_ref), json.dumps(test_table))


# --------------------------------------------------------------------------------------------------------- A2 negatives

def negatives(args):
    from reviewmatch.cross_encoder import sample_negatives
    from reviewmatch.preparation import load_frozen

    started = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    pool = np.load(PREPARED / "train_negative_pool.npy", allow_pickle=False).astype(np.int64)
    gold_rows = np.load(PREPARED / "train_gold_rows.npy", allow_pickle=False).astype(np.int64)
    dataset, _, training, _ = load_frozen(RELEASE, BASELINE)
    positions = {row["item_id"]: i for i, row in enumerate(dataset.catalog)}
    s_items = {positions[row["item_id"]] for row in training}
    if set(gold_rows.tolist()) != s_items:
        raise ValueError("Product token rows are not catalog positions (train gold rows differ from S)")
    n_items = len(dataset.catalog)
    in_s = np.zeros(n_items, dtype=bool)
    in_s[list(s_items)] = True
    plans = {"ce_base_q256": ("configs/kaggle_ce_q256.json", 42), "ce_large_seed7": ("configs/kaggle_ce_q256_large_seed7.json", 7)}
    result = {"pool": {"shape": list(pool.shape), "S_share_of_pool_slots": r4(in_s[pool].mean()),
                       "S_share_per_query_mean": r4(in_s[pool].mean(axis=1).mean()),
                       "distinct_items": int(len(np.unique(pool))), "distinct_S": int(len(np.unique(pool[in_s[pool]]))),
                       "uniform_other_S_share": r4(15999 / 49999)}}
    for name, (path, seed) in plans.items():
        plan = json.loads(Path(path).read_text())
        trial = plan["trials"][0]
        draws = np.stack([np.stack([sample_negatives(pool[i], i, epoch, trial["negatives"], seed) for i in range(len(pool))])
                          for epoch in range(trial["epochs"])])
        flat = draws.ravel()
        exposure = np.bincount(flat, minlength=n_items)
        pos_exposure = np.bincount(np.repeat(gold_rows, trial["epochs"]), minlength=n_items)
        non_s = ~in_s
        result[name] = {
            "config": path, "seed": seed, "negatives_per_query": trial["negatives"], "epochs": trial["epochs"],
            "negative_draws": int(flat.size),
            "S_share_of_negative_draws": r4(in_s[flat].mean()),
            "S_share_per_query_mean": r4(in_s[draws].mean(axis=2).mean()),
            "negative_exposure_mean_per_S_item": r4(exposure[in_s].mean()),
            "negative_exposure_mean_per_nonS_item": r4(exposure[non_s].mean()),
            "negative_exposure_ratio_S_over_nonS": r4(exposure[in_s].mean() / exposure[non_s].mean()),
            "share_never_negative_S": r4((exposure[in_s] == 0).mean()), "share_never_negative_nonS": r4((exposure[non_s] == 0).mean()),
            "negative_exposure_mean_among_exposed_S": r4(exposure[in_s & (exposure > 0)].mean()),
            "negative_exposure_mean_among_exposed_nonS": r4(exposure[non_s & (exposure > 0)].mean()),
            "positive_exposure_per_S_item": r4(pos_exposure[in_s].mean()), "positive_exposure_nonS": r4(pos_exposure[non_s].mean()),
            "total_exposure_ratio_S_over_nonS": r4((exposure + pos_exposure)[in_s].mean() / (exposure + pos_exposure)[non_s].mean()),
            "net_label_balance_per_S_item_neg_minus_pos": r4((exposure - pos_exposure)[in_s].mean()),
        }
    result["inputs_sha256"] = {str(PREPARED / n): sha(PREPARED / n) for n in ("train_negative_pool.npy", "train_gold_rows.npy")}
    result["elapsed_seconds"] = round(time.time() - started, 1)
    write(OUT / "negatives.json", result)
    print(json.dumps(result, indent=1))


# ------------------------------------------------------------------------------------------------------------------ 나 ICT

ICT_SEED, ICT_SAMPLE, ICT_REVIEWS, MIN_WORDS, MAX_WORDS, LONG_UNIT = 20261201, 2000, 5, 15, 55, 40
TEXT_FIELDS = ("features", "description")  # store is a brand name (median 1 word), not a sentence source
DF_SHARE = 0.01  # distinctive title word: in fewer than 1% of catalog titles (the 2026-11-10 / 11-17 masking threshold)


def sentence_units(item):
    """Sentence units of the non-title fields, in order: (field, text). Units over 55 words are cut into 40-word pieces."""
    import re
    units = []
    for field in TEXT_FIELDS:
        text = item.get(field) or ""
        for part in re.split(r"(?<=[.!?;])\s+|\s+\|\s+", text):
            words = part.split()
            if not words:
                continue
            if len(words) <= MAX_WORDS:
                units.append((field, " ".join(words)))
            else:
                units.extend((field, " ".join(words[i:i + LONG_UNIT])) for i in range(0, len(words), LONG_UNIT))
    return units


def cut_reviews(units, rng):
    """Five disjoint reviews of 15-55 words from consecutive units, starting at a random rotation. None if not enough text."""
    if not units:
        return None
    start = int(rng.integers(len(units)))
    order = list(range(start, len(units))) + list(range(start))
    targets = rng.integers(MIN_WORDS, MAX_WORDS + 1, size=ICT_REVIEWS)
    reviews, used, cursor = [], [], 0
    for target in targets:
        words, taken = [], []
        while len(words) < target and cursor < len(order):
            words.extend(units[order[cursor]][1].split())
            taken.append(order[cursor])
            cursor += 1
        if len(words) < MIN_WORDS:
            return None
        reviews.append(" ".join(words[:MAX_WORDS]))
        used.extend(taken)
    return reviews, set(used)


def mask_words(text, cues):
    from reviewmatch.text import tokenize
    return " ".join(w for w in text.split() if not (set(tokenize(w)) & cues))


class GoldRescorer:
    """BM25F score of one product whose field text changed, with the catalog statistics (idf, average field lengths) kept."""

    def __init__(self, counts, setting):
        from scipy import sparse
        self.counts, self.setting = counts, setting
        n = len(counts.item_ids)
        present = sum((counts.counts[f] > 0).astype(np.int64) for f in counts.counts)
        df = np.asarray((present > 0).sum(axis=0)).ravel()
        self.idf = np.log1p((n - df + 0.5) / (df + 0.5))
        self.avg = {f: float(counts.lengths[f].mean()) or 1.0 for f in counts.lengths}
        self.sparse = sparse

    def score(self, field_texts, query_terms):
        from collections import Counter
        from reviewmatch.text import tokenize
        k1, b, fw = self.setting["k1"], self.setting["b"], self.setting["field_weights"]
        pseudo = Counter()
        for f, text in field_texts.items():
            c = Counter(tokenize(text or ""))
            length = sum(c.values())
            if fw[f] <= 0 or length == 0:
                continue
            norm = 1 - b + b * length / self.avg[f]
            for t, v in c.items():
                pseudo[t] += fw[f] * v / norm
        total = 0.0
        for t in query_terms:
            col = self.counts.vocabulary.get(t)
            if col is not None and pseudo.get(t, 0) > 0:
                p = pseudo[t]
                total += self.idf[col] * p * (k1 + 1) / (p + k1)
        return total


def bm25f_ranks(instances, gold, counts, weights, setting, rescored=None):
    """Rank of gold for each query; with rescored (gold score after text removal) the gold column is replaced."""
    from reviewmatch.field_bm25 import query_matrix
    q = query_matrix(instances, counts.vocabulary, setting["query_mode"])
    tie = counts.tie_rank
    ranks = np.empty(len(instances), dtype=np.int64)
    for start in range(0, len(instances), 500):
        scores = (q[start:start + 500] @ weights).toarray()
        g = gold[start:start + 500]
        gs = scores[np.arange(len(g)), g] if rescored is None else rescored[start:start + 500]
        scores[np.arange(len(g)), g] = -np.inf
        higher = (scores > gs[:, None]).sum(axis=1)
        tied = ((scores == gs[:, None]) & (tie[None, :] < tie[g][:, None])).sum(axis=1)
        ranks[start:start + len(g)] = higher + tied + 1
    return ranks


def title_coverage(reviews_per_item, titles):
    from reviewmatch.text import tokenize
    vals = [len(t & {tok for r in revs for tok in tokenize(r)}) / len(t) for revs, t in zip(reviews_per_item, titles) if t]
    return r4(np.mean(vals))


def duplicates(groups):
    from collections import Counter
    texts = [t.lower() for g in groups for t in g]
    inside = sum(len(g) - len({t.lower() for t in g}) for g in groups)
    across = sum(c - 1 for c in Counter(texts).values() if c > 1) - inside
    return {"duplicate_reviews_share": r4((inside + across) / len(texts)), "inside": int(inside), "across": int(across)}


def ict(args):
    from collections import Counter
    from reviewmatch.field_bm25 import FieldCounts
    from reviewmatch.preparation import load_frozen
    from reviewmatch.text import tokenize

    started = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    dataset, _, training, dev = load_frozen(RELEASE, BASELINE)
    catalog = dataset.catalog
    positions = {item["item_id"]: i for i, item in enumerate(catalog)}
    s_items = {positions[row["item_id"]] for row in training}
    outside = np.asarray(sorted(set(range(len(catalog))) - s_items))
    setting = json.loads((STAGE1 / "selection.json").read_text())["selected"]["setting"]
    counts = FieldCounts(catalog)
    weights = counts.weights(setting)
    titles = [set(tokenize(item.get("title") or "")) for item in catalog]
    freq = Counter(w for t in titles for w in t)
    cues = [frozenset(w for w in t if freq[w] < DF_SHARE * len(catalog)) for t in titles]

    # reference on real DEV queries (same code): title word coverage and BM25F top-1 share
    dev_gold = np.asarray([positions[row["item_id"]] for row in dev])
    real_cov = title_coverage([[r["text"] for r in row["reviews"]] for row in dev], [titles[g] for g in dev_gold])
    real_top1 = r4((bm25f_ranks(dev, dev_gold, counts, weights, setting) == 1).mean())

    # eligibility over all 34,000 products outside S (same cutter, per-product seed)
    def build(pos):
        rng = np.random.default_rng([ICT_SEED, int(pos)])
        units = sentence_units(catalog[pos])
        got = cut_reviews(units, rng)
        return units, got
    eligible_all = np.asarray([build(p)[1] is not None for p in outside])
    sample = np.sort(np.random.default_rng(ICT_SEED).choice(outside, ICT_SAMPLE, replace=False))
    built = {int(p): build(p) for p in sample}
    kept = [p for p in sample.tolist() if built[p][1] is not None]
    gold = np.asarray(kept)
    reviews_n0 = [built[p][1][0] for p in kept]
    reviews_n2 = [[mask_words(r, cues[p]) for r in revs] for p, revs in zip(kept, reviews_n0)]
    rescorer = GoldRescorer(counts, setting)

    def removed_fields(p):
        units, (_, used) = built[p]
        item = catalog[p]
        texts = {f: " ".join(u[1] for i, u in enumerate(units) if u[0] == f and i not in used) for f in TEXT_FIELDS}
        return {"title": item.get("title") or "", "store": item.get("store") or "", **texts}

    variants = {}
    for name, revs in (("n0", reviews_n0), ("n1", reviews_n0), ("n2", reviews_n2)):
        instances = [{"reviews": [{"text": r} for r in rv]} for rv in revs]
        full = bm25f_ranks(instances, gold, counts, weights, setting)
        row = {"products": len(kept), "title_word_coverage": title_coverage(revs, [titles[p] for p in kept]),
               "bm25f_top1_full_text": r4((full == 1).mean()), "bm25f_top10_full_text": r4((full <= 10).mean()),
               **duplicates(revs),
               "words_per_review_mean": r4(np.mean([len(r.split()) for rv in revs for r in rv])),
               "empty_reviews": int(sum(not r.strip() for rv in revs for r in rv))}
        if name != "n0":
            terms = [set(tokenize(" ".join(rv))) for rv in revs]
            rescored = np.asarray([rescorer.score(removed_fields(p), t) for p, t in zip(kept, terms)])
            check = np.asarray([rescorer.score({"title": catalog[p].get("title") or "", "store": catalog[p].get("store") or "",
                                                **{f: catalog[p].get(f) or "" for f in TEXT_FIELDS}}, t) for p, t in zip(kept[:50], terms[:50])])
            q50 = (__import__("reviewmatch.field_bm25", fromlist=["query_matrix"]).query_matrix(
                [{"reviews": [{"text": r} for r in rv]} for rv in revs[:50]], counts.vocabulary, setting["query_mode"]) @ weights).toarray()
            row["rescorer_reproduces_full_score_max_abs_diff"] = float(np.abs(check - q50[np.arange(50), gold[:50]]).max())
            removed = bm25f_ranks(instances, gold, counts, weights, setting, rescored=rescored)
            row["bm25f_top1_sentences_removed"] = r4((removed == 1).mean())
            row["bm25f_top10_sentences_removed"] = r4((removed <= 10).mean())
        variants[name] = row
        path = OUT / f"sample_{name}.jsonl"
        with open(path, "w", encoding="utf-8") as handle:
            for p, rv in zip(kept, revs):
                handle.write(json.dumps({"item_id": catalog[p]["item_id"], "reviews": rv}, ensure_ascii=False) + "\n")
        row["sample_file"] = str(path)
        row["sample_sha256"] = sha(path)

    record = {"design": {"seed": ICT_SEED, "sample": ICT_SAMPLE, "reviews_per_product": ICT_REVIEWS, "words": [MIN_WORDS, MAX_WORDS],
                         "source_fields": list(TEXT_FIELDS), "long_unit_cut_words": LONG_UNIT, "distinctive_title_df_share": DF_SHARE,
                         "n1_n2_removed_text": "gold re-scored with its used sentence units removed; idf and average field lengths of the catalog kept"},
              "real_reference": {"dev_title_word_coverage": real_cov, "dev_bm25f_top1": real_top1, "doc_values": {"title_word_coverage": 0.423, "bm25f_top1": 0.229}},
              "eligibility": {"sample": len(sample), "sample_eligible": len(kept), "sample_eligible_share": r4(len(kept) / len(sample)),
                              "all_outside_S": int(len(outside)), "all_outside_S_eligible_share": r4(eligible_all.mean())},
              "variants": variants, "thresholds": {"bm25f_top1_max": 0.458, "title_word_coverage_max": 0.635},
              "elapsed_seconds": round(time.time() - started, 1)}
    write(OUT / "ict.json", record)
    print(json.dumps(record, indent=1))


# -------------------------------------------------------------------------------------------------------------- report

LEARNED_ORDER = ("dense_bert_top2_in_pool", "ce_base_q256", "ce_large_seed7", "u50_stack", "m3_stack", "m3_csls")


def report(args):
    stages_r = json.loads((OUT / "stages.json").read_text())
    neg = json.loads((OUT / "negatives.json").read_text())
    ict_r = json.loads((OUT / "ict.json").read_text())
    lengths = {v: json.loads((OUT / f"length_{v}" / "length_check.json").read_text()) for v in ("n0", "n2")}
    flagged = []
    for name in LEARNED_ORDER:
        e = stages_r["dev"][name]["excess_vs_bm25f"]
        if e["m1"]["ci95"][0] > 0 or e["m2"]["ci95"][0] > 0:
            flagged.append(name)
    first = flagged[0] if flagged else None
    first_ce = next((n for n in flagged if n.startswith("ce_")), None)
    a_verdict = {"learned_lean": bool(flagged), "stages_with_lower_bound_above_0": flagged, "first_stage_in_listed_order": first,
                 "ce_alone_has_it": first_ce is not None,
                 "branch": ("CE alone shows it (dense, listed before CE, also does; the rule names only CE and stack branches) -> (가) GPU candidate"
                            if first_ce else ("stack first -> propose CPU stack fix" if flagged else "no learned lean -> (가) stops")),
                 "public_check_needed": True}
    passing = []
    for name, row in ict_r["variants"].items():
        top1 = row.get("bm25f_top1_sentences_removed", row["bm25f_top1_full_text"])
        ok = top1 <= ict_r["thresholds"]["bm25f_top1_max"] and row["title_word_coverage"] <= ict_r["thresholds"]["title_word_coverage_max"]
        row["passes"] = bool(ok)
        row["bm25f_top1_for_rule"] = top1
        if ok:
            passing.append(name)
    b_verdict = {"passing_variants": passing, "gpu_candidate": bool(passing), "public_check_needed": True}
    record = {"task": "FP-8", "scope": "CPU only; saved scores and local catalog text; no GPU, training, API, submission, AWS or git commit",
              "a1_stages": stages_r, "a2_negatives": neg, "b_ict": ict_r,
              "b_lengths": {v: {"synthetic": l["synthetic"], "real": l["real"]} for v, l in lengths.items()},
              "verdict_a": a_verdict, "verdict_b": b_verdict,
              "bootstrap": {"resamples": RESAMPLES, "seed": BOOT_SEED, "paired_over": "DEV queries"},
              "elapsed_seconds": {"stages": stages_r["elapsed_seconds"], "negatives": neg["elapsed_seconds"], "ict": ict_r["elapsed_seconds"]},
              "operation_sha256": sha(__file__)}
    write(OUT / "summary.json", record)
    print(json.dumps({"verdict_a": a_verdict, "verdict_b": b_verdict}, indent=1))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=("stages", "negatives", "ict", "report"))
    args = parser.parse_args()
    {"stages": stages, "negatives": negatives, "ict": ict, "report": report}[args.command](args)


if __name__ == "__main__":
    main()
