"""Post-hoc look at what sits above the gold product in U50 (written 2026-11-10 AFTER the pre-registered decomposition showed
almost no same-store variants). Exploratory: thresholds here were not fixed beforehand and nothing here is an adoption test.

Usage: PYTHONPATH=src python operations/u50_confuser_posthoc.py DATA_DIR BASELINE U50_DEV_NPZ OUTPUT_JSON
Prints and writes counts and shares only.
"""

import sys

import numpy as np

from reviewmatch.artifacts import write_json
from reviewmatch.preparation import load_frozen
from reviewmatch.text import tokenize

data_dir, baseline, u50_path, output = sys.argv[1:5]
dataset, _, _, dev = load_frozen(data_dir, baseline)
catalog = dataset.catalog
with np.load(u50_path, allow_pickle=False) as saved:
    candidates, gold, scores, ranks = saved["candidates"].astype(np.int64), saved["gold"].astype(np.int64), saved["scores"], saved["ranks"]
width = candidates.shape[1]
ordered = np.take_along_axis(candidates, np.lexsort((np.broadcast_to(np.arange(width), scores.shape), -scores), axis=1), axis=1)
titles = [frozenset(tokenize(item["title"])) for item in catalog]
stores = [" ".join(tokenize(item["store"] or "")) for item in catalog]
outcome = np.where(ranks <= 10, 0, np.where(ranks <= width, 1, 2))


def jaccard(a, b):
    union = len(a | b)
    return len(a & b) / union if union else 0.0


n = len(dev)
measures = {name: np.zeros(n) for name in ("similar_any_store_in_150", "similar_any_store_in_top10", "similar_any_store_above_gold", "max_similarity_top10",
                                           "same_store_in_top10", "same_store_above_gold", "same_store_in_150", "top1_same_store")}
for i in range(n):
    target = int(gold[i])
    row = [position for position in ordered[i].tolist()]
    similarity = np.array([0.0 if position == target else jaccard(titles[target], titles[position]) for position in row])
    same = np.array([position != target and bool(stores[target]) and stores[position] == stores[target] for position in row])
    above = int(ranks[i]) - 1 if ranks[i] <= width else 0
    measures["similar_any_store_in_150"][i] = (similarity >= 0.5).sum()
    measures["similar_any_store_in_top10"][i] = (similarity[:10] >= 0.5).sum()
    measures["similar_any_store_above_gold"][i] = (similarity[:above] >= 0.5).sum()
    measures["max_similarity_top10"][i] = similarity[:10].max()
    measures["same_store_in_top10"][i] = same[:10].sum()
    measures["same_store_above_gold"][i] = same[:above].sum()
    measures["same_store_in_150"][i] = same.sum()
    measures["top1_same_store"][i] = same[0]

names = ("hit", "rank_fail", "outside")
report = {"note": "Post-hoc, exploratory. Similar = title-token Jaccard with the gold title >= 0.5, any store. Same store = equal non-empty normalized store.",
          "outcomes": {name: int((outcome == k).sum()) for k, name in enumerate(names)}, "shares": {}}
rows = {"similar_any_store_in_150 >= 1": measures["similar_any_store_in_150"] >= 1, "similar_any_store_in_top10 >= 1": measures["similar_any_store_in_top10"] >= 1,
        "similar_any_store_in_top10 >= 2": measures["similar_any_store_in_top10"] >= 2, "similar_any_store_above_gold >= 1": measures["similar_any_store_above_gold"] >= 1,
        "max_similarity_top10 >= 0.3": measures["max_similarity_top10"] >= 0.3, "same_store_in_150 >= 1": measures["same_store_in_150"] >= 1,
        "same_store_in_top10 >= 1": measures["same_store_in_top10"] >= 1, "same_store_above_gold >= 1": measures["same_store_above_gold"] >= 1,
        "same_store_above_gold >= 3": measures["same_store_above_gold"] >= 3, "top1_same_store": measures["top1_same_store"] >= 1}
for label, mask in rows.items():
    report["shares"][label] = {name: {"count": int((mask & (outcome == k)).sum()), "share": float(mask[outcome == k].mean())} for k, name in enumerate(names)}
    print(f"{label:38s} " + " | ".join(f"{name} {report['shares'][label][name]['count']:5d} {100 * report['shares'][label][name]['share']:5.1f}%" for name in names))
report["median_max_similarity_top10"] = {name: float(np.median(measures["max_similarity_top10"][outcome == k])) for k, name in enumerate(names)}
fail = outcome == 1
report["rank_fail_mean_items_above_gold"] = float((ranks[fail] - 1).mean())
report["rank_fail_same_store_share_of_items_above_gold"] = float(measures["same_store_above_gold"][fail].sum() / (ranks[fail] - 1).sum())
print("median max similarity in top 10:", report["median_max_similarity_top10"])
print("rank failures: mean items above gold", round(report["rank_fail_mean_items_above_gold"], 1), "same-store share of them", round(report["rank_fail_same_store_share_of_items_above_gold"], 4))
write_json(output, report)
