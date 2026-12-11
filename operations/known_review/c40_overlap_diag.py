"""C-check 40: zero-API, zero-submission diagnostic of test/train gold overlap (f) and test-gold distinctness.
Aggregates only (no IDs, no text). Uses archived base23 inner5 scores (DEV OOF, test 5 fold models).
Logic: on DEV golds are never train-split items, so a top-1 that is a train item is always an error.
On test, if f > 0, confident (high-precision) top-1s land on train items at rate ~ f; if f = 0 only at the error floor."""
import csv
import json
import sys
import os
from pathlib import Path

import numpy as np

ROOT = Path.cwd()
SP = Path(os.environ["KNOWN_REVIEW_RUN"]).resolve()
sys.path.insert(0, str(ROOT / "operations")); sys.path.insert(0, str(ROOT / "src"))
from reviewmatch.preparation import load_frozen  # noqa: E402


def out(tag, obj):
    print(tag, json.dumps(obj, ensure_ascii=False), flush=True)


dataset, split, training, dev = load_frozen("../project_release", "runs/bm25_baseline_20261028")
cat = dataset.catalog
N = len(cat)
pos = {it["item_id"]: i for i, it in enumerate(cat)}
tr16 = np.zeros(N, bool); tr16[[pos[r["item_id"]] for r in training]] = True
gold = np.asarray([pos[r["item_id"]] for r in dev])
dg4 = np.zeros(N, bool); dg4[gold] = True
tr20 = tr16 | dg4
out("SETS", {"catalog": N, "train16": int(tr16.sum()), "dev_gold_unique": int(dg4.sum()), "train20": int(tr20.sum()),
             "test_queries": len(dataset.test)})

z = np.load(ROOT / "runs/eval_p4_ranker_precheck_20261205/base23_inner5_seed42.npz", allow_pickle=False)
dev_s = z["dev_scores"].astype(np.float64); test_s5 = z["test_scores"].astype(np.float64)
dev_c = np.concatenate([np.load(ROOT / "runs/u50_eval_validation_20261110/baseline/u50_dev.npz")["candidates"].astype(np.int64),
                        np.load(ROOT / "runs/p3c_extra_diag_20261202/dev_extra50_rows.npy").astype(np.int64)], 1)
test_c = np.concatenate([np.load(ROOT / "runs/stack_ceiling_20261201/cache/base.npz")["test_candidates"].astype(np.int64),
                         np.load(ROOT / "runs/p3c_extra_diag_20261202/test_extra50_rows.npy").astype(np.int64)], 1)
assert dev_c.shape == (4000, 200) and test_c.shape == (19858, 200)
assert not (np.diff(np.sort(test_c, 1), 1) == 0).any()

# alignment checks: DEV pre-CSLS hits must be 3179; submitted CSV top-10 must sit inside test_c and overlap the mean-score top-10
order = np.argsort(-dev_s, 1, kind="stable")
dev_top = np.take_along_axis(dev_c, order, 1)
assert int((dev_top[:, :10] == gold[:, None]).any(1).sum()) == 3179
test_m = test_s5.mean(0)
t_order = np.argsort(-test_m, 1, kind="stable"); test_top = np.take_along_axis(test_c, t_order, 1)
with open(ROOT / "runs/sub_base23_inner5_20261206/2024320196_final.csv", newline="", encoding="utf-8") as h:
    rows = list(csv.reader(h))[1:]
assert [r[0] for r in rows] == [q["query_id"] for q in dataset.test]
sub = np.asarray([[pos[i] for i in r[1:11]] for r in rows])
inside = np.mean([set(sub[q]) <= set(test_c[q]) for q in range(len(sub))])
ov = np.mean([len(set(sub[q]) & set(test_top[q, :10])) for q in range(len(sub))])
out("ALIGN", {"csv_rows_inside_pool": float(inside), "csv_vs_mean_pre_csls_top10_overlap": round(float(ov), 3),
              "csv_top1_eq_mean_top1": float(np.mean(sub[:, 0] == test_top[:, 0]))})

# pool composition
out("POOL_SHARE", {"dev_pool_cells_train16": round(float(tr16[dev_c].mean()), 4),
                   "test_pool_cells_train16": round(float(tr16[test_c].mean()), 4),
                   "test_pool_cells_devgold4k": round(float(dg4[test_c].mean()), 4),
                   "test_pool_cells_train20": round(float(tr20[test_c].mean()), 4),
                   "dev_pool_cells_devgold4k_excl_own_gold": round(float((dg4[dev_c] & (dev_c != gold[:, None])).mean()), 4)})


def margin(s):
    p = np.sort(s, 1)
    return p[:, -1] - p[:, -2]


# confidence bins defined on DEV margin quantiles; test uses a single fold model (same scale as DEV OOF) and the mean
dm = margin(dev_s)
edges = np.quantile(dm, np.linspace(0, 1, 11))
dev_bin = np.clip(np.searchsorted(edges, dm, side="right") - 1, 0, 9)
dev_top1 = dev_top[:, 0]
dev_rows = []
for b in range(10):
    m = dev_bin == b
    prec = float((dev_top1[m] == gold[m]).mean())
    wrong = m & (dev_top1 != gold)
    dev_rows.append({"bin": b, "n": int(m.sum()), "prec1": round(prec, 4), "top1_train16": round(float(tr16[dev_top1[m]].mean()), 4),
                     "wrong_top1_train16": round(float(tr16[dev_top1[wrong]].mean()), 4) if wrong.any() else None,
                     "wrong_top1_devgold_other": round(float(dg4[dev_top1[wrong]].mean()), 4) if wrong.any() else None})
out("DEV_BINS", dev_rows)

for name, s in (("fold0", test_s5[0]), ("mean5", test_m)):
    tm = margin(s)
    tb = np.clip(np.searchsorted(edges, tm, side="right") - 1, 0, 9)
    t1 = test_c[np.arange(len(s)), np.argmax(s, 1)]
    rows_b = []
    for b in range(10):
        m = tb == b
        prec = dev_rows[b]["prec1"]
        q16 = dev_rows[b]["wrong_top1_train16"] or 0.0
        r20 = float(tr20[t1[m]].mean())
        # error floor if f = 0: wrong share x (train16 share among wrong DEV top-1s) x 20/16 scale-up for the larger train set
        floor = (1 - prec) * q16 * 20 / 16
        rows_b.append({"bin": b, "n": int(m.sum()), "dev_prec1": prec, "top1_train20": round(r20, 4),
                       "top1_train16": round(float(tr16[t1[m]].mean()), 4), "top1_devgold4k": round(float(dg4[t1[m]].mean()), 4),
                       "floor_if_f0": round(floor, 4), "f_hat": round(max(0.0, (r20 - floor) / prec), 4)})
    out(f"TEST_BINS_{name}", rows_b)
    out(f"TEST_TOTAL_{name}", {"top1_train20": round(float(tr20[t1].mean()), 4), "top1_train16": round(float(tr16[t1].mean()), 4),
                               "top1_devgold4k": round(float(dg4[t1].mean()), 4)})

    # distinctness: collisions of top-1 items among confident queries (DEV prec >= ~0.95 bins)
    hi_bins = [b for b in range(10) if dev_rows[b]["prec1"] >= 0.95]
    hi = np.isin(tb, hi_bins)
    vals, cnt = np.unique(t1[hi], return_counts=True)
    shared = np.isin(t1[hi], vals[cnt >= 2])
    out(f"TEST_COLLISIONS_{name}", {"hi_bins": hi_bins, "n_hi": int(hi.sum()), "hi_top1_unique_items": int(len(vals)),
                                    "hi_queries_sharing_top1": int(shared.sum()), "share_rate": round(float(shared.mean()), 4)})

hi_bins = [b for b in range(10) if dev_rows[b]["prec1"] >= 0.95]
hd = np.isin(dev_bin, hi_bins)
vals, cnt = np.unique(dev_top1[hd], return_counts=True)
out("DEV_COLLISIONS", {"n_hi": int(hd.sum()), "hi_queries_sharing_top1": int(np.isin(dev_top1[hd], vals[cnt >= 2]).sum())})

# how much the train20 exclusion would touch the current test top-10 (pre-CSLS mean and the submitted CSV)
out("TEST_TOP10_TRAIN20", {"mean_pre_csls_cells": round(float(tr20[test_top[:, :10]].mean()), 4),
                           "csv_cells": round(float(tr20[sub].mean()), 4), "csv_top1": round(float(tr20[sub[:, 0]].mean()), 4)})
np.savez(SP / "c40_arrays.npz", dev_c=dev_c, test_c=test_c, dev_s=dev_s, test_m=test_m, gold=gold, tr16=tr16, tr20=tr20)
print("C40DONE")
