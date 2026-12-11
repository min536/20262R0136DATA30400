"""Prior-free 9-column known-review submission CSV (2026-12-07 decision). DOES NOT SUBMIT.

S1 = 0.50 design, review TF-IDF vocabulary/IDF fit on the 20,000 labeled train_gold review sets only (test reviews are
only transformed), test prior offset 0, fixed CSLS (k=10, 0.35, median) with the test score bank as in earlier
submissions. Candidates and base23 scores come from their original builders; no c40 output, no test-overlap estimate and
no runs/stack_ceiling_20261201 input. Prints aggregates only (no review or product text).

Run from the project root:
  .venv-rerank/bin/python operations/known_review/c52_no_prior_9col_csv.py --out runs/<fresh run id>
"""
import argparse
import csv
import gc
import hashlib
import json
import random
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from sklearn.feature_extraction.text import TfidfVectorizer

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "operations"), str(ROOT / "src")]

random.seed(42)
np.random.seed(42)
try:
    import torch

    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)
except ImportError:  # the known-review step itself is numpy/scipy only
    torch = None

from build_p3_final_submission import build_base8_200  # noqa: E402
from eval_p4_ranker_precheck import A2_EXTRA_DIR  # noqa: E402
from eval_p4a_electra_r4 import BASE_INNER5_NPZ, EXPECTED_BASE_INNER5_SHA  # noqa: E402
from hubness_rerank_probe import Bank  # noqa: E402
from reviewmatch.preparation import load_frozen  # noqa: E402
from reviewmatch.predictions import validate_prediction_file, write_predictions  # noqa: E402
import u50_feature_eval as evaluation  # noqa: E402
import u50_score_upgrade as base_builder  # noqa: E402

S1_RATIO = 0.50
TEST_PRIOR_OFFSET = 0.0
CSLS_ARGS = (10, 0.35, "median")
YEAR = 365.25 * 86400.0
EXPECTED_DEV_BASE = (3179, 3217)
EXPECTED_DEV_NINE = (3352, 3378)
NAMES = ["base", "known", "z_text", "z_time", "z_rating", "top1_text", "top1_time", "z_text*z_time", "z_nearest_time"]
U50_DEV = ROOT / "runs/u50_eval_validation_20261110/baseline/u50_dev.npz"
SPLIT = ROOT / "runs/bm25_baseline_20261028/split.json"
VERIFIED_NINE = ROOT / "runs/known_review_h4_dev_20261207_Q5VVW4/p50.npz"
COMPARE_CSVS = {
    "base23_csls_59428530": ROOT / "runs/sub_base23_inner5_20261206/2024320196_final.csv",
    "B_prior_59473599_excluded": ROOT / "runs/sub_known_prior_csls_20261207/2024320196_final.csv",
    "nine_prior_6b83c2ff": ROOT / "runs/known_review_timegap_20261207_1526/2024320196_final.csv",
    "nine_noprior_s045_20620242": ROOT / "runs/known_review_timegap_no_prior_20261207/2024320196_final.csv",
}


def say(tag, obj):
    print("C52", tag, json.dumps(obj, ensure_ascii=False), flush=True)


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def join(reviews):
    return " \n ".join(str(rv.get("text") or "") for rv in reviews)


def seconds(groups):
    return np.array([[rv["timestamp"] / 1000.0 for rv in g] for g in groups], dtype=np.float64)


def summary(groups):
    years = seconds(groups) / YEAR + 1970
    rating = [np.mean([float(rv.get("rating") or 0) for rv in g]) for g in groups]
    return np.column_stack([np.median(years, 1), rating])


def zin(x, known):
    cnt = known.sum(1, keepdims=True).clip(1)
    mu = (x * known).sum(1, keepdims=True) / cnt
    sd = np.sqrt((((x - mu) * known) ** 2).sum(1, keepdims=True) / cnt).clip(1e-6)
    return np.where(known, (x - mu) / sd, 0.0).astype(np.float32)


def top1(x, known):
    m = np.where(known, x, -np.inf)
    return (known & (m == m.max(1, keepdims=True))).astype(np.float32)


def evidence(xq, qsum, qsec, cands, bank, n_items):
    """bank: list of (catalog rows, doc TF-IDF rows, doc summaries, doc review seconds); disjoint item sets."""
    kind = np.full(n_items, -1)
    row = np.full(n_items, -1)
    for b, (items, *_rest) in enumerate(bank):
        assert (kind[items] == -1).all(), "an item appears in two bank parts"
        kind[items], row[items] = b, np.arange(len(items))
    ck, cr = kind[cands], row[cands]
    known = ck >= 0
    rr = np.zeros(cands.shape, np.float32)
    tg = np.zeros_like(rr)
    rg = np.zeros_like(rr)
    nt = np.zeros(cands.shape, np.float64)
    for q in range(len(cands)):
        a = xq[q].T
        for b, (_items, xm, sm, tm) in enumerate(bank):
            js = np.flatnonzero(ck[q] == b)
            if js.size == 0:
                continue
            rs = cr[q, js]
            rr[q, js] = (xm[rs] @ a).toarray().ravel()
            tg[q, js] = -np.log(0.1 + np.abs(sm[rs, 0] - qsum[q, 0]))
            rg[q, js] = -np.abs(sm[rs, 1] - qsum[q, 1])
            gap = np.abs(qsec[q][None, :, None] - tm[rs][:, None, :]).min(-1)
            nt[q, js] = -np.log(0.1 + np.median(gap, -1) / YEAR)
    return known, rr, tg, rg, nt


def design(base, known, rr, tg, rg, nt):
    zr, zt, zg = zin(rr, known), zin(tg, known), zin(rg, known)
    return np.stack([base, known.astype(np.float32), zr, zt, zg, top1(rr, known), top1(tg, known), zr * zt,
                     zin(nt, known)], 2)


def fit(x, labels, rows):
    xr, y = x[rows], labels[rows]

    def objective(w):
        s = xr @ w
        s = s - s.max(1, keepdims=True)
        e = np.exp(s)
        p = e / e.sum(1, keepdims=True)
        ll = (s[y] - np.log(e.sum(1))).sum()
        g = (xr[y] - (p[:, :, None] * xr).sum(1)).sum(0)
        return -ll + 0.5 * (w[1:] ** 2).sum(), -g + np.r_[0, w[1:]]

    w0 = np.zeros(x.shape[2])
    w0[0] = 1.0
    return minimize(objective, w0, jac=True, method="L-BFGS-B").x


def csls(scores, cands):
    return Bank(scores / scores.std(), cands).csls(*CSLS_ARGS)


def top10(scores, cands):
    return np.take_along_axis(cands, np.argsort(-scores, 1, kind="stable")[:, :10], 1)


def read_top10(path, pos):
    with open(path, newline="", encoding="utf-8") as h:
        rows = list(csv.reader(h))[1:]
    return [r[0] for r in rows], np.asarray([[pos[i] for i in r[1:11]] for r in rows])


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    out = args.out.resolve()
    assert out.is_dir() and not (out / "2024320196_final.csv").exists()

    # ---- inputs and provenance ----
    base_sha = sha256(BASE_INNER5_NPZ)
    assert base_sha == EXPECTED_BASE_INNER5_SHA, base_sha
    dataset, _split, training, dev = load_frozen("../project_release", "runs/bm25_baseline_20261028")
    catalog_ids = [c["item_id"] for c in dataset.catalog]
    pos = {item: i for i, item in enumerate(catalog_ids)}
    n_items = len(catalog_ids)
    gold = np.array([pos[r["item_id"]] for r in dev])
    tr_item = np.array([pos[r["item_id"]] for r in training])
    assert len(set(tr_item)) == 16000 and len(set(gold)) == 4000 and not set(tr_item) & set(gold)
    assert np.median([rv["timestamp"] for rv in training[0]["reviews"]]) > 1e11  # milliseconds
    with np.load(U50_DEV) as z:
        assert np.array_equal(z["gold"], gold) and z["query_ids"].tolist() == [r["query_id"] for r in dev]
        dev_extra = np.load(A2_EXTRA_DIR / "dev_extra50_rows.npy", allow_pickle=False)
        cands = np.column_stack((z["candidates"], dev_extra)).astype(np.int64)
        fold = z["fold_of"].copy()
    test_extra = np.load(A2_EXTRA_DIR / "test_extra50_rows.npy", allow_pickle=False)
    provenance = {"base23_inner5_npz": base_sha, "u50_dev_npz": sha256(U50_DEV), "split_json": sha256(SPLIT),
                  "dev_extra50_rows": sha256(A2_EXTRA_DIR / "dev_extra50_rows.npy"),
                  "test_extra50_rows": sha256(A2_EXTRA_DIR / "test_extra50_rows.npy"), "s1_ratio": S1_RATIO,
                  "test_prior_offset": TEST_PRIOR_OFFSET, "csls": list(CSLS_ARGS)}

    # ---- test candidates from the same builder as the base23 submission; DEV rebuilt as an alignment check ----
    context = evaluation.load_u50("../project_release", "runs/bm25_baseline_20261028", "experiments/u50_feature_eval.json")
    bound = base_builder.bind_inputs(context["plan"], context["dataset"])
    bound["plan_screen"] = context["plan"]["screen"]
    assert list(bound["item_ids"]) == catalog_ids
    assert np.array_equal(np.asarray(context["gold"]), gold) and np.array_equal(np.asarray(context["fold_of"]), fold)
    dev_signals = base_builder.load_split(bound, "dev", context["dev"])
    dev_rebuilt, _ = build_base8_200(dev_signals, bound, "dev", dev_extra)
    assert np.array_equal(dev_rebuilt, cands), "builder DEV candidates differ from u50_dev + extra50"
    del dev_signals, dev_rebuilt
    gc.collect()
    test_signals = base_builder.load_split(bound, "test", context["dataset"].test)
    test_qids = list(test_signals["query_ids"])
    assert test_qids == [r["query_id"] for r in dataset.test]
    test_c, _ = build_base8_200(test_signals, bound, "test", test_extra)
    test_c = test_c.astype(np.int64)
    assert test_c.shape == (len(test_qids), 200)
    del test_signals, bound, context
    gc.collect()
    say("CANDIDATES", {"dev_builder_equal": True, "test_shape": list(test_c.shape)})

    # ---- base23 scores ----
    with np.load(BASE_INNER5_NPZ, allow_pickle=False) as z:
        dev_s = z["dev_scores"].astype(np.float64)
        test_m = z["test_scores"].astype(np.float64).mean(0)
    base = (dev_s / dev_s.std()).astype(np.float32)
    tbase = (test_m / test_m.std()).astype(np.float32)
    labels = cands == gold[:, None]
    inpool = labels.any(1)
    base_hits = (top10(base, cands) == gold[:, None]).any(1), (top10(csls(base.astype(np.float64), cands), cands) == gold[:, None]).any(1)
    say("DEV_BASE23", [int(h.sum()) for h in base_hits])
    assert tuple(int(h.sum()) for h in base_hits) == EXPECTED_DEV_BASE

    # ---- S1 split (c49 RNG order) and the review TF-IDF on labeled train_gold reviews only ----
    rng = np.random.default_rng(42)
    perm_dev = [rng.permutation(5) for _ in dev]
    draw = rng.random(len(dev))
    perm_tr = [rng.permutation(5)[:2] for _ in training]
    known_gold = draw < S1_RATIO
    split_a = [[r["reviews"][i] for i in p[:3]] for r, p in zip(dev, perm_dev)]
    split_b = [[r["reviews"][i] for i in p[3:]] for r, p in zip(dev, perm_dev)]
    tr2 = [[r["reviews"][i] for i in p] for r, p in zip(training, perm_tr)]
    vec = TfidfVectorizer(sublinear_tf=True, ngram_range=(1, 2), min_df=2, max_df=0.5, stop_words="english", dtype=np.float32)
    vec.fit([join(r["reviews"]) for r in training] + [join(r["reviews"]) for r in dev])  # no test documents
    say("TFIDF", {"fit_documents": len(training) + len(dev), "vocabulary": len(vec.vocabulary_)})

    # ---- DEV S1 design, nested evaluation and full-DEV weights ----
    xa, xb, xt2 = (vec.transform([join(g) for g in grp]).tocsr() for grp in (split_a, split_b, tr2))
    kq = np.flatnonzero(known_gold)
    dev_bank = [(tr_item, xt2, summary(tr2), seconds(tr2)),
                (gold[kq], xb[kq], summary(split_b)[kq], seconds(split_b)[kq])]
    known, rr, tg, rg, nt = evidence(xa, summary(split_a), seconds(split_a), cands, dev_bank, n_items)
    x_dev = design(base, known, rr, tg, rg, nt)
    sc = np.zeros(cands.shape)
    fold_w = []
    for f in np.unique(fold):
        w = fit(x_dev, labels, (fold != f) & inpool)
        fold_w.append(w)
        sc[fold == f] = x_dev[fold == f] @ w
    nine = np.stack([(top10(sc, cands) == gold[:, None]).any(1), (top10(csls(sc, cands), cands) == gold[:, None]).any(1)])
    say("DEV_NINE_NESTED", [int(h.sum()) for h in nine])
    assert tuple(int(h.sum()) for h in nine) == EXPECTED_DEV_NINE
    with np.load(VERIFIED_NINE) as z:
        same = bool(np.array_equal(z["nine"], nine)) and bool(np.array_equal(z["known_gold"], known_gold))
    say("DEV_NINE_EQUALS_VERIFIED_PER_QUERY", same)
    assert same
    w_full = fit(x_dev, labels, inpool)
    say("WEIGHTS_FULL_DEV", dict(zip(NAMES, np.round(w_full, 4).tolist())))
    del xa, xb, xt2, dev_bank, rr, tg, rg, nt, x_dev
    gc.collect()

    # ---- test: known docs = train20 items (5 reviews), query = test 5 reviews, prior offset 0, CSLS ----
    xt5 = vec.transform([join(r["reviews"]) for r in training]).tocsr()
    xd5 = vec.transform([join(r["reviews"]) for r in dev]).tocsr()
    xq5 = vec.transform([join(r["reviews"]) for r in dataset.test]).tocsr()
    groups_tr = [r["reviews"] for r in training]
    groups_dev = [r["reviews"] for r in dev]
    groups_test = [r["reviews"] for r in dataset.test]
    test_bank = [(tr_item, xt5, summary(groups_tr), seconds(groups_tr)), (gold, xd5, summary(groups_dev), seconds(groups_dev))]
    tk, trr, ttg, trg, tnt = evidence(xq5, summary(groups_test), seconds(groups_test), test_c, test_bank, n_items)
    x_test = design(tbase, tk, trr, ttg, trg, tnt)
    w_test = w_full.copy()
    w_test[1] += TEST_PRIOR_OFFSET
    st = x_test @ w_test
    top = top10(csls(st, test_c), test_c)
    csv_path = out / "2024320196_final.csv"
    write_predictions(csv_path, test_qids, [[catalog_ids[i] for i in row] for row in top], catalog_ids)
    validate_prediction_file(csv_path, test_qids, catalog_ids)
    with open(csv_path, newline="", encoding="utf-8") as h:
        rows = list(csv.reader(h))
    fmt = {"rows": len(rows) - 1, "header": rows[0], "qid_order_equal_test": [r[0] for r in rows[1:]] == test_qids,
           "every_row_10_distinct_valid_ids": all(len(r) == 11 and len(set(r[1:])) == 10 and set(r[1:]) <= set(catalog_ids)
                                                 for r in rows[1:])}
    assert fmt["rows"] == 19858 and fmt["qid_order_equal_test"] and fmt["every_row_10_distinct_valid_ids"]
    csv_sha = sha256(csv_path)
    say("CSV", {"sha256": csv_sha, **fmt})

    # ---- prediction-to-prediction comparisons (no answer information) ----
    comparisons = {}
    for name, path in COMPARE_CSVS.items():
        if not path.exists():
            comparisons[name] = "missing"
            continue
        qids, other = read_top10(path, pos)
        assert qids == test_qids
        ov = np.array([len(set(a) & set(b)) for a, b in zip(top, other)])
        comparisons[name] = {"sha256": sha256(path), "mean_top10_overlap": round(float(ov.mean()), 3),
                             "rows_identical_set": int((ov == 10).sum()), "top1_equal": round(float((top[:, 0] == other[:, 0]).mean()), 4)}
    say("COMPARE", comparisons)

    np.savez(out / "dev_nested_hits.npz", nine=nine, known_gold=known_gold, fold_weights=np.asarray(fold_w), w_full=w_full)
    (out / "summary.json").write_text(json.dumps({
        "csv_sha256": csv_sha, "format": fmt, "dev_base23_pre_post": list(EXPECTED_DEV_BASE),
        "dev_nine_nested_pre_post": [int(h.sum()) for h in nine], "dev_nine_equals_verified_per_query": same,
        "weights_full_dev": dict(zip(NAMES, w_full.tolist())), "fold_weights_mean": dict(zip(NAMES, np.mean(fold_w, 0).tolist())),
        "inputs": provenance, "compare": comparisons, "submitted": False}, ensure_ascii=False, indent=2))
    (out / "2024320196_final.csv.sha256").write_text(f"{csv_sha}  2024320196_final.csv\n")
    print("C52DONE", flush=True)


if __name__ == "__main__":
    main()
