"""C-check 51: does the Bayes adjustment of the 'known' offset help when the known-gold share differs from the fitting mix?
Weights fitted on S1 with 45% known golds (c50 w_all) are applied to S1 variants with 25% and 70% known golds, with and without
adj = log(prior_ratio_variant / prior_ratio_fit). Supports or rejects candidate B (test share ~48%, prior ratio 1.47 vs 1.035).
Zero API, CPU, aggregates only."""
import json
import sys
import os
from pathlib import Path

import numpy as np

ROOT = Path.cwd()
SP = Path(os.environ["KNOWN_REVIEW_RUN"]).resolve()
sys.path.insert(0, str(ROOT / "operations")); sys.path.insert(0, str(ROOT / "src"))
from reviewmatch.preparation import load_frozen  # noqa: E402
from sklearn.feature_extraction.text import TfidfVectorizer  # noqa: E402


def out(tag, obj):
    print(tag, json.dumps(obj, ensure_ascii=False), flush=True)


rng = np.random.default_rng(42)
dataset, split, training, dev = load_frozen("../project_release", "runs/bm25_baseline_20261028")
pos = {it["item_id"]: i for i, it in enumerate(dataset.catalog)}
A = np.load(SP / "c40_arrays.npz")
dev_c, dev_s, gold = A["dev_c"], A["dev_s"], A["gold"]
nq = len(dev)
SCALE = 1000.0 if np.median([rv["timestamp"] for rv in training[0]["reviews"]]) > 1e11 else 1.0
w_all = np.load(SP / "c50_arrays.npz")["w_all"]


def join(rvs):
    return " \n ".join(str(rv.get("text") or "") for rv in rvs)


def summ(rvs):
    t = np.asarray([rv["timestamp"] for rv in rvs], np.float64) / SCALE / (365.25 * 86400) + 1970
    return float(np.median(t)), float(np.mean([float(rv.get("rating") or 0) for rv in rvs]))


splitA, splitB = [], []
for r in dev:
    p = rng.permutation(5); splitA.append([r["reviews"][i] for i in p[:3]]); splitB.append([r["reviews"][i] for i in p[3:]])
K45 = rng.random(nq) < 0.45
tr2 = [[r["reviews"][i] for i in rng.permutation(5)[:2]] for r in training]
vec = TfidfVectorizer(sublinear_tf=True, ngram_range=(1, 2), min_df=2, max_df=0.5, stop_words="english", dtype=np.float32)
vec.fit([join(r["reviews"]) for r in training] + [join(r["reviews"]) for r in dev] + [join(r["reviews"]) for r in dataset.test])
XA = vec.transform([join(x) for x in splitA]).tocsr(); XB = vec.transform([join(x) for x in splitB]).tocsr()
XT2 = vec.transform([join(x) for x in tr2]).tocsr()
qA = np.asarray([summ(x) for x in splitA]); qB = np.asarray([summ(x) for x in splitB]); kT2 = np.asarray([summ(x) for x in tr2])
tr_item = [int(pos[r["item_id"]]) for r in training]
labels = dev_c == gold[:, None]; inpool = labels.any(1)
base = (dev_s / dev_s.std()).astype(np.float32)


def evidence(K):
    docs = {it: (XT2, kT2, r) for r, it in enumerate(tr_item)}
    docs.update({int(gold[q]): (XB, qB, q) for q in np.flatnonzero(K)})
    known = np.zeros((nq, 200), bool); rr = np.zeros((nq, 200), np.float32); tg = np.zeros((nq, 200), np.float32); rg = np.zeros((nq, 200), np.float32)
    for q in range(nq):
        groups = {}
        for j, it in enumerate(dev_c[q]):
            d = docs.get(int(it))
            if d is not None:
                groups.setdefault(id(d[0]), (d[0], d[1], []))[2].append((j, d[2]))
        a = XA[q].T
        for Xm, sm, lst in groups.values():
            js, rs = map(list, zip(*lst))
            known[q, js] = True; rr[q, js] = (Xm[rs] @ a).toarray().ravel()
            tg[q, js] = -np.log(0.1 + np.abs(sm[rs, 0] - qA[q, 0])); rg[q, js] = -np.abs(sm[rs, 1] - qA[q, 1])
    return known, rr, tg, rg


def zin(x, known):
    cnt = known.sum(1, keepdims=True).clip(1); mu = (x * known).sum(1, keepdims=True) / cnt
    sd = np.sqrt((((x - mu) * known) ** 2).sum(1, keepdims=True) / cnt).clip(1e-6)
    return np.where(known, (x - mu) / sd, 0.0).astype(np.float32)


def top1(x, known):
    m = np.where(known, x, -np.inf)
    return (known & (m == m.max(1, keepdims=True))).astype(np.float32)


def design(known, rr, tg, rg):
    zr, zt, zg = zin(rr, known), zin(tg, known), zin(rg, known)
    return np.stack([base, known.astype(np.float32), zr, zt, zg, top1(rr, known), top1(tg, known), zr * zt], 2)


def hits(sc):
    return (np.take_along_axis(dev_c, np.argsort(-sc, 1, kind="stable")[:, :10], 1) == gold[:, None]).any(1)


def ratio(K, known):
    kin = (K & inpool).mean(); kp = known.sum(1).mean()
    return (kin / kp) / ((1 - kin) / (200 - kp))


kn45 = evidence(K45)[0]
r_fit = ratio(K45, kn45)
u = np.random.default_rng(99).random(nq)
for f in (0.25, 0.45, 0.70, 0.90):
    Kf = u < f
    known, rr, tg, rg = evidence(Kf)
    X = design(known, rr, tg, rg)
    adj = float(np.log(ratio(Kf, known) / r_fit))
    h_no = hits(X @ w_all); w2 = w_all.copy(); w2[1] += adj; h_adj = hits(X @ w2)
    base_h = hits(base)
    best = max(((d, int(hits(X @ (w_all + np.r_[0, d, 0, 0, 0, 0, 0, 0])).sum())) for d in np.linspace(-1, 1.5, 11)), key=lambda t: t[1])
    out(f"KNOWN_SHARE_{f}", {"base": int(base_h.sum()), "w_fit_no_adj": int(h_no.sum()), "w_fit_bayes_adj": int(h_adj.sum()), "adj": round(adj, 3),
                             "oracle_best_offset_shift": [round(best[0], 2), best[1]]})
print("C51DONE")
