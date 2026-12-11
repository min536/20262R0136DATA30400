"""C-check 49: listwise linear (conditional logit) combination of base23 with known-item evidence: review text similarity, review
time closeness, rating closeness (zero API, CPU, aggregates only).
Simulation S1 (self-split; query side A = 3 reviews, known side = 2 reviews for every known item; random 45% of DEV golds known)
is the conservative DEV proxy whose text-signal strength matched test at 3v2 (c43) and whose time signal holds on base misses (c48).
All evidence features are z-scored within the query's known candidates and zero for unknown ones; 'known' offset kept (S1 mix ~ test mix).
Nested inner5 (archived folds), paired bootstrap 10,000 seed 42, controls: permuted known side, N(0,1) columns.
Also prints within-pool rank-1 of each evidence on test group T (5v5) vs S1 known-gold base misses."""
import json
import sys
import os
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from sklearn.feature_extraction.text import TfidfVectorizer

ROOT = Path.cwd()
SP = Path(os.environ["KNOWN_REVIEW_RUN"]).resolve()
sys.path.insert(0, str(ROOT / "operations")); sys.path.insert(0, str(ROOT / "src"))
from reviewmatch.preparation import load_frozen  # noqa: E402


def out(tag, obj):
    print(tag, json.dumps(obj, ensure_ascii=False), flush=True)


rng = np.random.default_rng(42)
dataset, split, training, dev = load_frozen("../project_release", "runs/bm25_baseline_20261028")
pos = {it["item_id"]: i for i, it in enumerate(dataset.catalog)}
A = np.load(SP / "c40_arrays.npz")
dev_c, dev_s, gold, tr20, test_c, test_m = (A[k] for k in ("dev_c", "dev_s", "gold", "tr20", "test_c", "test_m"))
fold_of = np.load(ROOT / "runs/stack_ceiling_20261201/cache/base.npz")["fold_of"]
nq = len(dev)
SCALE = 1000.0 if np.median([rv["timestamp"] for rv in training[0]["reviews"]]) > 1e11 else 1.0


def join(rvs):
    return " \n ".join(str(rv.get("text") or "") for rv in rvs)


def summ(rvs):
    t = np.asarray([rv["timestamp"] for rv in rvs], np.float64) / SCALE / (365.25 * 86400) + 1970
    return float(np.median(t)), float(np.mean([float(rv.get("rating") or 0) for rv in rvs]))


# S1 split (same RNG order as c43/c47)
splitA, splitB = [], []
for r in dev:
    p = rng.permutation(5); splitA.append([r["reviews"][i] for i in p[:3]]); splitB.append([r["reviews"][i] for i in p[3:]])
K = rng.random(nq) < 0.45
tr2 = [[r["reviews"][i] for i in rng.permutation(5)[:2]] for r in training]
vec = TfidfVectorizer(sublinear_tf=True, ngram_range=(1, 2), min_df=2, max_df=0.5, stop_words="english", dtype=np.float32)
vec.fit([join(r["reviews"]) for r in training] + [join(r["reviews"]) for r in dev] + [join(r["reviews"]) for r in dataset.test])
XA = vec.transform([join(x) for x in splitA]).tocsr(); XB = vec.transform([join(x) for x in splitB]).tocsr()
XT2 = vec.transform([join(x) for x in tr2]).tocsr()
XT5 = vec.transform([join(r["reviews"]) for r in training]).tocsr(); XD5 = vec.transform([join(r["reviews"]) for r in dev]).tocsr()
XQ5 = vec.transform([join(r["reviews"]) for r in dataset.test]).tocsr()
tr_item = [int(pos[r["item_id"]]) for r in training]

qA = np.asarray([summ(x) for x in splitA]); qB = np.asarray([summ(x) for x in splitB])
kT2 = np.asarray([summ(x) for x in tr2]); kT5 = np.asarray([summ(r["reviews"]) for r in training])
kD5 = np.asarray([summ(r["reviews"]) for r in dev]); qT5 = np.asarray([summ(r["reviews"]) for r in dataset.test])


def evidence(Xq, qsum, cands, docs):
    """docs: item -> (Xmat, summ_array, row). returns known mask and raw evidence arrays (rr, -log time gap, -|rating diff|)."""
    n = len(cands)
    known = np.zeros((n, 200), bool); rr = np.zeros((n, 200), np.float32); tg = np.zeros((n, 200), np.float32); rg = np.zeros((n, 200), np.float32)
    for q in range(n):
        groups = {}
        for j, it in enumerate(cands[q]):
            d = docs.get(int(it))
            if d is not None:
                groups.setdefault(id(d[0]), (d[0], d[1], []))[2].append((j, d[2]))
        a = Xq[q].T
        for Xm, sm, lst in groups.values():
            js, rs = map(list, zip(*lst))
            known[q, js] = True
            rr[q, js] = (Xm[rs] @ a).toarray().ravel()
            tg[q, js] = -np.log(0.1 + np.abs(sm[rs, 0] - qsum[q, 0]))
            rg[q, js] = -np.abs(sm[rs, 1] - qsum[q, 1])
    return known, rr, tg, rg


def zin(x, known):
    cnt = known.sum(1, keepdims=True).clip(1)
    mu = (x * known).sum(1, keepdims=True) / cnt
    sd = np.sqrt((((x - mu) * known) ** 2).sum(1, keepdims=True) / cnt).clip(1e-6)
    return np.where(known, (x - mu) / sd, 0.0).astype(np.float32)


def top1(x, known):
    m = np.where(known, x, -np.inf)
    return (known & (m == m.max(1, keepdims=True))).astype(np.float32)


def design(base, known, rr, tg, rg):
    zr, zt, zg = zin(rr, known), zin(tg, known), zin(rg, known)
    return np.stack([base, known.astype(np.float32), zr, zt, zg, top1(rr, known), top1(tg, known), zr * zt], 2)


NAMES = ["base", "known", "z_text", "z_time", "z_rating", "top1_text", "top1_time", "z_text*z_time"]
base = (dev_s / dev_s.std()).astype(np.float32)
labels = dev_c == gold[:, None]; inpool = labels.any(1)
top_base = np.take_along_axis(dev_c, np.argsort(-base, 1, kind="stable")[:, :10], 1)
h0 = (top_base == gold[:, None]).any(1)


def fit(X, rows):
    Xr = X[rows & inpool]; Y = labels[rows & inpool]

    def f(w):
        s = Xr @ w; s = s - s.max(1, keepdims=True); e = np.exp(s); P = e / e.sum(1, keepdims=True)
        ll = (s[Y] - np.log(e.sum(1))).sum()
        g = (Xr[Y] - (P[:, :, None] * Xr).sum(1)).sum(0)
        return -ll + 0.5 * (w[1:] ** 2).sum(), -g + np.r_[0, w[1:]]
    w0 = np.zeros(X.shape[2]); w0[0] = 1.0
    return minimize(f, w0, jac=True, method="L-BFGS-B").x


def nested(X):
    sc = np.zeros((nq, 200)); ws = []
    for f in np.unique(fold_of):
        w = fit(X, fold_of != f); ws.append(w)
        te = fold_of == f; sc[te] = X[te] @ w
    return sc, np.mean(ws, 0)


def hits(sc):
    return (np.take_along_axis(dev_c, np.argsort(-sc, 1, kind="stable")[:, :10], 1) == gold[:, None]).any(1)


def boot(h, seed=42, n=10000):
    d = h.astype(int) - h0.astype(int)
    s = d[np.random.default_rng(seed).integers(0, nq, (n, nq))].sum(1)
    return int(d.sum()), [float(np.percentile(s, 2.5)), float(np.percentile(s, 97.5))], int((d > 0).sum()), int((d < 0).sum())


def report(tag, X, extra=None):
    sc, w = nested(X)
    h = hits(sc); tot, ci, W, L = boot(h)
    gk = K & inpool
    out(tag, {"hits": int(h.sum()), "delta": tot, "ci95": ci, "W": W, "L": L, "gold_known": f"{int(h[gk].sum())}/{int(gk.sum())} (base {int(h0[gk].sum())})",
              "gold_unknown": f"{int(h[~gk].sum())}/{int((~gk).sum())} (base {int(h0[~gk].sum())})",
              "mean_w": dict(zip(extra or NAMES, np.round(w, 3).tolist()))})
    return sc, w


s1_docs = {it: (XT2, kT2, r) for r, it in enumerate(tr_item)}
s1_docs.update({int(gold[q]): (XB, qB, q) for q in np.flatnonzero(K)})
known, rr, tg, rg = evidence(XA, qA, dev_c, s1_docs)
gk_miss = K & inpool & ~h0
gj = np.argmax(labels, 1)
for nm, x in (("text", rr), ("time", tg), ("rating", rg)):
    m = np.where(known, x, -np.inf); rk = 1 + (m > m[np.arange(nq), gj][:, None]).sum(1)
    out(f"S1_rank1_{nm}", {"known_gold_base_miss": round(float((rk[gk_miss] == 1).mean()), 4), "known_gold_all": round(float((rk[K & inpool] == 1).mean()), 4)})

X = design(base, known, rr, tg, rg)
report("S1_BASE_ONLY_LOGIT", X[:, :, :1], ["base"])
report("S1_TEXT_ONLY", X[:, :, [0, 1, 2, 5]], ["base", "known", "z_text", "top1_text"])
report("S1_TIME_ONLY", X[:, :, [0, 1, 3, 6]], ["base", "known", "z_time", "top1_time"])
sc_full, w_full = report("S1_FULL", X)
perm = np.random.default_rng(7).permutation(len(s1_docs))
keys = list(s1_docs); vals = [s1_docs[k] for k in keys]
pk, prr, ptg, prg = evidence(XA, qA, dev_c, {k: vals[j] for k, j in zip(keys, perm)})
report("CTRL_PERMUTED_FULL", design(base, pk, prr, ptg, prg))
nr = np.random.default_rng(12345)
report("CTRL_NOISE", np.concatenate([X[:, :, :2], nr.standard_normal((nq, 200, 6)).astype(np.float32) * known[:, :, None]], 2))

# test side (5v5, exact train docs): within-pool rank-1 of each evidence for group T, and how much the S1-fitted model changes test
p = np.sort(dev_s, 1); dm = p[:, -1] - p[:, -2]; edges = np.quantile(dm, np.linspace(0, 1, 11))
pt = np.sort(test_m, 1); tmg = pt[:, -1] - pt[:, -2]
tb = np.clip(np.searchsorted(edges, tmg, side="right") - 1, 0, 9)
docs_t = {it: (XT5, kT5, r) for r, it in enumerate(tr_item)}
docs_t.update({int(gold[q]): (XD5, kD5, q) for q in range(nq)})
tk, trr, ttg, trg = evidence(XQ5, qT5, test_c, docs_t)
tj = np.argmax(test_m, 1); t1 = test_c[np.arange(len(test_c)), tj]
gT = (tb >= 8) & tr20[t1]
for nm, x in (("text", trr), ("time", ttg), ("rating", trg)):
    m = np.where(tk, x, -np.inf); rk = 1 + (m > m[np.arange(len(test_c)), tj][:, None]).sum(1)
    out(f"TEST_T_rank1_{nm}", {"n": int(gT.sum()), "rank1": round(float((rk[gT] == 1).mean()), 4)})
tbase = (test_m / test_m.std()).astype(np.float32)
Xt = design(tbase, tk, trr, ttg, trg)
st = Xt @ w_full
top_old = np.take_along_axis(test_c, np.argsort(-tbase, 1, kind="stable")[:, :10], 1)
top_new = np.take_along_axis(test_c, np.argsort(-st, 1, kind="stable")[:, :10], 1)
chg = np.asarray([len(set(top_new[i]) - set(top_old[i])) for i in range(len(test_c))])
out("TEST_APPLY_S1_WEIGHTS", {"queries_top10_changed": int((chg > 0).sum()), "mean_new_items_in_changed": round(float(chg[chg > 0].mean()), 2),
                              "top1_changed": int((top_new[:, 0] != top_old[:, 0]).sum())})
np.savez(SP / "c49_test_scores.npz", st=st, w_full=w_full)
print("C49DONE")
