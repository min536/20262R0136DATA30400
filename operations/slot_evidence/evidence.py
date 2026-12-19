"""Own-review evidence between a query bundle and every training document.

Numeric features only are written. No review text or tokens are saved or printed.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

CEIL = Path(__file__).resolve().parents[1] / "ceiling"  # final-stage modules of the earlier steps
sys.path.insert(0, str(CEIL))

import inputs as io  # noqa: E402
from neighbors import clean_for_encoder, encoder  # noqa: E402

DAY_MS = 86_400_000
EXTRA = 40
FEATURES = ("text_doc", "text_rev", "text_max", "t_close", "t_meanclose", "t_min",
            "t_c30", "t_c180", "t_c365", "t_med", "t_first", "t_last", "t_range",
            "stars", "verified", "helpful")


class Side:
    """Per-bundle fields restricted to the given review positions."""

    def __init__(self, records: list, positions: tuple):
        pick = [[q["reviews"][i] for i in positions] for q in records]
        self.k = len(positions)
        self.doc_text = [clean_for_encoder(" ".join(r["text"] or "" for r in rows)) for rows in pick]
        self.rev_text = [clean_for_encoder(r["text"] or "") for rows in pick for r in rows]
        self.days = np.array([[r["timestamp"] for r in rows] for rows in pick], dtype=np.float64) / DAY_MS
        self.stars = np.array([[r["rating"] for r in rows] for rows in pick], dtype=np.float32).mean(1)
        self.verified = np.array([[bool(r["verified_purchase"]) for r in rows] for rows in pick],
                                 dtype=np.float32).mean(1)
        self.helpful = np.log1p(np.array([[max(int(r["helpful_vote"]), 0) for r in rows] for rows in pick],
                                         dtype=np.float32)).mean(1)
        self.days = self.days.astype(np.float32)


def raw_block(q: Side, d: Side, sl: slice, qdoc, qrev, ddoc_t, drev_t) -> dict:
    """All features for the queries in ``sl`` against every document: name -> (B, N)."""
    b = len(range(*sl.indices(len(q.stars))))
    n = len(d.stars)
    out = {"text_doc": (qdoc[sl] @ ddoc_t).toarray()}
    rows = slice(sl.start * q.k, sl.stop * q.k)
    rev = (qrev[rows] @ drev_t).toarray().reshape(b, q.k, n, d.k)
    out["text_rev"] = rev.max(3).mean(1)
    out["text_max"] = rev.max(3).max(1)
    del rev
    gap = np.abs(q.days[sl][:, :, None, None] - d.days[None, None, :, :])
    least = gap.min(3)
    out["t_close"] = -np.log1p(np.median(least, axis=1))
    out["t_meanclose"] = -np.log1p(least.mean(1))
    out["t_min"] = -np.log1p(least.min(1))
    del least
    for scale in (30, 180, 365):
        out[f"t_c{scale}"] = np.log(np.reciprocal(1 + np.square(gap / scale)).mean(3)).mean(1)
    del gap
    qd, dd = q.days[sl], d.days
    out["t_med"] = -np.log1p(np.abs(np.median(qd, axis=1)[:, None] - np.median(dd, axis=1)[None, :]))
    out["t_first"] = -np.log1p(np.abs(qd.min(1)[:, None] - dd.min(1)[None, :]))
    out["t_last"] = -np.log1p(np.abs(qd.max(1)[:, None] - dd.max(1)[None, :]))
    apart = np.maximum(qd.min(1)[:, None] - dd.max(1)[None, :], dd.min(1)[None, :] - qd.max(1)[:, None])
    out["t_range"] = -np.log1p(np.maximum(apart, 0))
    out["stars"] = -np.abs(q.stars[sl][:, None] - d.stars[None, :])
    out["verified"] = -np.abs(q.verified[sl][:, None] - d.verified[None, :])
    out["helpful"] = -np.abs(q.helpful[sl][:, None] - d.helpful[None, :])
    return {k: np.asarray(v, dtype=np.float32) for k, v in out.items()}


def log_rank(values: np.ndarray, picked: np.ndarray) -> np.ndarray:
    """-log(1 + number of documents strictly better) for the picked columns of each row."""
    ordered = np.sort(values, axis=1)
    n = values.shape[1]
    out = np.empty(picked.shape, dtype=np.float32)
    for i in range(len(values)):
        better = n - np.searchsorted(ordered[i], values[i, picked[i]], side="right")
        out[i] = -np.log1p(better)
    return out


def full_rank(values: np.ndarray) -> np.ndarray:
    order = np.argsort(-values, axis=1, kind="stable")
    rank = np.empty_like(order)
    np.put_along_axis(rank, order, np.arange(values.shape[1])[None, :], axis=1)
    return rank


def build(q: Side, d: Side, doc_of_item: np.ndarray, item_of_doc: np.ndarray, c: np.ndarray,
          base: np.ndarray, block: int = 48, log=print, names: tuple = FEATURES, raw_fn=None) -> dict:
    """Competitors per query: covered candidates in base order, then EXTRA outside documents.

    Returns padded arrays. ``raw`` keeps untransformed values for parity checks.
    """
    vec = encoder()
    ddoc = vec.fit_transform(d.doc_text)
    ddoc_t = ddoc.T.tocsr()
    drev_t = vec.transform(d.rev_text).T.tocsr()
    qdoc = vec.transform(q.doc_text)
    qrev = vec.transform(q.rev_text)
    n, ndoc = len(c), len(d.stars)
    doc_idx = doc_of_item[c]
    mask = doc_idx >= 0
    old = np.argsort(-base, axis=1, kind="stable")
    width = int(mask.sum(1).max()) + EXTRA
    f = len(names)
    raw_fn = raw_fn or raw_block
    comp_doc = np.full((n, width), -1, dtype=np.int32)
    comp_col = np.full((n, width), -1, dtype=np.int16)
    z = np.zeros((n, width, f), dtype=np.float32)
    lr = np.zeros((n, width, f), dtype=np.float32)
    raw = np.zeros((n, width, f), dtype=np.float32)
    for start in range(0, n, block):
        sl = slice(start, min(start + block, n))
        feats = raw_fn(q, d, sl, qdoc, qrev, ddoc_t, drev_t)
        prelim = -(np.log1p(full_rank(feats["text_doc"])) + np.log1p(full_rank(feats["t_c180"])))
        picked = np.zeros((sl.stop - sl.start, width), dtype=np.int64)
        valid = np.zeros(picked.shape, dtype=bool)
        for j, i in enumerate(range(sl.start, sl.stop)):
            cols = old[i][mask[i, old[i]]]
            inside = doc_idx[i, cols]
            score = prelim[j].copy()
            score[inside] = -np.inf
            outside = np.argsort(-score, kind="stable")[:EXTRA]
            k = len(inside)
            picked[j, :k], picked[j, k:k + EXTRA] = inside, outside
            valid[j, :k + EXTRA] = True
            comp_doc[i, :k], comp_doc[i, k:k + EXTRA] = inside, outside
            comp_col[i, :k] = cols
        for m, name in enumerate(names):
            v = feats[name]
            mean, std = v.mean(1, keepdims=True), v.std(1, keepdims=True)
            got = np.take_along_axis(v, picked, axis=1)
            raw[sl, :, m] = np.where(valid, got, 0)
            z[sl, :, m] = np.where(valid, (got - mean) / np.maximum(std, 1e-9), 0)
            lr[sl, :, m] = np.where(valid, log_rank(v, picked), 0)
        if (start // block) % 10 == 0:
            log(f"  block {start}/{n}")
    io.check(np.isfinite(z).all() and np.isfinite(lr).all() and np.isfinite(raw).all(), "nonfinite")
    return dict(comp_doc=comp_doc, comp_col=comp_col, comp_item=np.where(comp_doc >= 0, item_of_doc[comp_doc], -1),
                z=z, lr=lr, raw=raw, mask=mask, old=old)


def documents_index(pool: list, catalog: list) -> tuple:
    pos = {entry["item_id"]: i for i, entry in enumerate(catalog)}
    doc_of_item = np.full(len(pos), -1, dtype=np.int32)
    item_of_doc = np.empty(len(pool), dtype=np.int32)
    for i, rec in enumerate(pool):
        j = pos[rec["item_id"]]
        io.check(doc_of_item[j] == -1, "duplicate document")
        doc_of_item[j] = i
        item_of_doc[i] = j
    return doc_of_item, item_of_doc
