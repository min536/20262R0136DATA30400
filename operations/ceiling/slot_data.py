"""Build paired review evidence. Real and split-review simulations are kept apart."""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import numpy as np

import inputs as io
from neighbors import clean_for_encoder, documents, encoder, nearest_dates


def normalize(value: np.ndarray, mask: np.ndarray) -> np.ndarray:
    n = np.maximum(mask.sum(axis=1, keepdims=True), 1)
    m = np.where(mask, value, 0.).sum(axis=1, keepdims=True) / n
    d = np.where(mask, value - m, 0.)
    return np.clip(d / np.maximum(1e-12, np.sqrt((d*d).sum(axis=1, keepdims=True) / n)), -3., 3.)


def views(records: list, sl: slice) -> tuple:
    texts, days = documents(records)
    if sl != slice(None):
        texts = [clean_for_encoder(" ".join(r["text"] or "" for r in q["reviews"][sl]))
                 for q in records]
    stars = np.array([[r["rating"] for r in rec["reviews"]] for rec in records], dtype=float)
    return texts, days[:, sl], stars[:, sl].mean(1)


def pairs(mode: str, catalog: list, qids: list) -> tuple:
    pool = io.load(io.RELEASE / "train_gold.json")
    by_q = {rec["query_id"]: rec for rec in pool}
    if mode == "test":
        queries = io.load(io.RELEASE / "test_queries.json")
    else:
        queries = [by_q[q] for q in qids]
    if mode == "real":
        pool = [by_q[q] for q in io.load(io.SPLIT)["train_query_ids"]]
        io.check({r["item_id"] for r in pool}.isdisjoint(r["item_id"] for r in queries),
                 "unseen-product scenario violated")
    io.check([q["query_id"] for q in queries] == qids, "unbound queries")
    pos = {entry["item_id"]: i for i, entry in enumerate(catalog)}
    doc = np.full(len(pos), -1, dtype=np.int32)
    for i, rec in enumerate(pool):
        j = pos[rec["item_id"]]
        io.check(doc[j] == -1, "duplicate document")
        doc[j] = i
    simulated = mode in ("covered", "lexical")
    q = views(queries, slice(3) if simulated else slice(None))
    d = views(pool, slice(3, 5) if simulated else slice(None))
    io.check(q[1].shape[1] == (3 if simulated else 5)
             and d[1].shape[1] == (2 if simulated else 5), "incorrect review split")
    return q, d, doc


def lexical(q: list, catalog: list) -> tuple:
    meta = [clean_for_encoder(" ".join(d.get(f) or "" for f in ("title", "store", "features", "description")))
            for d in catalog]
    vec = encoder()
    bank = vec.fit_transform(meta).T.tocsr()
    query = vec.transform(q)
    c = np.empty((len(q), 200), dtype=np.int32)
    sim = np.empty(c.shape, dtype=np.float64)
    for i in range(0, len(q), 64):
        sl = slice(i, i+64)
        score = (query[sl] @ bank).toarray()
        c[sl] = np.argsort(-score, kind="stable")[:, :200]
        sim[sl] = np.take_along_axis(score, c[sl], axis=1)
    return c, sim


def evidence(c: np.ndarray, q: tuple, d: tuple, doc: np.ndarray) -> dict:
    idx = doc[c]
    mask = idx >= 0
    vec = encoder()
    db = vec.fit_transform(d[0]).T.tocsr()
    qry = vec.transform(q[0])
    text, close, smooth, rating = [np.zeros(c.shape, dtype=np.float64) for _ in range(4)]
    for i in range(0, len(c), 96):
        sl = slice(i, i+96)
        sim = (qry[sl] @ db).toarray()
        a, b = np.where(mask[sl])
        rows = i+a
        p = idx[rows, b]
        text[rows, b] = sim[a, p]
        qd, dd = q[1][rows], d[1][p]
        gap = np.abs(qd[:, :, None] - dd[:, None, :])
        close[rows, b] = -np.log1p(np.median(gap.min(2), axis=1))
        smooth[rows, b] = np.log(np.reciprocal(1+np.square(gap/180.)).mean(2)).mean(1)
        rating[rows, b] = -np.abs(q[2][rows] - d[2][p])
    return dict(mask=mask, text=normalize(text, mask),
                date=(normalize(close, mask)+normalize(smooth, mask))/2, stars=normalize(rating, mask))


def build(mode: str, folder: Path) -> None:
    io.seed_all()
    io.protocol()
    io.protocol("slot_plan")
    io.check(io.load(io.HERE / "screen/bindings.json") == io.fingerprint(), "changed inputs")
    split = "test" if mode == "test" else "dev"
    c, *_, qids = io.binding(split)
    catalog = io.load(io.RELEASE / "catalog.json")
    q, d, doc = pairs(mode, catalog, qids)
    if mode == "lexical":
        c, sim = lexical(q[0], catalog)
    out = evidence(c, q, d, doc)
    if mode == "lexical":
        out.update(candidates=c, scores=sim)
    io.check(all(np.isfinite(v).all() for v in out.values()), "nonfinite slot features")
    folder.mkdir(exist_ok=False)
    file = folder / "features.npz"
    np.savez_compressed(file, **out)
    io.save(folder / "binding.json", dict(mode=mode, questions=len(qids),
            documents=len(d[0]), q_reviews=q[1].shape[1], doc_reviews=d[1].shape[1],
            qids=hashlib.sha256("\n".join(qids).encode()).hexdigest(),
            candidates=hashlib.sha256(c.astype("<i8").tobytes()).hexdigest(),
            script=io.sha(Path(__file__)), source=io.sha(io.HERE / "neighbors.py"),
            sha256=io.sha(file), plan=io.sha(io.HERE / "slot_plan.md")))
    print("built", mode, c.shape, "query/doc review counts", q[1].shape[1], d[1].shape[1])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode", choices=["covered", "lexical", "real", "test"])
    cli.add_argument("folder", type=Path)
    args = cli.parse_args()
    build(args.mode, args.folder)
