"""Local-only cross-fitted catalog neighbors with real and permuted review evidence."""
from __future__ import annotations

import argparse
import hashlib
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

import inputs as io

sys.path.insert(0, str(io.ROOT / "src"))
from reviewmatch.text import clean_for_encoder

DAY_MS = 86_400_000
COUNT = 8


def documents(queries: list) -> tuple[list[str], np.ndarray]:
    texts = [clean_for_encoder(" ".join(r["text"] or "" for r in q["reviews"]))
             for q in queries]
    dates = np.array([[r["timestamp"] for r in q["reviews"]] for q in queries], dtype=np.int64)
    io.check(dates.shape == (len(texts), 5) and np.all((dates >= 0) & (dates < 10**13)),
             "invalid review timestamps")
    return texts, dates / DAY_MS


def data(mode: str, qids: list) -> tuple:
    items = io.load(io.RELEASE / "catalog.json")
    cat = [clean_for_encoder(" ".join((r["title"] or "", r["features"] or ""))) for r in items]
    ids = [r["item_id"] for r in items]
    pos = {key: i for i, key in enumerate(ids)}
    groups = np.array([int(hashlib.sha256(i.encode()).hexdigest(), 16) % 5 for i in ids])
    pool = {d["query_id"]: d for d in io.load(io.RELEASE / "train_gold.json")}
    if mode == "dev":
        queries = [pool[q] for q in qids]
        train = [pool[q] for q in io.load(io.SPLIT)["train_query_ids"]]
        io.check({r["item_id"] for r in queries}.isdisjoint(r["item_id"] for r in train),
                 "neighbor pool overlaps evaluation")
    else:
        queries = io.load(io.RELEASE / "test_queries.json")
        train = list(pool.values())
    io.check([r["query_id"] for r in queries] == qids, "query order")
    train.sort(key=lambda r: pos[r["item_id"]])
    bank = np.array([pos[r["item_id"]] for r in train], dtype=np.int32)
    io.check(len(set(bank)) == len(train) == (16000 if mode == "dev" else 20000), "bank")
    return cat, groups, bank, documents(train), documents(queries)


def encoder() -> TfidfVectorizer:
    return TfidfVectorizer(ngram_range=(1, 2), min_df=2, stop_words="english",
                           sublinear_tf=True, dtype=np.float32)


def nearest(sim: np.ndarray, n: int) -> tuple[np.ndarray, np.ndarray]:
    """Top n with ties resolved by the source catalog order."""
    rows = np.empty((len(sim), n), dtype=np.int32)
    for i, x in enumerate(sim):
        active = np.flatnonzero(x >= np.partition(x, -n)[-n])
        rows[i] = active[np.argsort(-x[active], kind="stable")[:n]]
    w = np.square(np.take_along_axis(sim, rows, axis=1).astype(np.float64))
    return rows, w / np.maximum(w.sum(1, keepdims=True), 1e-30)


def lookup(cat: list, source: np.ndarray, targets: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    vec = encoder()
    bank = vec.fit_transform([cat[i] for i in source]).T.tocsr()
    target = vec.transform([cat[i] for i in targets])
    near = np.full((len(cat), COUNT), -1, dtype=np.int32)
    weights = np.zeros_like(near, dtype=np.float64)
    for start in range(0, len(targets), 192):
        sl = slice(start, start + 192)
        sim = (target[sl] @ bank).toarray()
        near[targets[sl]], weights[targets[sl]] = nearest(sim, COUNT)
    return near, weights


def nearest_dates(qdays: np.ndarray, ndays: np.ndarray) -> np.ndarray:
    """Return (pairs,neighbors) median query-to-closest-review distance in log days."""
    distance = np.abs(qdays[:, None, :, None] - ndays[:, :, None, :]).min(axis=3)
    return -np.log1p(np.partition(distance, 2, axis=2)[:, :, 2])


def accumulate(c: np.ndarray, group: int, groups: np.ndarray, near: np.ndarray, weights: np.ndarray,
               eligible: np.ndarray, train: tuple, queries: tuple, output: dict) -> None:
    text, days = train
    queries_text, queries_days = queries
    vec = encoder()
    bank = vec.fit_transform([text[r] for r in eligible]).T.tocsr()
    dates = days[eligible]
    rows = vec.transform(queries_text)
    permutation = np.random.default_rng(7).permutation(len(eligible))
    for i in range(0, len(c), 96):
        block = slice(i, i + 96)
        sim = (rows[block] @ bank).toarray()
        q, col = np.where(groups[c[block]] == group)
        p = c[q + i, col]
        nb, w = near[p], weights[p]
        io.check((nb >= 0).all(), "unassigned neighbor")
        for suffix, ix in (("", nb), ("_shuffled", permutation[nb])):
            output["text" + suffix][q+i, col] = (w * sim[q[:, None], ix]).sum(1)
            output["time" + suffix][q+i, col] = (w * nearest_dates(queries_days[q+i], dates[ix])).sum(1)


def run(mode: str, folder: Path) -> None:
    io.seed_all()
    io.protocol()
    io.protocol("neighbor_plan")
    io.check(io.load(io.HERE / "screen/bindings.json") == io.fingerprint(), "changed inputs")
    folder.mkdir(exist_ok=False)
    c, *_, qids = io.binding(mode)
    cat, groups, bank, train, queries = data(mode, qids)
    out = {name: np.full(c.shape, np.nan, dtype=np.float32)
           for name in ("text", "time", "text_shuffled", "time_shuffled")}
    used = np.unique(c)
    stats = []
    start = time.monotonic()
    for group in range(5):
        eligible = np.flatnonzero(groups[bank] != group)
        source = bank[eligible]
        targets = used[groups[used] == group]
        near, weights = lookup(cat, source, targets)
        io.check((groups[source[near[targets]]] != group).all(), "held-out group in neighbors")
        io.check(not np.isin(source, targets).any(), "target in bank")
        zero = int((weights[targets].sum(1) == 0).sum())
        accumulate(c, group, groups, near, weights, eligible, train, queries, out)
        stats.append({"group": group, "n_source": len(source), "targets": len(targets), "zero": zero})
        print(stats[-1], round(time.monotonic() - start, 2), flush=True)
    io.check(all(np.all(np.isfinite(x)) for x in out.values()), "missing neighbor features")
    np.savez_compressed(folder / "neighbors.npz", **out)
    io.save(folder / "audit.json", {"mode": mode, "groups": stats,
             "query_sha256": hashlib.sha256("\n".join(qids).encode()).hexdigest(),
             "candidates": io.sha(io.BIND / f"{mode}_c200.npy"),
             "script_sha256": io.sha(Path(__file__)), "features_sha256": io.sha(folder / "neighbors.npz"),
             "plan_sha256": io.sha(io.HERE / "neighbor_plan.md"),
             "text_sha256": io.sha(io.ROOT / "src/reviewmatch/text.py")})


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode", choices=["dev", "test"])
    cli.add_argument("folder", type=Path)
    args = cli.parse_args()
    run(args.mode, args.folder)
