"""Time distributions for held-out neighbors. No raw reviews or tokens are saved."""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np

import inputs as io
from neighbors import data, encoder, nearest

K = (3, 8, 24)
FIELDS = ("text", "time", "sorted", "density", "rating")


def ratings(mode: str, qids: list, bank: np.ndarray) -> tuple:
    def mean(row: dict) -> float:
        return sum(float(r["rating"]) for r in row["reviews"]) / 5

    catalog = [d["item_id"] for d in io.load(io.RELEASE / "catalog.json")]
    pool = io.load(io.RELEASE / "train_gold.json")
    docs = {r["item_id"]: mean(r) for r in pool}
    queries = pool if mode == "dev" else io.load(io.RELEASE / "test_queries.json")
    values = {r["query_id"]: mean(r) for r in queries}
    return np.array([values[q] for q in qids]), np.array([docs[catalog[i]] for i in bank])


def time_features(qdays: np.ndarray, ndays: np.ndarray) -> dict:
    d = np.abs(qdays[:, None, :, None] - ndays[:, :, None, :])
    least = np.partition(d.min(axis=3), 2, axis=2)[:, :, 2]
    aligned = np.abs(np.sort(qdays)[:, None, :] - np.sort(ndays)).mean(2)
    density = np.reciprocal(1 + np.square(d / 180.)).mean(3)
    return {"time": -np.log1p(least), "sorted": -np.log1p(aligned), "density": density}


def lookup24(cat: list, source: np.ndarray, targets: np.ndarray) -> tuple:
    vec = encoder()
    bank = vec.fit_transform([cat[i] for i in source]).T.tocsr()
    target = vec.transform([cat[i] for i in targets])
    near = np.full((len(cat), 24), -1, dtype=np.int32)
    weights = np.zeros_like(near, dtype=np.float64)
    for start in range(0, len(targets), 192):
        sl = slice(start, start + 192)
        sim = (target[sl] @ bank).toarray()
        near[targets[sl]], weights[targets[sl]] = nearest(sim, 24)
    return near, weights


def accumulate(c: np.ndarray, group: int, groups: np.ndarray, near: np.ndarray, weights: np.ndarray,
               eligible: np.ndarray, train: tuple, queries: tuple, stars: tuple, output: dict) -> None:
    text, days = train
    queries_text, queries_days = queries
    vec = encoder()
    bank = vec.fit_transform([text[r] for r in eligible]).T.tocsr()
    dates = days[eligible]
    rows = vec.transform(queries_text)
    stars_q, stars_bank = stars
    stars_e = stars_bank[eligible]
    for i in range(0, len(c), 64):
        block = slice(i, i + 64)
        sim = (rows[block] @ bank).toarray()
        q, col = np.where(groups[c[block]] == group)
        p = c[q + i, col]
        nb, w = near[p], weights[p]
        io.check((nb >= 0).all(), "missing neighbor")
        v = time_features(queries_days[q+i], dates[nb])
        v["text"] = sim[q[:, None], nb]
        v["rating"] = -np.abs(stars_q[q+i, None] - stars_e[nb])
        for k in K:
            mass = w[:, :k].sum(axis=1, keepdims=True)
            normalized = w[:, :k] / np.maximum(mass, 1e-30)
            for name in FIELDS:
                if name == "density":
                    mean = (v[name][:, :k] * normalized[:, :, None]).sum(1)
                    z = np.where(mass.ravel() > 0, np.log(np.maximum(mean, 1e-30)).mean(1), 0.)
                else:
                    z = (v[name][:, :k] * normalized).sum(1)
                output[f"{name}{k}"][q+i, col] = z


def build(mode: str, folder: Path) -> None:
    io.seed_all()
    for stem in ("protocol", "neighbor_plan", "family_plan"):
        io.protocol(stem)
    io.check(io.load(io.HERE / "screen/bindings.json") == io.fingerprint(), "changed inputs")
    folder.mkdir(exist_ok=False)
    c, *_, qids = io.binding(mode)
    cat, groups, bank, train, queries = data(mode, qids)
    stars = ratings(mode, qids, bank)
    out = {f"{name}{k}": np.full(c.shape, np.nan, np.float32) for name in FIELDS for k in K}
    stats = []
    used = np.unique(c)
    start = time.monotonic()
    for group in range(5):
        eligible = np.flatnonzero(groups[bank] != group)
        source = bank[eligible]
        targets = used[groups[used] == group]
        near, weights = lookup24(cat, source, targets)
        io.check((groups[source[near[targets]]] != group).all(), "bad group")
        io.check(not np.isin(source, targets).any(), "self match")
        accumulate(c, group, groups, near, weights, eligible, train, queries, stars, out)
        stats.append({"group": group, "targets": len(targets), "sources": len(eligible)})
        print(stats[-1], round(time.monotonic()-start, 1), flush=True)
    io.check(all(np.isfinite(a).all() for a in out.values()), "missing data")
    anchor = io.HERE / f"neighbor_{mode}" / "neighbors.npz"
    io.check(io.sha(anchor) == io.load(anchor.parent / "audit.json")["features_sha256"], "anchor")
    parity = {}
    with np.load(anchor, allow_pickle=False) as old:
        for name in ["text", "time"]:
            a = old[name]
            z = out[name+"8"]
            parity[name] = {"max_gap": float(np.abs(a-z).max()), "unequal": int((a != z).sum())}
            io.check(np.allclose(a, z, atol=2e-7, rtol=1e-7), "anchor discrepancy")
            out[name+"8"] = a
    print(parity, flush=True)
    file = folder / "bank.npz"
    np.savez_compressed(file, **out)
    io.save(folder / "audit.json", {"mode": mode, "parity": parity, "groups": stats,
            "source": io.sha(Path(__file__)), "neighbors": io.sha(io.HERE / "neighbors.py"),
            "features_sha256": io.sha(file), "candidates": io.sha(io.BIND / f"{mode}_c200.npy"),
            "anchor": io.sha(anchor), "plan": io.sha(io.HERE / "family_plan.md")})


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode", choices=["dev", "test"])
    cli.add_argument("folder", type=Path)
    args = cli.parse_args()
    build(args.mode, args.folder)
