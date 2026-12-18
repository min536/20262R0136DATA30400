"""Wider lexical, semantic and store-aware neighbor groups. Strictly local inputs."""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np

import inputs as io
from neighbors import data, encoder, nearest
from time_bank import FIELDS, ratings, time_features

VIEWS = ("lex24", "lex64", "bert24", "union24", "union64")
EMB_HASH = "8df81ecc421b4c01ed91aaae0e8a7c7e0c3c93efb52dccac935a9036a6006058"


def metadata() -> tuple:
    config = io.load(io.ROOT / "configs/stage5_dense_fusion.json")
    base = io.RUNS / "aws_core_20261105_retrieved/final_project/runs/aws_core_20261105/results/bert_top2"
    io.check(io.ROOT / config["inputs"]["dense_run"] == base, "unexpected source")
    complete = io.load(base / "complete.json")
    manifest = io.load(base / "features/catalog/manifest.json")
    path = base / "features/catalog/mean.npy"
    cat = io.RELEASE / "catalog.json"
    stage5 = io.load(io.RUNS / "stage5_dense_fusion_20261105/inputs.json")
    io.check(complete["complete"] and manifest["complete"], "incomplete vectors")
    io.check(io.sha(path) == EMB_HASH == complete["artifact_sha256"]["features/catalog/mean.npy"]
             == manifest["artifact_sha256"]["mean.npy"], "bad embedding")
    io.check(EMB_HASH in str(stage5["dense"]) and io.sha(cat) in str(stage5["data"]), "metadata binding")
    emb = np.load(path, allow_pickle=False).astype(np.float32)
    norms = np.linalg.norm(emb, axis=1, keepdims=True)
    io.check(emb.shape == (50000, 768) and np.isfinite(emb).all() and norms.min() > 0, "bad BERT")
    stores = [(d["store"] or "").strip().casefold() for d in io.load(cat)]
    lookup = {s: i+1 for i, s in enumerate(sorted(set(stores) - {""}))}
    return emb / norms, np.array([lookup.get(s, 0) for s in stores], dtype=np.int32)


def kernels(lex: np.ndarray, cos: np.ndarray, left: np.ndarray, right: np.ndarray) -> tuple:
    hit = (left[:, None] != 0) & (left[:, None] == right[None, :])
    s = np.maximum(cos, 0.)
    return lex, s**6, .5*lex+.375*s**4+.125*hit


def lookup(cat: list, emb: np.ndarray, stores: np.ndarray, source: np.ndarray,
           targets: np.ndarray) -> dict:
    vec = encoder()
    bank = vec.fit_transform([cat[i] for i in source]).T.tocsr()
    target = vec.transform([cat[i] for i in targets])
    e = emb[source].T
    table = {name: (np.full((len(cat), k), -1, dtype=np.int32), np.zeros((len(cat), k)))
             for name, k in (("lex", 64), ("bert", 24), ("union", 64))}
    for start in range(0, len(targets), 192):
        sl = slice(start, start + 192)
        ix = targets[sl]
        sim = (target[sl] @ bank).toarray()
        signals = kernels(sim, emb[ix] @ e, stores[ix], stores[source])
        for (near, weights), s in zip(table.values(), signals, strict=True):
            near[ix], weights[ix] = nearest(s, near.shape[1])
    return table


def score_group(c: np.ndarray, group: int, groups: np.ndarray, tables: dict,
                eligible: np.ndarray, train: tuple, queries: tuple, stars: tuple, out: dict) -> None:
    text, days = train
    queries_text, queries_days = queries
    vec = encoder()
    bank = vec.fit_transform([text[r] for r in eligible]).T.tocsr()
    dates = days[eligible]
    rows = vec.transform(queries_text)
    stars_q, stars_bank = stars
    stars_e = stars_bank[eligible]
    for i in range(0, len(c), 32):
        sl = slice(i, i + 32)
        sim = (rows[sl] @ bank).toarray()
        q, col = np.where(groups[c[sl]] == group)
        p = c[q + i, col]
        for mode, (near, weights) in tables.items():
            nb, w = near[p], weights[p]
            io.check((nb >= 0).all(), "unbound neighbor")
            v = time_features(queries_days[q+i], dates[nb])
            v["text"] = sim[q[:, None], nb]
            v["rating"] = -np.abs(stars_q[q+i, None] - stars_e[nb])
            for k in ((24,) if mode == "bert" else (24, 64)):
                mass = w[:, :k].sum(axis=1, keepdims=True)
                unit = w[:, :k] / np.maximum(mass, 1e-30)
                for name in FIELDS:
                    if name == "density":
                        mean = (v[name][:, :k] * unit[:, :, None]).sum(1)
                        z = np.where(mass.ravel()>0, np.log(np.maximum(mean, 1e-30)).mean(1), 0.)
                    else:
                        z = (v[name][:, :k] * unit).sum(1)
                    out[f"{mode}{k}_{name}"][q+i, col] = z


def build(mode: str, folder: Path) -> None:
    io.seed_all()
    for stem in ("protocol", "neighbor_plan", "family_plan", "wide_plan"):
        io.protocol(stem)
    io.check(io.load(io.HERE / "screen/bindings.json") == io.fingerprint(), "changed inputs")
    emb, stores = metadata()
    c, *_, qids = io.binding(mode)
    cat, groups, bank, train, queries = data(mode, qids)
    stars = ratings(mode, qids, bank)
    out = {f"{view}_{name}": np.full(c.shape, np.nan, np.float32) for name in FIELDS for view in VIEWS}
    stats = []
    used = np.unique(c)
    start = time.monotonic()
    for group in range(5):
        eligible = np.flatnonzero(groups[bank] != group)
        source = bank[eligible]
        targets = used[groups[used] == group]
        table = lookup(cat, emb, stores, source, targets)
        io.check(not np.isin(source, targets).any(), "self match")
        for near, _ in table.values():
            io.check((groups[source[near[targets]]] != group).all(), "bad group")
        score_group(c, group, groups, table, eligible, train, queries, stars, out)
        del table
        stats.append({"group": group, "targets": len(targets), "sources": len(eligible)})
        print(stats[-1], round(time.monotonic()-start, 1), flush=True)
    io.check(all(np.isfinite(a).all() for a in out.values()), "missing data")
    anchor = io.HERE / f"family_{mode}" / "bank.npz"
    io.check(io.sha(anchor) == io.load(anchor.parent / "audit.json")["features_sha256"], "bad anchor")
    gaps = {}
    with np.load(anchor, allow_pickle=False) as old:
        for name in FIELDS:
            v = old[f"{name}24"]
            z = out[f"lex24_{name}"]
            gaps[name] = float(np.abs(v-z).max())
            io.check(np.allclose(v, z, atol=1e-6, rtol=1e-7), "anchor mismatch")
            out[f"lex24_{name}"] = v
    print(gaps, flush=True)
    folder.mkdir(exist_ok=False)
    file = folder / "wide.npz"
    np.savez_compressed(file, **out)
    io.save(folder / "audit.json", {"mode": mode, "parity": gaps, "groups": stats, "bert": EMB_HASH,
            "source": io.sha(Path(__file__)), "neighbors": io.sha(io.HERE / "neighbors.py"),
            "time": io.sha(io.HERE / "time_bank.py"), "features_sha256": io.sha(file),
            "candidates": io.sha(io.BIND / f"{mode}_c200.npy"),
            "anchor": io.sha(anchor), "plan": io.sha(io.HERE / "wide_plan.md")})


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode", choices=["dev", "test"])
    cli.add_argument("folder", type=Path)
    args = cli.parse_args()
    build(args.mode, args.folder)
