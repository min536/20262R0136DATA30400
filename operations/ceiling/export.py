"""Create a local competition-format CSV only from a specified, verified DEV trial."""
from __future__ import annotations

import argparse
import csv
import gc
from pathlib import Path

import numpy as np

import inputs as io
from scoring import DEFAULT, MIX, Competitors, Labels, Rule, combine, top


def select(folder: Path, key: str) -> dict:
    with (folder / "ranking.csv").open(encoding="utf-8") as f:
        rows = [row for row in csv.DictReader(f) if row["key"] == key]
    io.check(len(rows) == 1, "configuration was not evaluated")
    io.check(rows[0]["tier"] == "ready", "test features unavailable or on hold")
    io.check(rows[0].get("control", "0") == "0", "control arms are not candidates")
    return rows[0]


def predict(row: dict, c: np.ndarray, mode: str) -> np.ndarray:
    rule = Rule(int(row["k"]), float(row["strength"]), float(row["beta"]), float(row["weight"]))
    if "variant" in row:
        import final_grid
        return final_grid.predict(row, c, mode)
    if "wide" in row:
        import wide
        x = wide.reconstruct(row, mode)
        return Competitors(x, c).apply(rule)
    if "family" in row:
        import families
        x = families.reconstruct(row, mode)
        return Competitors(x, c).apply(rule)
    x = combine(MIX[row["mix"]], {}, mode)
    if "text_weight" in row:
        import bridge
        x = bridge.augment(x, bridge.features(mode), float(row["text_weight"]), float(row["time_weight"]))
    if "iterations" in row:
        import rival_search
        io.protocol("rival_plan")
        return rival_search.apply(x, c, rule, int(row["iterations"]))
    return Competitors(x, c).apply(rule)


def verify_dev(folder: Path, row: dict) -> None:
    c, g, fold, _ = io.binding("dev")
    values = predict(row, c, "dev")
    actual = Labels(c, g).ranks(values)
    with np.load(folder / "ranks.npz") as z:
        index = z["keys"].tolist().index(row["key"])
        io.check(np.array_equal(z["folds"], fold), "folds")
        io.check(np.array_equal(actual, z["ranks"][:, index]), "dev ranks mismatch")
    io.check(int((actual <= 10).sum()) == int(row["hits"]), "DEV count")
    io.check(np.array_equal((top(values, c) == g[:, None]).any(1), actual <= 10), "DEV top10")


def emit(path: Path, qids: list, catalog: list, out: np.ndarray) -> str:
    io.check(out.shape == (19858, 10), "wrong predictions shape")
    io.check(len(qids) == len(set(qids)) == len(out), "invalid test qids")
    io.check(np.all(np.diff(np.sort(out, axis=1), axis=1) > 0), "duplicate")
    io.check(out.min() >= 0 and out.max() < len(catalog), "unknown products")
    path.mkdir(exist_ok=False)
    target = path / io.NAME
    with target.open("x", newline="", encoding="utf-8") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["query_id", *[f"item_id_{i+1}" for i in range(10)]])
        for q, prediction in zip(qids, out, strict=True):
            writer.writerow([q, *[catalog[j] for j in prediction]])
    io.check(np.array_equal(io.read_csv(target, catalog, qids), out), "CSV readback")
    h = io.sha(target)
    (path / (io.NAME + ".sha256")).write_text(f"{h}  {io.NAME}\n")
    return h


def run(folder: Path, key: str, destination: Path) -> None:
    io.seed_all()
    io.protocol()
    io.check(io.load(io.HERE / "screen" / "bindings.json") == io.fingerprint(), "input hashes")
    row = select(folder, key)
    verify_dev(folder, row)
    c, ids, qids = io.binding("test")
    reference = io.read_csv(io.REF / io.NAME, ids, qids)
    baseline = combine(MIX["C"], {}, "test")
    replay = top(Competitors(baseline, c).apply(DEFAULT), c)
    io.check(np.array_equal(replay, reference), "reference replay failure")
    del baseline, replay
    gc.collect()
    values = predict(row, c, "test")
    io.check(np.isfinite(values).all(), "nonfinite scores")
    out = top(values, c)
    overlap = (out[:, :, None] == reference[:, None, :]).any(axis=2).sum(1)
    digest = emit(destination, qids, ids, out)
    summary = {"sha256": digest, "dev": row, "rows": len(out), "reference": io.BASE_HASH,
               "same_set": int((overlap == 10).sum()), "same_order": int((out == reference).all(1).sum()),
               "mean_intersection": float(overlap.mean()), "source": folder.name,
               "tournament_sha256": io.sha(folder / "ranking.csv"), "submitted_by_script": False}
    io.save(destination / "audit.json", summary)
    print(summary)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    cli.add_argument("key")
    cli.add_argument("destination", type=Path)
    args = cli.parse_args()
    run(args.folder, args.key, args.destination)
