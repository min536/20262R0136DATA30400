"""Repeat the conditional proxy with shuffled review positions, never tune the weights."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

import export
import inputs as io
import slot_data
import slots
from evaluate import write_table
from scoring import Labels


def split_features(seed: int, c: np.ndarray, qids: list, shuffle: bool = False) -> dict:
    data = io.load(io.RELEASE / "train_gold.json")
    rng = np.random.default_rng(seed)
    by_q = {}
    original = np.arange(5)
    for record in data:
        ix = original if shuffle else rng.permutation(5)
        row = record.copy()
        row["reviews"] = [record["reviews"][j] for j in ix]
        by_q[record["query_id"]] = row
    queries = [by_q[q] for q in qids]
    source = list(by_q.values())
    cat = {entry["item_id"]: j for j, entry in enumerate(io.load(io.RELEASE / "catalog.json"))}
    index = np.full(len(cat), -1, dtype=np.int32)
    target = rng.permutation(len(source)) if shuffle else np.arange(len(source))
    for i, item in enumerate(source):
        index[cat[item["item_id"]]] = target[i]
    q = slot_data.views(queries, slice(3))
    d = slot_data.views(source, slice(3, 5))
    return slot_data.evidence(c, q, d, index)


def main(destination: Path, names: list) -> None:
    io.seed_all()
    io.protocol("slot_plan")
    io.protocol("audit_plan")
    io.check(io.load(io.HERE / "screen/bindings.json") == io.fingerprint(), "source changed")
    c, gold, _, qids = io.binding("dev")
    label = Labels(c, gold)
    original = slots.features("covered", c, qids)
    tasks = {}
    for name in names:
        choice = io.load(io.HERE / name / "audit.json")
        row = io.load(io.HERE / choice["parent"] / "audit.json")["dev"]
        score = export.predict(row, c, "dev")
        normalized = score/score.std()
        tasks[name] = (slots.Permutation(normalized, original["mask"]), label.ranks(normalized),
                       choice)
    output = []
    for seed in (0, 2026, 2027, 2028, 991):
        f = original if seed == 0 else split_features(seed, c, qids, seed == 991)
        for name, (task, base, choice) in tasks.items():
            io.check(np.array_equal(f["mask"], task.mask), "document set changed")
            order = task.order(slots.addition(f, *choice["parameters"]))
            task.check(order)
            report = slots.compare(slots.ranks(order, label), base)
            if seed == 0:
                io.check(report == choice["all_have_docs_simulation"], "simulation parity")
            output.append(dict(trial=name, seed=seed, permuted=(seed == 991), **report))
            print(name, seed, report["delta"], report["lo"], report["hi"], flush=True)
    write_table(destination, output)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("out", type=Path)
    cli.add_argument("simulations", nargs="+")
    args = cli.parse_args()
    main(args.out, args.simulations)
