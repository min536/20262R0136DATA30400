"""Optional within-document-slot reranking. The coverage scenarios are never mixed."""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import numpy as np

import export
import inputs as io
from evaluate import evaluate, intervals
from scoring import Labels, top

WG = (0., .1, .25, .5, .75, 1., 1.5)
PARAM = [(t, d, r) for t in WG for d in WG for r in (0., .1)]


def key(t: float, d: float, r: float) -> str:
    return f"text{t:g}_date{d:g}_stars{r:g}"


def features(mode: str, c: np.ndarray, qids: list) -> dict:
    folder = io.HERE / f"slot_{mode}"
    record = io.load(folder / "binding.json")
    path = folder / "features.npz"
    io.check(record["sha256"] == io.sha(path) and record["mode"] == mode, "wrong slot cache")
    io.check(record["script"] == io.sha(io.HERE / "slot_data.py") and
             record["source"] == io.sha(io.HERE / "neighbors.py") and
             record["plan"] == io.sha(io.HERE / "slot_plan.md"), "changed feature recipe")
    io.check(record["qids"] == hashlib.sha256("\n".join(qids).encode()).hexdigest(), "slot qids")
    with np.load(path, allow_pickle=False) as file:
        out = dict(file)
    which = out.get("candidates", c)
    io.check(record["candidates"] == hashlib.sha256(which.astype("<i8").tobytes()).hexdigest(), "items")
    return out


class Permutation:
    def __init__(self, base: np.ndarray, mask: np.ndarray):
        self.base = base
        self.mask = mask
        self.old = np.argsort(-base, axis=1, kind="stable")
        self.active = np.take_along_axis(mask, self.old, axis=1)
        self.seq = self.active.cumsum(1) - 1

    def order(self, extra: np.ndarray) -> np.ndarray:
        score = np.where(self.mask, self.base + extra, -np.inf)
        eligible = np.argsort(-score, axis=1, kind="stable")
        new = np.take_along_axis(eligible, self.seq, axis=1)
        return np.where(self.active, new, self.old)

    def check(self, new: np.ndarray) -> None:
        io.check((np.sort(new, axis=1) == np.arange(new.shape[1])).all(), "not a permutation")
        io.check(np.array_equal(self.active, np.take_along_axis(self.mask, new, axis=1)),
                 "document slots changed")
        io.check(np.array_equal(self.old[~self.active], new[~self.active]), "fixed positions moved")


def reorder(base: np.ndarray, mask: np.ndarray, extra: np.ndarray) -> np.ndarray:
    return Permutation(base, mask).order(extra)


def addition(f: dict, t: float, d: float, r: float) -> np.ndarray:
    return t*f["text"] + d*f["date"] + r*f["stars"]


def ranks(order: np.ndarray, label: Labels) -> np.ndarray:
    match = order == label.which[:, None]
    return np.where(label.present, match.argmax(1) + 1, order.shape[1] + 1)


def compare(a: np.ndarray, b: np.ndarray) -> dict:
    diff = (a <= 10).astype(int) - (b <= 10)
    lo, hi = intervals(diff[:, None])
    return dict(base=int((b <= 10).sum()), hits=int((a <= 10).sum()), delta=int(diff.sum()),
                lo=float(lo[0]), hi=float(hi[0]), wins=int((diff > 0).sum()), losses=int((diff < 0).sum()))


def simulate(name: str, folder: Path) -> None:
    io.seed_all()
    io.protocol()
    io.protocol("slot_plan")
    io.check(io.load(io.HERE / "screen/bindings.json") == io.fingerprint(), "source changed")
    c, gold, folds, qids = io.binding("dev")
    f = features("covered", c, qids)
    ref = io.load(io.HERE / name / "audit.json")
    row = ref["dev"]
    src = io.HERE / ref["source"]
    export.verify_dev(src, row)
    s = export.predict(row, c, "dev")
    s = s / s.std()
    labels = Labels(c, gold)
    where = np.where(labels.present, labels.which, 200)
    base = labels.ranks(s)
    io.check(int((base<=10).sum()) == int(row["hits"]), "old baseline")
    qp = np.arange(len(c))[labels.present], labels.which[labels.present]
    io.check(f["mask"][qp].all(), "missing doc in covered condition")
    real = features("real", c, qids)
    io.check(not real["mask"][qp].any(), "leak in unseen condition")
    sim_task = Permutation(s, f["mask"])
    real_task = Permutation(s, real["mask"])
    folder.mkdir(exist_ok=False)
    io.save(folder / "plan.json", {"parent": name, "parent_hash": io.sha(io.HERE / name / "audit.json"),
               "script": io.sha(Path(__file__)), "params": PARAM, "conditional_only": True})
    rows, after = [], []
    for t, d, r in PARAM:
        order = sim_task.order(addition(f, t, d, r))
        actual = real_task.order(addition(real, t, d, r))
        io.check(np.array_equal(base, ranks(actual, labels)), "uncovered ranks changed")
        if t == d == r == 0:
            io.check(np.array_equal(order, sim_task.old), "bad null")
        rows.append(dict(key=key(t,d,r), tier="simulation", text=t, date=d, stars=r))
        after.append(ranks(order, labels))
    print("all", len(PARAM), "unchanged on the original split", flush=True)
    matrix = np.column_stack(after)
    result = evaluate(folder, rows, matrix, np.broadcast_to(base[:, None], matrix.shape), base,
                      base, folds, qids, where)
    selected = result[0]
    coef = selected["text"], selected["date"], selected["stars"]
    new = sim_task.order(addition(f, *coef))
    sim_task.check(new)
    real_order = real_task.order(addition(real, *coef))
    real_task.check(real_order)
    primary = compare(ranks(new, labels), base)
    actual = compare(ranks(real_order, labels), base)
    io.check(primary["delta"] == selected["delta"] and actual["delta"] == 0, "replay failed")
    lex = features("lexical", c, qids)
    lval = lex["scores"] / lex["scores"].std()
    llab = Labels(lex["candidates"], gold)
    alt = Permutation(lval, lex["mask"])
    reord = alt.order(addition(lex, *coef))
    alt.check(reord)
    check = compare(ranks(reord, llab), llab.ranks(lval))
    report = {"original_dev": actual, "all_have_docs_simulation": primary, "three_review_proxy": check,
              "selection_metric": "paired upper, covered simulation only", "selected": selected,
              "parameters": coef, "parent": name, "same_unseen_ranks": len(base)}
    io.save(folder / "audit.json", report)
    print(report, flush=True)


def create(folder: Path, dst: Path) -> None:
    io.seed_all()
    io.protocol()
    io.protocol("slot_plan")
    io.check(io.load(io.HERE / "screen/bindings.json") == io.fingerprint(), "source changed")
    audit = io.load(folder / "audit.json")
    record = io.load(folder / "plan.json")
    io.check(audit["selected"]["delta"] > 0, "not selected for export")
    io.check(record["script"] == io.sha(Path(__file__)), "different script")
    parent = io.HERE / audit["parent"]
    io.check(record["parent_hash"] == io.sha(parent / "audit.json"), "parent mismatch")
    ref = io.load(parent / "audit.json")
    io.check(ref["sha256"] == io.sha(parent / io.NAME), "parent changed")
    c, catalog, qids = io.binding("test")
    first = io.read_csv(parent / io.NAME, catalog, qids)
    raw = export.predict(ref["dev"], c, "test")
    io.check(np.array_equal(first, top(raw, c)), "old top-10 changed")
    f = features("test", c, qids)
    job = Permutation(raw/raw.std(), f["mask"])
    order = job.order(addition(f, *audit["parameters"]))
    job.check(order)
    out = np.take_along_axis(c, order[:, :10], axis=1)
    digest = export.emit(dst, qids, catalog, out)
    matched = (out[:, :, None] == first[:, None, :]).any(axis=2).sum(1)
    summary = dict(sha256=digest, parent_sha256=ref["sha256"], rows=len(out),
                   document_slots_fixed_everywhere=True, parameters=audit["parameters"],
                   changed_sets=int((matched != 10).sum()), original_dev=audit["original_dev"],
                   simulation_ref=io.sha(folder / "audit.json"), submitted_by_script=False)
    io.save(dst / "audit.json", summary)
    print(summary)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    parser = cli.add_subparsers(dest="command", required=True)
    sim = parser.add_parser("evaluate")
    sim.add_argument("name")
    sim.add_argument("folder", type=Path)
    emit = parser.add_parser("write")
    emit.add_argument("folder", type=Path)
    emit.add_argument("destination", type=Path)
    args = cli.parse_args()
    if args.command == "evaluate":
        simulate(args.name, args.folder)
    else:
        create(args.folder, args.destination)
