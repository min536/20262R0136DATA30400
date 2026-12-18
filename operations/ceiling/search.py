"""Fresh CPU-only search over fixed score matrices. No training or submission."""
import argparse
from pathlib import Path

import numpy as np

import inputs as io
from evaluate import evaluate
from scoring import Competitors, DEFAULT, Labels, MIX, combine, grid, tier, top


def check_test() -> None:
    c, ids, qids = io.binding("test")
    base = io.read_csv(io.REF / io.NAME, ids, qids)
    original = combine(MIX["C"], {}, "test")
    check = top(Competitors(original, c).apply(DEFAULT), c)
    io.check(np.array_equal(check, base), "test mismatch")


def main(out: Path) -> None:
    io.seed_all()
    io.protocol()
    out.mkdir(exist_ok=False)
    io.save(out / "bindings.json", io.fingerprint())
    io.save(out / "plan.json", {"mix": MIX, "grid": [r._asdict() for r in grid()],
                               "code": {p.name: io.sha(p) for p in io.HERE.glob("*.py")}})
    check_test()
    c, g, folds, qids = io.binding("dev")
    labels = Labels(c, g)
    where = np.where(labels.present, labels.which, 200)
    store = {}
    baseline = combine(MIX["C"], store)
    base_pre = labels.ranks(baseline)
    base = labels.ranks(Competitors(baseline, c).apply(DEFAULT))
    io.check(((base_pre <= 10).sum(), (base <= 10).sum()) == (3216, 3240), "baseline")
    io.check(np.bincount(np.where(where < 150, 0, np.where(where < 200, 1, 2))).tolist()
             == [3648, 185, 167], "source mismatch")
    meta, after, before = [], [], []
    for name, weights in MIX.items():
        x = combine(weights, store)
        raw = labels.ranks(x)
        for rule, transformed in Competitors(x, c).variants(grid()):
            meta.append(dict(key=name + "/" + rule.name(), tier=tier(name), mix=name, **rule._asdict()))
            after.append(labels.ranks(transformed))
            before.append(raw)
        print("scored", name, flush=True)
    evaluate(out, meta, np.stack(after, 1), np.stack(before, 1), base, base_pre, folds, qids, where)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    main(parser.parse_args().out)
