"""Evaluate a new set of wider, hash-isolated neighbor measurements."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

import families
import inputs as io
from bridge import feature
from evaluate import evaluate
from scoring import MIX, Competitors, Labels, Rule, combine
from wide_data import EMB_HASH, FIELDS, VIEWS

RULES = (*families.RULES, Rule(10, .35, 1.5, 3.))
AXES = {**{name: (name,) for name in VIEWS}, "all": VIEWS, "lex": ("lex24", "lex64")}
GROUPS = ("lex24", "lex64", "union64", "lex", "all")
PAIRS = ((.1,.25), (.2,.35), (.35,.35), (.35,.5), (.5,.5), (.35,.65))


def read(mode: str, views: tuple = VIEWS) -> dict:
    io.protocol("wide_plan")
    folder = io.HERE / f"wide_{mode}"
    audit = io.load(folder / "audit.json")
    path = folder / "wide.npz"
    io.check(audit["mode"] == mode and audit["bert"] == EMB_HASH, "wrong bank")
    io.check(audit["features_sha256"] == io.sha(path)
             and audit["candidates"] == io.sha(io.BIND / f"{mode}_c200.npy"), "wrong features")
    io.check(audit["source"] == io.sha(io.HERE / "wide_data.py")
             and audit["time"] == io.sha(io.HERE / "time_bank.py")
             and audit["neighbors"] == io.sha(io.HERE / "neighbors.py")
             and audit["plan"] == io.sha(io.HERE / "wide_plan.md"), "changed recipe")
    with np.load(path, allow_pickle=False) as bank:
        return {f"{view}_{f}": feature(bank[f"{view}_{f}"]) for view in views for f in FIELDS}


def signals(z: dict, axis: str) -> tuple:
    views = AXES[axis]
    text = sum(z[view+"_text"] for view in views) / len(views)
    time = sum(z[view+"_"+f] for view in views for f in ("time", "sorted", "density")) / (3*len(views))
    return text, time


def fixed(x: np.ndarray, ev: tuple, t: float, h: float) -> np.ndarray:
    s = x+t*ev[0]+h*ev[1]
    return s/s.std()


def reconstruct(row: dict, mode: str) -> np.ndarray:
    z = read(mode, AXES[row["wide"]])
    x = combine(MIX[row["mix"]], {}, mode)
    if row["method"] == "fixed":
        return fixed(x, signals(z, row["wide"]), float(row["text_weight"]), float(row["time_weight"]))
    io.check(row["method"] == "logit", "unknown fusion")
    folder = io.HERE / "wide"
    io.check(io.sha(folder / "coeffs.json") == io.load(folder / "binding.json")["coeffs"],
             "bad coefficients")
    model = io.load(folder / "coeffs.json")[row["model_id"]]
    folds = io.binding("dev")[2] if mode == "dev" else None
    return families.weighted(x, z, model, mode, folds)


def main(folder: Path) -> None:
    io.seed_all()
    io.protocol()
    io.check(io.load(io.HERE / "screen/bindings.json") == io.fingerprint(), "source changed")
    c, gold, folds, qids = io.binding("dev")
    z = read("dev")
    labels = Labels(c, gold)
    where = np.where(labels.present, labels.which, 200)
    folder.mkdir(exist_ok=False)
    io.save(folder / "plan.json", dict(mixes=families.MIXES, rules=[r._asdict() for r in RULES],
            views=AXES, penalty=[.01, .1], script=io.sha(Path(__file__)),
            features=io.sha(io.HERE / "wide_dev/audit.json"), fit=io.sha(io.HERE / "families.py")))
    with np.load(io.HERE / "families/ranks.npz") as trial:
        prev = dict(zip(trial["keys"].tolist(), trial["ranks"].T, strict=True))
        base, base_pre = trial["base"], trial["base_pre"]
    inputs, models, meta, after, before = {}, {}, [], [], []
    parity = []

    def collect(x: np.ndarray, mix: str, method: str, group: str, t: float = 0.,
                h: float = 0., cost: float = 0.) -> None:
        ident = f"{mix}/{group}/t{t:g}_d{h:g}" if method == "fixed" else f"{mix}/{group}/l{cost:g}"
        initial = labels.ranks(x)
        for rule, result in Competitors(x, c).variants(RULES):
            ranks = labels.ranks(result)
            if method == "fixed" and group == "lex24":
                tag = f"{mix}/avg24/t{t:g}_d{h:g}/{rule.name()}"
                if tag in prev:
                    io.check(np.array_equal(ranks, prev[tag]), "anchor mismatch")
                    parity.append(tag)
            meta.append(dict(key=f"{ident}/{rule.name()}", tier="ready", mix=mix, method=method,
                             wide=group, text_weight=t, time_weight=h, penalty=cost,
                             model_id=ident, **rule._asdict()))
            after.append(ranks)
            before.append(initial)

    for mix in families.MIXES:
        raw = combine(MIX[mix], inputs)
        for axis in AXES:
            ev = signals(z, axis)
            for t, h in PAIRS:
                collect(fixed(raw, ev, t, h), mix, "fixed", axis, t, h)
        print("fixed", mix, len(after), flush=True)
        for group in GROUPS:
            fields = [view+"_"+f for view in AXES[group] for f in FIELDS]
            x = np.stack([raw]+[z[field] for field in fields], axis=2)
            for cost in (.01, .1):
                coef = {}
                for fold in np.unique(folds):
                    use = folds != fold
                    coef[str(fold)] = families.fit(x[use], where[use], cost).tolist()
                model = dict(fields=fields, folds=coef, full=families.fit(x, where, cost).tolist())
                models[f"{mix}/{group}/l{cost:g}"] = model
                fitted = families.weighted(raw, z, model, "dev", folds)
                collect(fitted, mix, "logit", group, cost=cost)
            print("fit", mix, group, len(after), flush=True)
    io.check(len(parity) == 24, "anchor count")
    io.save(folder / "coeffs.json", models)
    io.save(folder / "binding.json", {"coeffs": io.sha(folder / "coeffs.json"), "replayed": parity})
    evaluate(folder, meta, np.stack(after, 1), np.stack(before, 1), base, base_pre, folds, qids, where)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("out", type=Path)
    main(cli.parse_args().out)
