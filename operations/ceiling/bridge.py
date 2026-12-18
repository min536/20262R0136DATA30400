"""Second-stage, S1-free evidence from reviews of other catalog products."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

import inputs as io
from evaluate import evaluate
from scoring import DEFAULT, MIX, Competitors, Labels, Rule, combine, tier

NAMES = ["C", "C_E50", "C_E_CE"]
WEIGHTS = [0., .05, .10, .20, .35]
RULES = [DEFAULT, Rule(10, .35, 1.5, 1.), Rule(10, .35, 3., 1.)]


def feature(value: np.ndarray) -> np.ndarray:
    a = value.astype(np.float64)
    return np.clip((a - a.mean(1, keepdims=True)) / np.maximum(a.std(1, keepdims=True), 1e-12),
                   -3., 3.)


def features(mode: str, control: bool = False) -> tuple:
    io.protocol("neighbor_plan")
    folder = io.HERE / f"neighbor_{mode}"
    path = folder / "neighbors.npz"
    audit = io.load(folder / "audit.json")
    io.check(audit["mode"] == mode and audit["candidates"] == io.sha(io.BIND / f"{mode}_c200.npy"),
             "neighbor row binding")
    io.check(audit["plan_sha256"] == io.sha(io.HERE / "neighbor_plan.md")
             and audit["features_sha256"] == io.sha(path)
             and audit["script_sha256"] == io.sha(io.HERE / "neighbors.py")
             and audit["text_sha256"] == io.sha(io.ROOT / "src/reviewmatch/text.py"), "changed inputs")
    suffix = "_shuffled" if control else ""
    with np.load(path, allow_pickle=False) as z:
        return feature(z["text"+suffix]), feature(z["time"+suffix])


def augment(x: np.ndarray, evidence: tuple, text_weight: float, time_weight: float) -> np.ndarray:
    if not (text_weight or time_weight):
        return x
    a = x + text_weight * evidence[0] + time_weight * evidence[1]
    return a / a.std()


def main(folder: Path, control: bool) -> None:
    io.seed_all()
    io.protocol()
    io.check(io.load(io.HERE / "screen/bindings.json") == io.fingerprint(), "changed inputs")
    c, g, folds, qids = io.binding("dev")
    labels = Labels(c, g)
    where = np.where(labels.present, labels.which, 200)
    evidence = features("dev", control)
    folder.mkdir(exist_ok=False)
    io.save(folder / "plan.json", {"mixtures": NAMES, "weights": WEIGHTS, "control": control,
                                   "rules": [r._asdict() for r in RULES],
                                   "script_sha256": io.sha(Path(__file__)),
                                   "neighbor_sha256": io.sha(io.HERE / "neighbor_dev/audit.json")})
    store = {}
    ref = combine(MIX["C"], store)
    base_pre = labels.ranks(ref)
    base = labels.ranks(Competitors(ref, c).apply(DEFAULT))
    io.check(((base_pre <= 10).sum(), (base <= 10).sum()) == (3216, 3240), "baseline")
    meta, after, before = [], [], []
    for name in NAMES:
        x = combine(MIX[name], store)
        for t in WEIGHTS:
            for h in WEIGHTS:
                value = augment(x, evidence, t, h)
                raw = labels.ranks(value)
                for rule, result in Competitors(value, c).variants(RULES):
                    key = f"{name}/t{t:g}_d{h:g}/{rule.name()}"
                    meta.append(dict(key=key, tier=tier(name), mix=name,
                                     text_weight=t, time_weight=h, control=int(control), **rule._asdict()))
                    after.append(labels.ranks(result))
                    before.append(raw)
        print("scored", name, flush=True)
    evaluate(folder, meta, np.stack(after, 1), np.stack(before, 1), base, base_pre,
             folds, qids, where, crossfit=not control)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("out", type=Path)
    cli.add_argument("--control", action="store_true")
    args = cli.parse_args()
    main(args.out, args.control)
