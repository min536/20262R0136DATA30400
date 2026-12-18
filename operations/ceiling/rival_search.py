"""Third-stage comparison. Exact support uses each rival query's other choices."""
from __future__ import annotations

import argparse
from collections.abc import Iterator
from pathlib import Path

import numpy as np

import bridge
import inputs as io
from evaluate import evaluate
from scoring import DEFAULT, MIX, Competitors, Labels, Rule, combine

NAMES = ["C", "C_E50"]
TEXT = [.1, .2, .35]
TIME = [.25, .35, .5, .7, 1.]
BETAS = [1.5, 3.]
BASE_WEIGHTS = [.5, 1., 1.5, 2.]
ITER_WEIGHTS = [1., 1.5]


def steps(x: np.ndarray, c: np.ndarray, beta: float, gamma: float, n: int) -> Iterator[np.ndarray]:
    s = np.exp(beta * (x - x.max(1, keepdims=True)))
    a = s
    for i in range(n):
        other_mass = np.maximum(a.sum(axis=1, keepdims=True) - a, 1.e-250)
        odds = np.minimum(16., s / other_mass)
        total = np.bincount(c.ravel(), weights=odds.ravel())
        penalty = gamma / beta * np.log1p(np.maximum(total[c] - odds, 0.))
        yield x - penalty
        if i+1 < n:
            a = s * np.exp(-beta*penalty)


def apply(x: np.ndarray, c: np.ndarray, rule: Rule, n: int) -> np.ndarray:
    task = Competitors(x, c)
    if n == 0:
        return task.apply(rule)
    z = task.apply(Rule(rule.k, rule.strength))
    result = z
    for result in steps(z, c, rule.beta, rule.weight, n):
        pass
    return result


def variants(x: np.ndarray, c: np.ndarray) -> Iterator[tuple]:
    task = Competitors(x, c)
    z = task.apply(DEFAULT)
    yield DEFAULT, 0, z
    for beta in BETAS:
        for w in BASE_WEIGHTS:
            rule = Rule(10, .35, beta, w)
            yield rule, 0, task.apply(rule)
        for w in ITER_WEIGHTS:
            rule = Rule(10, .35, beta, w)
            for n, value in enumerate(steps(z, c, beta, w, 3), start=1):
                if n in (1, 3):
                    yield rule, n, value


def main(folder: Path) -> None:
    io.seed_all()
    io.protocol()
    io.protocol("rival_plan")
    io.check(io.load(io.HERE / "screen/bindings.json") == io.fingerprint(), "changed inputs")
    c, gold, folds, qids = io.binding("dev")
    labels = Labels(c, gold)
    where = np.where(labels.present, labels.which, 200)
    evidence = bridge.features("dev")
    folder.mkdir(exist_ok=False)
    io.save(folder / "plan.json", dict(mixtures=NAMES, text=TEXT, time=TIME, beta=BETAS,
             base_weight=BASE_WEIGHTS, iter_weight=ITER_WEIGHTS, script=io.sha(Path(__file__)),
             bridge=io.sha(io.HERE / "bridge.py"), neighbor=io.sha(io.HERE / "neighbor_dev/audit.json")))
    with np.load(io.HERE / "bridge/ranks.npz") as file:
        previous = dict(zip(file["keys"].tolist(), file["ranks"].T, strict=True))
        base, base_pre = file["base"], file["base_pre"]
    store, meta, after, before = {}, [], [], []
    parity = 0
    for mix in NAMES:
        raw = combine(MIX[mix], store)
        for t in TEXT:
            for h in TIME:
                x = bridge.augment(raw, evidence, t, h)
                initial = labels.ranks(x)
                for rule, n, result in variants(x, c):
                    tag = f"{mix}/t{t:g}_d{h:g}/{rule.name()}"
                    key = f"{tag}/i{n}"
                    ranks = labels.ranks(result)
                    if n == 0 and tag in previous:
                        io.check(np.array_equal(previous[tag], ranks), "anchor mismatch")
                        parity += 1
                    meta.append(dict(key=key, tier="ready", mix=mix, text_weight=t, time_weight=h,
                                     iterations=n, **rule._asdict()))
                    after.append(ranks)
                    before.append(initial)
        print(mix, "scored", len(after), "shared", parity, flush=True)
    io.check(parity == 18, "missed shared configurations")
    evaluate(folder, meta, np.stack(after, 1), np.stack(before, 1), base, base_pre, folds, qids, where)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("out", type=Path)
    main(cli.parse_args().out)
