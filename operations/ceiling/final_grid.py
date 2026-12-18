"""Last predeclared postprocessing search. No leaderboard access."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

import families
import inputs as io
import wide
from evaluate import evaluate
from scoring import MIX, Competitors, Labels, Rule, combine

AXES = [
    ("C_E50", "lex"),
    ("C_E50", "lex24"),
    ("C_E50", "rich"),
    ("C_E25", "lex"),
]
PAIRS = ((0.,0.), (1.,2.), (1.5,1.), (1.5,2.), (1.5,2.5), (2.,1.5), (2.,2.), (3.,1.), (3.,2.))


def sources(mix: str, variant: str, mode: str, scale: dict | None = None) -> tuple:
    original = combine(MIX[mix], {}, mode)
    if variant == "rich":
        row = {"mix":mix, "method":"logit", "model_id":f"{mix}/rich/l0.1"}
        return original, families.reconstruct(row, mode)
    z = wide.read(mode, wide.AXES[variant]) if scale is None else scale
    return original, wide.fixed(original, wide.signals(z, variant), .35, .5)


def rule_list() -> list:
    configs = [("full", 0, 0.)]
    configs += [(source, k, s) for source in ("full", "base")
                for k in (5, 10, 20) for s in (.2,.35,.5)]
    return [(source, Rule(k,s,beta,w)) for source,k,s in configs for beta,w in PAIRS]


def transform(source: str, rule: Rule, full: Competitors, base: Competitors) -> np.ndarray:
    io.check(source in ("full","base"), "unknown hub source")
    if source == "full":
        return full.apply(rule)
    value = full.x - rule.strength*base.hub(rule.k)
    return value - rule.weight*full.rival(rule.beta) if rule.beta else value


def predict(row: dict, c: np.ndarray, mode: str) -> np.ndarray:
    io.protocol("final_plan")
    orig, x = sources(row["mix"], row["variant"], mode)
    return apply(row, orig, x, c)


def apply(row: dict, orig: np.ndarray, x: np.ndarray, c: np.ndarray) -> np.ndarray:
    rule = Rule(int(row["k"]), float(row["strength"]), float(row["beta"]), float(row["weight"]))
    return transform(row["hub_source"], rule, Competitors(x, c), Competitors(orig, c))


def main(folder: Path) -> None:
    io.seed_all()
    io.protocol()
    io.protocol("final_plan")
    io.check(io.load(io.HERE / "screen/bindings.json") == io.fingerprint(), "input hashes")
    c, g, folds, qids = io.binding("dev")
    labels = Labels(c, g)
    where = np.where(labels.present, labels.which, 200)
    folder.mkdir(exist_ok=False)
    io.save(folder/"plan.json", dict(axes=AXES, pairs=PAIRS, script=io.sha(Path(__file__)),
            wide=io.sha(io.HERE/"wide.py"), families=io.sha(io.HERE/"families.py")))
    prev = {}
    for name in ("wide", "families"):
        with np.load(io.HERE / name / "ranks.npz") as trial:
            prev.update(zip(trial["keys"].tolist(), trial["ranks"].T, strict=True))
            base, base_pre = trial["base"], trial["base_pre"]
    z = wide.read("dev", wide.AXES["lex"])
    meta, after, before, parity = [], [], [], []
    for mix, variant in AXES:
        original, x = sources(mix, variant, "dev", z)
        left, right = Competitors(x,c), Competitors(original,c)
        initial = labels.ranks(x)
        suffix = "rich/l0.1" if variant=="rich" else f"{variant}/t0.35_d0.5"
        for source, rule in rule_list():
            value = transform(source, rule, left, right)
            ranks = labels.ranks(value)
            tag = f"{mix}/{suffix}/{rule.name()}"
            if source=="full" and tag in prev:
                io.check(np.array_equal(ranks, prev[tag]), "final anchor parity")
                parity.append(tag)
            key = f"{mix}/{variant}/{source}/{rule.name()}"
            meta.append(dict(key=key, tier="ready", mix=mix, variant=variant,
                             hub_source=source, **rule._asdict()))
            after.append(ranks)
            before.append(initial)
        print("scored", mix, variant, len(after), len(parity), flush=True)
    io.check(len(after) == 684 and len(parity) == 9, "anchor or grid count")
    io.save(folder/"anchors.json", parity)
    evaluate(folder, meta, np.stack(after, 1), np.stack(before, 1), base, base_pre, folds, qids, where)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("out", type=Path)
    main(cli.parse_args().out)
