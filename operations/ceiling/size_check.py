"""Diagnostic only. Each DEV row is scored once in smaller unlabeled query groups."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

import bridge
import inputs as io
from evaluate import write_table
from rival_search import apply
from scoring import DEFAULT, MIX, Labels, Rule, combine


def panels(names: list[str]) -> tuple[dict, dict]:
    result, checks, store = {}, {}, {}
    ev = bridge.features("dev")
    result["reference"] = (combine(MIX["C"], store), DEFAULT, 0)
    checks["reference"] = 3240
    for name in names:
        audit = io.load(io.HERE / name / "audit.json")
        row = audit["dev"]
        rule = Rule(int(row["k"]), float(row["strength"]), float(row["beta"]), float(row["weight"]))
        if "variant" in row:
            import final_grid
            original, x = final_grid.sources(row["mix"],row["variant"], "dev")
            result[name] = (x, row, original)
            checks[name] = int(row["hits"])
            continue
        if "wide" in row:
            import wide
            x = wide.reconstruct(row, "dev")
        elif "family" in row:
            import families
            x = families.reconstruct(row, "dev")
        else:
            x = combine(MIX[row["mix"]], store)
            x = bridge.augment(x, ev, float(row.get("text_weight", 0)), float(row.get("time_weight", 0)))
        result[name] = (x, rule, int(row.get("iterations", 0)))
        checks[name] = int(row["hits"])
    return result, checks


def run(names: list[str], path: Path) -> None:
    io.protocol("rival_plan")
    c, g, *_ = io.binding("dev")
    scores, expected = panels(names)
    out = []
    for parts in [1, 5, 2]:
        for seed in range(42, 43 if parts == 1 else 47):
            ids = np.random.default_rng(seed).permutation(len(c))
            totals = {k: 0 for k in scores}
            for ix in np.array_split(ids, parts):
                label = Labels(c[ix], g[ix])
                for k, (v, rule, n) in scores.items():
                    x = v[ix]
                    if isinstance(rule, dict):
                        import final_grid
                        ranked = final_grid.apply(rule, n[ix]/n[ix].std(), x/x.std(), c[ix])
                    else:
                        ranked = apply(x / x.std(), c[ix], rule, n)
                    totals[k] += int((label.ranks(ranked) <= 10).sum())
            if parts == 1:
                io.check(totals == expected, "anchor parity")
            for name in names:
                out.append(dict(model=name, queries=len(c)//parts, seed=seed, hits=totals[name],
                                baseline=totals["reference"], delta=totals[name]-totals["reference"]))
    write_table(path, out)
    for name in names:
        for n in (800, 2000, 4000):
            delta = [r["delta"] for r in out if r["model"] == name and r["queries"] == n]
            print(name, n, delta, round(float(np.mean(delta)), 1))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("out", type=Path)
    cli.add_argument("models", nargs="+")
    args = cli.parse_args()
    run(args.models, args.out)
