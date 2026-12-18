"""Pool real DEV comparisons. Conditional simulations and negative controls are excluded."""
from __future__ import annotations

import argparse
import csv
import hashlib
from pathlib import Path

import numpy as np

import evaluate
import inputs as io


def collect(trials: list[str]) -> tuple:
    base = folds = where = qhash = None
    total = ready = 0
    details, vectors, counts = {}, {}, {}
    for name in trials:
        path = io.HERE / name
        with (path/"ranking.csv").open(encoding="utf-8") as stream:
            rows = {r["key"]: r for r in csv.DictReader(stream)}
        with np.load(path/"ranks.npz", allow_pickle=False) as z:
            if base is None:
                base = z["base"]
                folds = z["folds"]
                where = z["where"]
                qhash = str(z["qids_sha"])
            io.check(np.array_equal(base, z["base"]) and np.array_equal(folds, z["folds"])
                     and np.array_equal(where, z["where"]) and qhash == str(z["qids_sha"]),
                     "different evaluation sets")
            keys = z["keys"].tolist()
            io.check(set(keys) == set(rows) and len(keys) == len(rows), "different settings")
            total += len(rows)
            counts[name] = {"all": len(keys), "ready": 0}
            for k, hits in zip(keys, (z["ranks"]<=10).T, strict=True):
                row = rows[k].copy()
                if row["tier"] != "ready":
                    continue
                io.check(row.get("control","0") == "0", "negative control")
                ready += 1
                counts[name]["ready"] += 1
                alias = f"{name}/{k}"
                io.check(hits.sum() == int(row["hits"]), "hit parity")
                token = np.packbits(hits).tobytes()
                if token not in details or details[token]["name"] > alias:
                    details[token] = dict(name=alias, trial=name, key=k, hits=int(hits.sum()),
                        delta=int(row["delta"]), wins=int(row["wins"]), losses=int(row["losses"]),
                        lo=float(row["lo"]), hi=float(row["hi"]), abs_lo=float(row["abs_lo"]),
                        abs_hi=float(row["abs_hi"]), pre=int(row["pre"]), pre_delta=int(row["pre_delta"]),
                        pre_lo=float(row["pre_lo"]), pre_hi=float(row["pre_hi"]),
                        **{f"fold_{i}": int(row[f"fold_{i}"]) for i in range(5)})
                    vectors[token] = hits.astype(np.int16)
    order = sorted(details, key=lambda x: evaluate.preference(
        details[x]["name"], details[x]["hits"], details[x]["losses"], details[x]["hi"]))
    records = [details[t] for t in order]
    hits = np.column_stack([vectors[t] for t in order])
    report = dict(evaluated=total, ready=ready, distinct_hits=len(order), pooled=counts, qids_sha=qhash)
    return records, hits, base, folds, where, report


def resample(diff: np.ndarray, seed: int) -> tuple:
    rng = np.random.default_rng(seed)
    draws = []
    for _ in range(100):
        idx = rng.integers(0, len(diff), (100, len(diff)))
        draws.append(diff[idx].sum(axis=1))
    return np.quantile(np.vstack(draws), [.025, .975], axis=0)


def null_diagnostic(diff: np.ndarray) -> dict:
    rng = np.random.default_rng(io.SEED)
    changes = diff.astype(np.float32)
    null = []
    for _ in range(20):
        signs = rng.choice(np.array([-1.,1.], dtype=np.float32), (100, len(diff)))
        gain = signs @ changes
        null.extend(gain.max(axis=1).tolist())
    return dict(repetitions=len(null), median=float(np.median(null)), p95=float(np.quantile(null,.95)),
                max=float(np.max(null)), observed=int(diff.sum(0).max()),
                warning="descriptive only, data-dependent choices and dependent queries")


def main(folder: Path, trials: list) -> None:
    io.seed_all()
    io.protocol()
    io.protocol("audit_plan")
    io.check(io.load(io.HERE / "screen/bindings.json") == io.fingerprint(), "different scores")
    records, hits, base, folds, where, report = collect(trials)
    folder.mkdir(exist_ok=False)
    ref = (base<=10).astype(np.int16)
    io.check(ref.sum() == 3240, "baseline count")
    evaluate.write_table(folder / "pooled.csv", records)
    diff = hits-ref[:, None]
    io.check(np.array_equal(diff.sum(0), [row["delta"] for row in records]), "delta mismatch")
    lo, hi = evaluate.intervals(diff)
    io.check(np.allclose(lo, [r["lo"] for r in records]) and
             np.allclose(hi, [r["hi"] for r in records]), "different paired intervals")
    report["upside"] = records[0]
    report["observed"] = max(records, key=lambda r: r["hits"])
    report["absolute_upper"] = max(records, key=lambda r: r["abs_hi"])
    report["pre_or_post_nonpositive"] = next(r for r in records if min(r["lo"],r["pre_lo"]) <= 0)
    report["post_nonpositive"] = next(r for r in records if r["lo"]<=0)
    print(report["evaluated"], report["ready"], len(records), records[0]["name"], flush=True)
    names = [r["name"] for r in records]
    report["leave_one_fold_out"] = evaluate.sensitivity(names, hits, ref, folds,
                                                         {"union":list(range(len(names)))})["union"]
    report["null_maximum"] = null_diagnostic(diff)
    ids = list(dict.fromkeys(names.index(report[k]["name"]) for k in ["upside","observed","absolute_upper"]))
    checks = []
    for seed in (42, 101, 202, 303, 404, 505):
        lows, highs = resample(diff[:, ids], seed)
        for j, i in enumerate(ids):
            if seed == 42:
                io.check((lows[j],highs[j]) == (lo[i],hi[i]), "raw bootstrap mismatch")
            checks.append(dict(name=names[i], seed=seed, lo=float(lows[j]), hi=float(highs[j])))
    evaluate.write_table(folder / "resample.csv", checks)
    slices = {"base150":where<150, "extra50":(where>=150)&(where<200), "outside":where>=200,
              "hit":base<=10, "11to20":(base>10)&(base<=20), "21to30":(base>20)&(base<=30),
              "31plus":(base>30)&(base<=200)}
    split = []
    for i in ids:
        for kind, mask in slices.items():
            d = diff[mask,i]
            split.append(dict(name=names[i], slice=kind, n=int(mask.sum()), baseline=int(ref[mask].sum()),
                              hits=int(hits[mask,i].sum()), wins=int((d>0).sum()), losses=int((d<0).sum())))
    evaluate.write_table(folder / "slices.csv", split)
    report["selection_hash"] = hashlib.sha256(np.packbits(hits[:, 0]).tobytes()).hexdigest()
    report["paired_upper_vs_observed"] = None
    if len(ids)>1:
        a, b = hits[:,0], hits[:,ids[1]]
        lo, hi = resample((a-b)[:,None], 42)
        report["paired_upper_vs_observed"] = dict(diff=int((a-b).sum()), lo=float(lo[0]), hi=float(hi[0]),
                                                   wins=int((a>b).sum()), losses=int((a<b).sum()))
    io.save(folder/"summary.json", report)
    print(report["leave_one_fold_out"], report["null_maximum"])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("out", type=Path)
    cli.add_argument("trials", nargs="+")
    args = cli.parse_args()
    main(args.out, args.trials)
