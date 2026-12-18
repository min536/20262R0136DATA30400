"""Paired upper-endpoint selection. All competitors are scored on identical draws."""
from __future__ import annotations

import csv
import hashlib
from pathlib import Path

import numpy as np

from inputs import SEED, check, save

NBOOT = 10000


def intervals(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Rows are queries, columns are integer effects or counts."""
    rng = np.random.default_rng(SEED)
    n = len(values)
    mat = np.ascontiguousarray(values, dtype=np.float32)
    draws = np.empty((NBOOT, mat.shape[1]), dtype=np.float32)
    for i in range(0, NBOOT, 250):
        ix = rng.integers(0, n, (250, n)) + n * np.arange(250)[:, None]
        counts = np.bincount(ix.ravel(), minlength=250*n).reshape(250, n)
        draws[i:i+250] = counts.astype(np.float32) @ mat
    low, high = np.quantile(draws, [.025, .975], axis=0)
    return low, high


def preference(key: str, hit: int, loss: int, upper: float) -> tuple:
    return -upper, -hit, loss, key


def winner(keys: list, data: np.ndarray, ref: np.ndarray, upper: np.ndarray) -> int:
    gains = data.sum(0)
    losses = (data < ref[:, None]).sum(0)
    return min(range(len(keys)), key=lambda i: preference(keys[i], gains[i], losses[i], upper[i]))


def sensitivity(keys: list, data: np.ndarray, ref: np.ndarray, folds: np.ndarray,
                pools: dict[str, list[int]]) -> dict:
    """Leave one fold out for choosing the transform, not for re-fitting base models."""
    out = {pool: {"winners": [], "delta": []} for pool in pools}
    for f in np.unique(folds):
        held = folds == f
        diff = data[~held] - ref[~held, None]
        _, upper = intervals(diff)
        for pool, ids in pools.items():
            best = winner([keys[j] for j in ids], data[~held][:, ids], ref[~held], upper[ids])
            arm = ids[best]
            out[pool]["winners"].append(keys[arm])
            out[pool]["delta"].append(int((data[held, arm] - ref[held]).sum()))
    for obj in out.values():
        obj["total"] = sum(obj["delta"])
    return out


def write_table(path: Path, rows: list[dict]) -> None:
    with path.open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def evaluate(folder: Path, meta: list[dict], ranks: np.ndarray, before: np.ndarray,
             base: np.ndarray, base_pre: np.ndarray, folds: np.ndarray,
             qids: list, where: np.ndarray, crossfit: bool = True) -> list[dict]:
    keys = [row["key"] for row in meta]
    check(len(keys) == len(set(keys)), "duplicate configuration")
    check(ranks.shape == before.shape == (len(base), len(keys)), "shape mismatch")
    hit = (ranks <= 10).astype(np.int16)
    ref = (base <= 10).astype(np.int16)
    diff = hit - ref[:, None]
    lo, hi = intervals(diff)
    # Same resampling indices so absolute-hit intervals are directly comparable.
    abslo, abshi = intervals(hit)
    pre = (before <= 10).astype(np.int16)
    pre_delta = pre - (base_pre <= 10)[:, None]
    pre_lo, pre_hi = intervals(pre_delta)
    unique_folds = np.unique(folds)
    results = []
    for i, row in enumerate(meta):
        delta = diff[:, i]
        results.append(dict(row, hits=int(hit[:, i].sum()), delta=int(delta.sum()),
                            lo=float(lo[i]), hi=float(hi[i]), abs_lo=float(abslo[i]),
                            abs_hi=float(abshi[i]), wins=int((delta > 0).sum()),
                            losses=int((delta < 0).sum()), pre=int(pre[:, i].sum()),
                            pre_delta=int(pre_delta[:, i].sum()), pre_lo=float(pre_lo[i]),
                            pre_hi=float(pre_hi[i]),
                            **{f"fold_{f}": int(delta[folds == f].sum()) for f in unique_folds}))
    results.sort(key=lambda r: preference(r["key"], r["hits"], r["losses"], r["hi"]))
    write_table(folder / "ranking.csv", results)
    pools = {
        "ready": [i for i, row in enumerate(meta) if row["tier"] == "ready"],
        "cpu": [i for i, row in enumerate(meta) if row["tier"] != "gpu"],
        "all": list(range(len(meta))),
    }
    pools = {name: ids for name, ids in pools.items() if ids}
    summary = {}
    for pool, ids in pools.items():
        allowed = {keys[i] for i in ids}
        rows = [r for r in results if r["key"] in allowed]
        summary[pool] = dict(count=len(rows), upside=rows[0],
                             observed=max(rows, key=lambda r: r["hits"]),
                             absolute=max(rows, key=lambda r: r["abs_hi"]))
    if crossfit:
        summary["leave_one_fold_out"] = sensitivity(keys, hit, ref, folds, pools)
    slices = {"base150": where < 150, "extra50": (where >= 150) & (where < 200),
              "miss_pool": where == 200, "hit1to10": base <= 10,
              "11to20": (base > 10) & (base <= 20), "21to30": (base > 20) & (base <= 30),
              "31to200": (base > 30) & (base <= 200)}
    slice_rows = []
    for label, mask in slices.items():
        qhash = hashlib.sha256("\n".join(sorted(np.array(qids)[mask])).encode()).hexdigest()
        for i, key in enumerate(keys):
            d = diff[mask, i]
            slice_rows.append(dict(slice=label, n=int(mask.sum()), ids_sha256=qhash,
                                   key=key, wins=int((d > 0).sum()), losses=int((d < 0).sum())))
    write_table(folder / "slices.csv", slice_rows)
    save(folder / "summary.json", summary)
    np.savez_compressed(folder / "ranks.npz", keys=np.array(keys), ranks=ranks.astype(np.int16),
                        pre=before.astype(np.int16), base=base, base_pre=base_pre,
                        where=where, folds=folds, qids_sha=hashlib.sha256("\n".join(qids).encode()).hexdigest())
    for pool in pools:
        for criterion in ["upside", "observed"]:
            r = summary[pool][criterion]
            print(pool, criterion, r["key"], r["hits"], r["delta"], r["lo"], r["hi"], flush=True)
    return results
