"""Fixed and held-out logistic fusion of neighbor evidence on the same candidate matrix."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp

import inputs as io
from bridge import feature
from evaluate import evaluate
from scoring import DEFAULT, MIX, Competitors, Labels, Rule, combine

RULES = (DEFAULT, Rule(10, .35, 3., 1.), Rule(10, .35, 1.5, 2.))
MIXES = ("C", "C_E50")
FIELDS = ("text", "time", "sorted", "density")
NORMAL = [f"{name}{k}" for k in (3, 8, 24) for name in FIELDS]
GROUPS = {"pair": ["text8", "time8"], "dist": NORMAL,
          "rich": NORMAL + [f"{name}{k}" for k in (3, 8, 24) for name in ("rating", "match")]}
COST = (.001, .01, .1)


def bank(mode: str) -> dict:
    folder = io.HERE / f"family_{mode}"
    record = io.load(folder / "audit.json")
    io.protocol("family_plan")
    io.check(record["mode"] == mode and record["features_sha256"] == io.sha(folder / "bank.npz"),
             "bad bank hash")
    io.check(record["candidates"] == io.sha(io.BIND / f"{mode}_c200.npy")
             and record["source"] == io.sha(io.HERE / "time_bank.py")
             and record["neighbors"] == io.sha(io.HERE / "neighbors.py")
             and record["plan"] == io.sha(io.HERE / "family_plan.md"), "changed feature path")
    with np.load(folder / "bank.npz", allow_pickle=False) as cache:
        z = {k: feature(cache[k]) for k in cache.files}
    for k in (3, 8, 24):
        z[f"match{k}"] = np.clip(z[f"text{k}"] * z[f"time{k}"], -3., 3.)
        z[f"avg{k}"] = sum(z[f"{f}{k}"] for f in ("time", "sorted", "density"))/3
    return z


def objective(x: np.ndarray, y: np.ndarray, penalty: float):
    n, width, d = x.shape
    flat = np.ascontiguousarray(x).reshape(n * width, d)
    pos = np.arange(n), y

    def loss(beta: np.ndarray) -> tuple:
        logits = (flat @ beta).reshape(n, width)
        lse = logsumexp(logits, axis=1, keepdims=True)
        value = (lse.ravel() - logits[pos]).mean() + .5 * penalty * (beta[1:] @ beta[1:])
        grad = np.exp(logits-lse)
        grad[pos] -= 1
        slope = (grad.ravel() @ flat) / n
        slope[1:] += penalty * beta[1:]
        return value, slope
    return loss


def fit(x: np.ndarray, y: np.ndarray, penalty: float) -> np.ndarray:
    observed = (y >= 0) & (y < x.shape[1])
    io.check(observed.any(), "no gold candidates")
    d = x.shape[-1]
    initial = np.zeros(d)
    initial[0] = 2.
    out = minimize(objective(x[observed], y[observed], penalty), initial, jac=True, method="L-BFGS-B",
                   bounds=[(.001, None)] + [(None, None)]*(d-1),
                   options={"ftol": 1.e-10, "gtol": 1.e-7, "maxiter": 150})
    io.check(out.success and np.isfinite(out.x).all(), "optimization failed")
    return out.x


def fixed(raw: np.ndarray, z: dict, group: str, k: int, t: float, h: float) -> np.ndarray:
    values = raw + t*z[f"text{k}"] + h*z[f"{group}{k}"]
    return values / values.std()


def weighted(raw: np.ndarray, z: dict, model: dict, mode: str, folds=None) -> np.ndarray:
    result = raw.copy()
    if mode == "test":
        beta = np.asarray(model["full"])
        for i, field in enumerate(model["fields"], start=1):
            result += z[field] * (beta[i] / beta[0])
    else:
        io.check(folds is not None, "missing fold indices")
        for fold in np.unique(folds):
            beta = np.asarray(model["folds"][str(fold)])
            keep = folds == fold
            for i, field in enumerate(model["fields"], start=1):
                result[keep] += z[field][keep] * (beta[i] / beta[0])
    return result / result.std()


def reconstruct(row: dict, mode: str) -> np.ndarray:
    z = bank(mode)
    raw = combine(MIX[row["mix"]], {}, mode)
    if row["method"] == "fixed":
        return fixed(raw, z, row["family"], int(row["size"]),
                     float(row["text_weight"]), float(row["time_weight"]))
    io.check(row["method"] == "logit", "unknown model")
    folder = io.HERE / "families"
    io.check(io.sha(folder / "coeffs.json") == io.load(folder / "binding.json")["coeffs"],
             "bad fitted coefficients")
    model = io.load(folder / "coeffs.json")[row["model_id"]]
    folds = io.binding("dev")[2] if mode == "dev" else None
    return weighted(raw, z, model, mode, folds)


def main(folder: Path) -> None:
    io.seed_all()
    io.protocol()
    io.check(io.load(io.HERE / "screen/bindings.json") == io.fingerprint(), "changed inputs")
    c, gold, folds, qids = io.binding("dev")
    z = bank("dev")
    labels = Labels(c, gold)
    where = np.where(labels.present, labels.which, 200)
    folder.mkdir(exist_ok=False)
    io.save(folder / "plan.json", dict(mixes=MIXES, rules=[r._asdict() for r in RULES],
            fields=GROUPS, penalty=COST, script=io.sha(Path(__file__)),
            features=io.sha(io.HERE / "family_dev/audit.json")))
    with np.load(io.HERE / "rival/ranks.npz") as trial:
        prev = dict(zip(trial["keys"].tolist(), trial["ranks"].T, strict=True))
        base, base_pre = trial["base"], trial["base_pre"]
    inputs, models, meta, after, before = {}, {}, [], [], []
    parity = []

    def collect(x: np.ndarray, mix: str, method: str, family: str, size: int = 0, t: float = 0.,
                h: float = 0., cost: float = 0.) -> None:
        ident = (f"{mix}/{family}{size}/t{t:g}_d{h:g}" if method == "fixed"
                 else f"{mix}/{family}/l{cost:g}")
        initial = labels.ranks(x)
        for rule, result in Competitors(x, c).variants(RULES):
            ranks = labels.ranks(result)
            if family == "time" and size == 8:
                tag = f"{mix}/t{t:g}_d{h:g}/{rule.name()}/i0"
                io.check(np.array_equal(ranks, prev[tag]), "shared anchor ranks")
                parity.append(tag)
            meta.append(dict(key=f"{ident}/{rule.name()}", tier="ready", mix=mix, method=method,
                             family=family, size=size, text_weight=t, time_weight=h, penalty=cost,
                             model_id=ident, **rule._asdict()))
            after.append(ranks)
            before.append(initial)

    for mix in MIXES:
        raw = combine(MIX[mix], inputs)
        for k in (8, 24):
            for group in ("time", "density", "sorted", "avg"):
                for t in (.1, .2, .35):
                    for h in (.25, .35, .5):
                        collect(fixed(raw, z, group, k, t, h), mix, "fixed", group, k, t, h)
        print("fixed", mix, "done", len(after), flush=True)
        for name, fields in GROUPS.items():
            x = np.stack([raw] + [z[field] for field in fields], axis=2)
            for cost in COST:
                coef = {}
                for fold in np.unique(folds):
                    train = folds != fold
                    coef[str(fold)] = fit(x[train], where[train], cost).tolist()
                model = dict(fields=fields, full=fit(x, where, cost).tolist(), folds=coef)
                models[f"{mix}/{name}/l{cost:g}"] = model
                fitted = weighted(raw, z, model, "dev", folds)
                collect(fitted, mix, "logit", name, cost=cost)
            print("fit", mix, name, len(after), flush=True)
    io.check(len(parity) == 54, "not all anchors matched")
    io.save(folder / "coeffs.json", models)
    io.save(folder / "binding.json", {"coeffs": io.sha(folder / "coeffs.json"), "replayed": parity})
    results = evaluate(folder, meta, np.stack(after, 1), np.stack(before, 1), base, base_pre,
                       folds, qids, where)
    for method in ("fixed", "logit"):
        best = next(r for r in results if r["method"] == method)
        print(method, best["key"], best["hits"], best["lo"], best["hi"])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("out", type=Path)
    main(cli.parse_args().out)
