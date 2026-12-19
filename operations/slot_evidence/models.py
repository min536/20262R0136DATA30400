"""Model matrix, conditional-logit fit and slot refilling for the own-review evidence step."""
from __future__ import annotations

import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp

from evidence import FEATURES

BASIC = ("text_doc", "t_close", "t_c180", "stars")
PENALTY = 0.01


def codex_normalize(value: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Row standardisation among covered candidates, clipped at 3 (slot_data.normalize)."""
    n = np.maximum(mask.sum(axis=1, keepdims=True), 1)
    m = np.where(mask, value, 0.).sum(axis=1, keepdims=True) / n
    d = np.where(mask, value - m, 0.)
    return np.clip(d / np.maximum(1e-12, np.sqrt((d * d).sum(axis=1, keepdims=True) / n)), -3., 3.)


def base_columns(feat: dict, base: np.ndarray) -> tuple:
    """Base score per competitor; outside documents get the row minimum and a flag."""
    inside = feat["comp_col"] >= 0
    valid = feat["comp_doc"] >= 0
    col = np.where(inside, feat["comp_col"], 0).astype(np.int64)
    value = np.where(inside, np.take_along_axis(base, col, axis=1), base.min(1, keepdims=True))
    return value, inside, valid


def codex_scores(feat: dict, base: np.ndarray, weights: tuple = (.1, .75, .1),
                 order: tuple = FEATURES) -> np.ndarray:
    value, inside, _ = base_columns(feat, base)
    raw = {name: feat["raw"][:, :, order.index(name)].astype(np.float64) for name in BASIC}
    text = codex_normalize(raw["text_doc"], inside)
    date = (codex_normalize(raw["t_close"], inside) + codex_normalize(raw["t_c180"], inside)) / 2
    stars = codex_normalize(raw["stars"], inside)
    t, d, r = weights
    return value + t * text + d * date + r * stars


def matrix(feat: dict, base: np.ndarray, names: tuple, order: tuple = FEATURES) -> np.ndarray:
    value, inside, valid = base_columns(feat, base)
    cols = [order.index(name) for name in names]
    parts = [value[:, :, None], (valid & ~inside)[:, :, None].astype(np.float64),
             feat["z"][:, :, cols], feat["lr"][:, :, cols]]
    return np.concatenate(parts, axis=2).astype(np.float64)


def fit_logit(x: np.ndarray, valid: np.ndarray, y: np.ndarray) -> np.ndarray:
    use = y >= 0
    x, valid, y = x[use], valid[use], y[use]
    n, w, d = x.shape
    flat = np.ascontiguousarray(x).reshape(n * w, d)
    floor = np.where(valid, 0., -1e30)
    rows = np.arange(n)

    def loss(beta: np.ndarray) -> tuple:
        logits = (flat @ beta).reshape(n, w) + floor
        lse = logsumexp(logits, axis=1, keepdims=True)
        value = (lse.ravel() - logits[rows, y]).mean() + .5 * PENALTY * (beta[1:] @ beta[1:])
        grad = np.exp(logits - lse)
        grad[rows, y] -= 1
        slope = (grad.ravel() @ flat) / n
        slope[1:] += PENALTY * beta[1:]
        return value, slope

    start = np.zeros(d)
    start[0] = 1.
    out = minimize(loss, start, jac=True, method="L-BFGS-B",
                   bounds=[(1e-3, None)] + [(None, None)] * (d - 1),
                   options={"maxiter": 1000, "ftol": 1e-11, "gtol": 1e-7})
    if not np.isfinite(out.x).all():
        raise ValueError("logit failed")
    return out.x


def refill(base: np.ndarray, c: np.ndarray, feat: dict, score: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """Top-10 items when covered slots are refilled by ``score``; other positions stay."""
    old, mask = feat["old"], feat["mask"]
    active = np.take_along_axis(mask, old, axis=1)[:, :10]
    kept = np.take_along_axis(c, old[:, :10], axis=1)
    order = np.argsort(-np.where(valid, score, -np.inf), axis=1, kind="stable")[:, :10]
    chosen = np.take_along_axis(feat["comp_item"], order, axis=1)
    seq = active.cumsum(1) - 1
    out = np.where(active, np.take_along_axis(chosen, np.maximum(seq, 0), axis=1), kept)
    if not (np.diff(np.sort(out, axis=1), axis=1) > 0).all() or out.min() < 0:
        raise ValueError("refill produced duplicates or padding")
    return out.astype(np.int32)
