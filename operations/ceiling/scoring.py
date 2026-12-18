"""Label-free deterministic transforms on query x product-candidate matrices."""
from __future__ import annotations

from collections.abc import Iterator
from typing import NamedTuple

import numpy as np

from inputs import check, scores

# C is the main score. Other coefficients operate in common score SD units.
MIX = {
    "C": {"C": 1}, "A": {"A": 1}, "E": {"E": 1},
    "C_A": {"C": .5, "A": .5},
    "C_E25": {"C": .75, "E": .25},
    "C_E50": {"C": .5, "E": .5},
    "C_E75": {"C": .25, "E": .75},
    "C_diffE": {"C": 1, "E": .5, "A": -.5},
    "CE": {"CE": 1}, "C_CE": {"C": .5, "CE": .5},
    "C_E_CE": {"C": 1, "E": 1, "CE": 1},
    "D": {"D": 1}, "CN": {"CN": 1}, "CR": {"CR": 1},
    "C_CN": {"C": 1, "CN": 1}, "C_CR": {"C": 1, "CR": 1},
    "CE_CN": {"CE": 1, "CN": 1}, "CE_CR": {"CE": 1, "CR": 1},
    "CN_CR": {"CN": 1, "CR": 1},
    "CE_CN_CR": {"CE": 1, "CN": 1, "CR": 1},
    "CE_CN_CR_D": {"CE": 1, "CN": 1, "CR": 1, "D": 1},
}


def tier(mix: str) -> str:
    keys = set(MIX[mix])
    if keys & {"CN", "CR", "D"}:
        return "gpu"
    return "cpu_refit" if "CE" in keys else "ready"


def combine(weights: dict, store: dict, split: str = "dev") -> np.ndarray:
    value = None
    for key, weight in weights.items():
        if key not in store:
            store[key] = scores(key, split)
        a = store[key]
        piece = a * (weight / a.std())
        value = piece if value is None else value + piece
    check(value is not None and value.std() > 0, "empty mix")
    return value / value.std()


class Rule(NamedTuple):
    k: int = 0
    strength: float = 0.
    beta: float = 0.
    weight: float = 0.

    def name(self) -> str:
        return f"k{self.k}_s{self.strength:g}_b{self.beta:g}_w{self.weight:g}"


DEFAULT = Rule(10, .35)


def grid() -> list[Rule]:
    plain = [Rule(k, w) for k in (3, 10, 30) for w in (.2, .35, .5, .7)]
    soft = [Rule(10 if s else 0, s, beta, w)
            for beta in (1.5, 3.) for s in (0., .2, .35) for w in (.2, .5, 1.)]
    return [Rule(), *plain, *soft]


class Competitors:
    """Leave the scored query out of its item's penalty, including near ties."""

    def __init__(self, matrix: np.ndarray, items: np.ndarray):
        self.x = matrix
        self.items = items
        self._sets = None
        self._csls: dict[int, np.ndarray] = {}
        self._rival: dict[float, np.ndarray] = {}

    def hub(self, k: int) -> np.ndarray:
        if k not in self._csls:
            vals = self.x.ravel()
            if self._sets is None:
                order = np.lexsort((-vals, self.items.ravel()))
                ix = self.items.ravel()[order]
                starts = np.flatnonzero(np.r_[True, ix[1:] != ix[:-1]])
                counts = np.diff(np.r_[starts, len(order)])
                group = np.repeat(np.arange(len(starts)), counts)
                rank = np.arange(len(order)) - starts[group]
                self._sets = order, group, rank
            order, group, rank = self._sets
            table = np.full((int(group[-1]) + 1, k + 1), np.median(vals))
            keep = rank <= k
            table[group[keep], rank[keep]] = vals[order[keep]]
            penalty = table[:, :k].sum(axis=1)[group]
            inside = rank < k
            penalty[inside] += table[group[inside], k] - vals[order[inside]]
            answer = np.empty_like(vals)
            answer[order] = penalty / k
            self._csls[k] = answer.reshape(self.x.shape)
        return self._csls[k]

    def rival(self, beta: float) -> np.ndarray:
        if beta not in self._rival:
            prob = np.exp(beta * (self.x - self.x.max(1, keepdims=True)))
            prob /= prob.sum(1, keepdims=True)
            # Finite, smooth competition even for an extremely confident rival.
            odds = prob / np.maximum(1 - prob, 1 / 16)
            by_item = np.bincount(self.items.ravel(), weights=odds.ravel())
            other = np.maximum(by_item[self.items] - odds, 0.)
            self._rival[beta] = np.log1p(other) / beta
        return self._rival[beta]

    def apply(self, rule: Rule) -> np.ndarray:
        left = self.x - rule.strength * self.hub(rule.k) if rule.k else self.x
        return left - rule.weight * self.rival(rule.beta) if rule.beta else left

    def variants(self, rules: list[Rule]) -> Iterator[tuple[Rule, np.ndarray]]:
        for rule in rules:
            yield rule, self.apply(rule)


def top(scores_: np.ndarray, c: np.ndarray) -> np.ndarray:
    order = np.argsort(-scores_, axis=1, kind="stable")[:, :10]
    return np.take_along_axis(c, order, axis=1)


class Labels:
    def __init__(self, c: np.ndarray, gold: np.ndarray):
        same = c == gold[:, None]
        self.present = same.any(1)
        self.which = same.argmax(1)
        self.pos = np.arange(c.shape[1])[None, :] < self.which[:, None]

    def ranks(self, matrix: np.ndarray) -> np.ndarray:
        actual = matrix[np.arange(len(matrix)), self.which, None]
        higher = (matrix > actual) | ((matrix == actual) & self.pos)
        return np.where(self.present, 1 + higher.sum(1), matrix.shape[1] + 1)
