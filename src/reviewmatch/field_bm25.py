from collections import Counter
from collections.abc import Mapping, Sequence
import json
import math
from numbers import Real
from pathlib import Path

import numpy as np
from scipy import sparse

from .text import combine_reviews, tokenize


FIELDS = ("title", "store", "features", "description")
NORMALIZATIONS = ("joint", "field")
QUERY_MODES = ("raw", "presence", "binary")


def _matrix(rows, columns, values, shape):
    matrix = sparse.csr_matrix(
        (np.asarray(values, dtype=np.float64), (np.asarray(rows, dtype=np.int64), np.asarray(columns, dtype=np.int64))),
        shape=shape,
        dtype=np.float64,
    )
    matrix.sum_duplicates()
    matrix.sort_indices()
    return matrix


def _finite(value, name, low=None, high=None):
    if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value):
        raise ValueError(f"{name} must be a finite number")
    if (low is not None and value < low) or (high is not None and value > high):
        raise ValueError(f"{name} is out of range")
    return float(value)


def validate_setting(setting):
    if not isinstance(setting, Mapping):
        raise TypeError("A lexical setting must be an object")
    expected = {"normalization", "field_weights", "k1", "b", "query_mode"}
    if set(setting) != expected:
        raise ValueError("A lexical setting must define exactly normalization, field_weights, k1, b and query_mode")
    if setting["normalization"] not in NORMALIZATIONS or setting["query_mode"] not in QUERY_MODES:
        raise ValueError("Unknown normalization or query mode")
    weights = setting["field_weights"]
    if not isinstance(weights, Mapping) or set(weights) != set(FIELDS):
        raise ValueError("Field weights must cover exactly the four catalog fields")
    clean = {field: _finite(weights[field], f"weight {field}", 0.0) for field in FIELDS}
    if not any(clean.values()):
        raise ValueError("At least one field weight must be positive")
    return {
        "normalization": setting["normalization"],
        "field_weights": clean,
        "k1": _finite(setting["k1"], "k1", 0.0),
        "b": _finite(setting["b"], "b", 0.0, 1.0),
        "query_mode": setting["query_mode"],
    }


class FieldCounts:
    def __init__(self, catalog: Sequence[Mapping]):
        if isinstance(catalog, (str, bytes)) or not len(catalog):
            raise ValueError("Catalog must be a nonempty sequence of products")
        self.item_ids = [item["item_id"] for item in catalog]
        if any(not isinstance(item_id, str) or not item_id for item_id in self.item_ids):
            raise ValueError("Product IDs must be nonempty strings")
        if len(set(self.item_ids)) != len(self.item_ids):
            raise ValueError("Product IDs must be unique")
        vocabulary = {}
        triplets = {field: ([], [], []) for field in FIELDS}
        lengths = {field: np.zeros(len(catalog), dtype=np.float64) for field in FIELDS}
        for row, item in enumerate(catalog):
            for field in FIELDS:
                value = item.get(field)
                if value is None:
                    value = ""
                if not isinstance(value, str):
                    raise TypeError(f"Metadata field {field} must be a string or null")
                counts = Counter(tokenize(value))
                lengths[field][row] = sum(counts.values())
                rows, columns, values = triplets[field]
                for term, count in counts.items():
                    rows.append(row)
                    columns.append(vocabulary.setdefault(term, len(vocabulary)))
                    values.append(count)
        shape = (len(catalog), len(vocabulary))
        self.vocabulary = vocabulary
        self.counts = {field: _matrix(*triplets[field], shape) for field in FIELDS}
        self.lengths = lengths
        self._prepare_ties()

    def _prepare_ties(self):
        order = np.argsort(np.asarray(self.item_ids), kind="stable")
        self.tie_rank = np.empty(len(order), dtype=np.int64)
        self.tie_rank[order] = np.arange(len(order))

    def save(self, path):
        path = Path(path)
        path.mkdir(parents=True, exist_ok=False)
        for field in FIELDS:
            sparse.save_npz(path / f"{field}.npz", self.counts[field], compressed=False)
        np.savez(path / "lengths.npz", **self.lengths)
        (path / "terms.json").write_text(json.dumps({"item_ids": self.item_ids, "vocabulary": list(self.vocabulary)}), encoding="utf-8")

    @classmethod
    def load(cls, path):
        path = Path(path)
        terms = json.loads((path / "terms.json").read_text(encoding="utf-8"))
        counts = cls.__new__(cls)
        counts.item_ids = terms["item_ids"]
        counts.vocabulary = {term: position for position, term in enumerate(terms["vocabulary"])}
        counts.counts = {field: sparse.load_npz(path / f"{field}.npz").tocsr() for field in FIELDS}
        with np.load(path / "lengths.npz") as lengths:
            counts.lengths = {field: lengths[field] for field in FIELDS}
        shape = (len(counts.item_ids), len(counts.vocabulary))
        if any(matrix.shape != shape for matrix in counts.counts.values()) or any(len(value) != shape[0] for value in counts.lengths.values()):
            raise ValueError("Saved field counts have inconsistent dimensions")
        counts._prepare_ties()
        return counts

    def weights(self, setting):
        setting = validate_setting(setting)
        field_weights = setting["field_weights"]
        k1, b = setting["k1"], setting["b"]
        active = [field for field in FIELDS if field_weights[field] > 0]
        n_documents = len(self.item_ids)
        if setting["normalization"] == "joint":
            pseudo = sparse.csr_matrix(self.counts[active[0]].shape, dtype=np.float64)
            length = np.zeros(n_documents, dtype=np.float64)
            for field in active:
                pseudo = pseudo + field_weights[field] * self.counts[field]
                length = length + field_weights[field] * self.lengths[field]
            average = float(length.mean()) or 1.0
            denominator = k1 * (1 - b + b * length / average)
        else:
            pseudo = sparse.csr_matrix(self.counts[active[0]].shape, dtype=np.float64)
            for field in active:
                field_length = self.lengths[field]
                average = float(field_length.mean()) or 1.0
                normalizer = 1 - b + b * field_length / average
                scale = np.zeros(n_documents, dtype=np.float64)
                present = field_length > 0
                scale[present] = field_weights[field] / normalizer[present]
                pseudo = pseudo + sparse.diags(scale) @ self.counts[field]
            denominator = np.full(n_documents, k1, dtype=np.float64)
        pseudo = pseudo.tocsr()
        pseudo.sum_duplicates()
        pseudo.eliminate_zeros()
        pseudo.sort_indices()
        document_frequency = np.bincount(pseudo.indices, minlength=len(self.vocabulary))
        idf = np.log1p((n_documents - document_frequency + 0.5) / (document_frequency + 0.5))
        row_denominator = np.repeat(denominator, np.diff(pseudo.indptr))
        pseudo.data = idf[pseudo.indices] * pseudo.data * (k1 + 1) / (pseudo.data + row_denominator)
        return pseudo.transpose().tocsr()


def query_matrix(instances, vocabulary, mode):
    if mode not in QUERY_MODES:
        raise ValueError("Unknown query mode")
    rows, columns, values = [], [], []
    for row, instance in enumerate(instances):
        if mode == "raw":
            counts = Counter(tokenize(combine_reviews(instance)))
        elif mode == "binary":
            counts = dict.fromkeys(tokenize(combine_reviews(instance)), 1)
        else:
            combine_reviews(instance)
            counts = Counter()
            for review in instance["reviews"]:
                counts.update(dict.fromkeys(tokenize(review["text"]), 1))
        for term, count in counts.items():
            column = vocabulary.get(term)
            if column is not None:
                rows.append(row)
                columns.append(column)
                values.append(count)
    return _matrix(rows, columns, values, (len(instances), len(vocabulary)))


def _top_rows(scores, tie_rank, top_k):
    n_items = scores.shape[1]
    result = np.empty((scores.shape[0], top_k), dtype=np.int32)
    for offset, row_scores in enumerate(scores):
        threshold = np.partition(row_scores, n_items - top_k)[n_items - top_k]
        above = np.flatnonzero(row_scores > threshold)
        tied = np.flatnonzero(row_scores == threshold)
        tied = tied[np.argsort(tie_rank[tied], kind="stable")[: top_k - len(above)]]
        selected = np.concatenate((above, tied))
        result[offset] = selected[np.lexsort((tie_rank[selected], -row_scores[selected]))]
    return result


def rank_queries(queries, weights, tie_rank, gold_positions=None, top_k=0, batch_size=512):
    n_queries = queries.shape[0]
    if weights.shape[0] != queries.shape[1] or weights.shape[1] != len(tie_rank):
        raise ValueError("Query, weight and catalog dimensions do not match")
    if top_k and not 1 <= top_k <= len(tie_rank):
        raise ValueError("top_k must be between one and the catalog size")
    ranks = None if gold_positions is None else np.empty(n_queries, dtype=np.int64)
    tops = np.empty((n_queries, top_k), dtype=np.int32) if top_k else None
    for start in range(0, n_queries, batch_size):
        scores = (queries[start : start + batch_size] @ weights).toarray()
        if gold_positions is not None:
            gold = np.asarray(gold_positions[start : start + batch_size])
            gold_scores = scores[np.arange(len(gold)), gold]
            higher = (scores > gold_scores[:, None]).sum(axis=1)
            tied = ((scores == gold_scores[:, None]) & (tie_rank[None, :] < tie_rank[gold][:, None])).sum(axis=1)
            ranks[start : start + len(gold)] = higher + tied + 1
        if top_k:
            tops[start : start + scores.shape[0]] = _top_rows(scores, tie_rank, top_k)
    return ranks, tops


def rank_metrics(ranks, cutoffs=(1, 5, 10, 20, 50, 100, 200, 1000)):
    ranks = np.asarray(ranks)
    if ranks.ndim != 1 or not len(ranks) or (ranks < 1).any():
        raise ValueError("Ranks must be a nonempty vector of positive integers")
    result = {"n_queries": int(len(ranks))}
    for cutoff in cutoffs:
        hits = int((ranks <= cutoff).sum())
        result[f"hits_at_{cutoff}"] = hits
        result[f"recall_at_{cutoff}"] = hits / len(ranks)
    result["mrr_at_10"] = float(np.where(ranks <= 10, 1.0 / ranks, 0.0).mean())
    result["median_rank"] = float(np.median(ranks))
    return result
