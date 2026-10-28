import hashlib
import json
import math
import os
import tempfile
from collections import Counter
from collections.abc import Sequence
from numbers import Integral, Real
from pathlib import Path

import numpy as np
from scipy import sparse

from .text import TOKENIZER_VERSION, tokenize


class BM25Index:
    def __init__(self, k1: float = 1.2, b: float = 0.75):
        if isinstance(k1, bool) or not isinstance(k1, Real) or not math.isfinite(k1) or k1 < 0:
            raise ValueError("k1 must be finite and nonnegative")
        if isinstance(b, bool) or not isinstance(b, Real) or not math.isfinite(b) or not 0 <= b <= 1:
            raise ValueError("b must be finite and between zero and one")
        self.k1 = float(k1)
        self.b = float(b)
        self.vocabulary: dict[str, int] = {}
        self.item_ids: list[str] = []
        self.weights = None
        self._tie_rank = None

    def fit(self, documents: Sequence[str], item_ids: Sequence[str]):
        if isinstance(documents, (str, bytes)) or isinstance(item_ids, (str, bytes)):
            raise TypeError("Documents and IDs must be sequences")
        if len(documents) != len(item_ids) or len(documents) == 0:
            raise ValueError("Documents and IDs must have equal nonzero length")
        ids = list(item_ids)
        if any(not isinstance(item_id, str) or not item_id for item_id in ids):
            raise ValueError("Product IDs must be nonempty strings")
        if len(set(ids)) != len(ids):
            raise ValueError("Product IDs must be unique")
        vocabulary = {}
        rows, columns, values = [], [], []
        lengths = np.empty(len(documents), dtype=np.float64)
        for row, document in enumerate(documents):
            counts = Counter(tokenize(document))
            lengths[row] = sum(counts.values())
            for term, count in counts.items():
                column = vocabulary.setdefault(term, len(vocabulary))
                rows.append(row)
                columns.append(column)
                values.append(count)
        counts = sparse.csr_matrix(
            (np.asarray(values, dtype=np.float64), (rows, columns)),
            shape=(len(documents), len(vocabulary)),
            dtype=np.float64,
        )
        document_frequency = np.bincount(counts.indices, minlength=len(vocabulary))
        idf = np.log1p((len(documents) - document_frequency + 0.5) / (document_frequency + 0.5))
        average_length = float(lengths.mean()) or 1.0
        normalization = self.k1 * (1 - self.b + self.b * lengths / average_length)
        row_normalization = np.repeat(normalization, np.diff(counts.indptr))
        counts.data = idf[counts.indices] * counts.data * (self.k1 + 1) / (counts.data + row_normalization)
        self.vocabulary = vocabulary
        self.item_ids = ids
        self.weights = counts.transpose().tocsr()
        self._prepare_ties()
        return self

    def _prepare_ties(self):
        order = np.argsort(np.asarray(self.item_ids), kind="stable")
        self._tie_rank = np.empty(len(order), dtype=np.int64)
        self._tie_rank[order] = np.arange(len(order))

    def _require_fitted(self):
        if self.weights is None:
            raise RuntimeError("Fit or load the index before using it")

    def search(self, queries: Sequence[str], top_k: int = 10, batch_size: int = 64):
        self._require_fitted()
        if isinstance(queries, (str, bytes)):
            raise TypeError("Queries must be a sequence of strings")
        if isinstance(top_k, bool) or not isinstance(top_k, Integral) or not 1 <= top_k <= len(self.item_ids):
            raise ValueError("top_k must be between one and the catalog size")
        if isinstance(batch_size, bool) or not isinstance(batch_size, Integral) or batch_size < 1:
            raise ValueError("batch_size must be a positive integer")
        indices = np.empty((len(queries), top_k), dtype=np.int64)
        scores = np.empty((len(queries), top_k), dtype=np.float64)
        for start in range(0, len(queries), batch_size):
            batch = queries[start : start + batch_size]
            rows, columns, values = [], [], []
            for row, query in enumerate(batch):
                for term, count in Counter(tokenize(query)).items():
                    column = self.vocabulary.get(term)
                    if column is not None:
                        rows.append(row)
                        columns.append(column)
                        values.append(count)
            query_matrix = sparse.csr_matrix(
                (np.asarray(values, dtype=np.float64), (rows, columns)),
                shape=(len(batch), len(self.vocabulary)),
                dtype=np.float64,
            )
            batch_scores = (query_matrix @ self.weights).toarray()
            for offset, row_scores in enumerate(batch_scores):
                threshold = np.partition(row_scores, len(self.item_ids) - top_k)[len(self.item_ids) - top_k]
                above = np.flatnonzero(row_scores > threshold)
                tied = np.flatnonzero(row_scores == threshold)
                needed = top_k - len(above)
                tied = tied[np.argsort(self._tie_rank[tied], kind="stable")[:needed]]
                selected = np.concatenate((above, tied))
                selected = selected[np.lexsort((self._tie_rank[selected], -row_scores[selected]))]
                indices[start + offset] = selected
                scores[start + offset] = row_scores[selected]
        return indices, scores

    def save(self, path: Path):
        self._require_fitted()
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.exists() and (not path.is_dir() or any(path.iterdir())):
            raise FileExistsError("Index destination must be absent or empty")
        with tempfile.TemporaryDirectory(prefix=".bm25-", dir=path.parent) as temporary:
            temporary_path = Path(temporary)
            matrix_path = temporary_path / "weights.npz"
            sparse.save_npz(matrix_path, self.weights, compressed=True)
            metadata = {
                "format_version": 1,
                "tokenizer_version": TOKENIZER_VERSION,
                "k1": self.k1,
                "b": self.b,
                "item_ids": self.item_ids,
                "vocabulary": list(self.vocabulary),
                "shape": list(self.weights.shape),
                "weights_sha256": hashlib.sha256(matrix_path.read_bytes()).hexdigest(),
            }
            (temporary_path / "metadata.json").write_text(
                json.dumps(metadata, ensure_ascii=False, sort_keys=True, indent=2) + "\n",
                encoding="utf-8",
            )
            if path.exists():
                path.rmdir()
            os.replace(temporary_path, path)

    @classmethod
    def load(cls, path: Path):
        path = Path(path)
        metadata = json.loads((path / "metadata.json").read_text(encoding="utf-8"))
        if not isinstance(metadata, dict) or metadata.get("format_version") != 1:
            raise ValueError("Unsupported index metadata")
        if metadata.get("tokenizer_version") != TOKENIZER_VERSION:
            raise ValueError("Index tokenizer version does not match")
        index = cls(metadata.get("k1"), metadata.get("b"))
        ids = metadata.get("item_ids")
        vocabulary = metadata.get("vocabulary")
        if not isinstance(ids, list) or not ids or any(not isinstance(x, str) or not x for x in ids):
            raise ValueError("Invalid index product IDs")
        if len(set(ids)) != len(ids):
            raise ValueError("Index product IDs must be unique")
        if not isinstance(vocabulary, list) or any(not isinstance(x, str) or not x for x in vocabulary):
            raise ValueError("Invalid index vocabulary")
        if len(set(vocabulary)) != len(vocabulary):
            raise ValueError("Index vocabulary must be unique")
        expected_shape = (len(vocabulary), len(ids))
        if metadata.get("shape") != list(expected_shape):
            raise ValueError("Index metadata dimensions do not match")
        matrix_path = path / "weights.npz"
        if hashlib.sha256(matrix_path.read_bytes()).hexdigest() != metadata.get("weights_sha256"):
            raise ValueError("Index weights checksum does not match")
        weights = sparse.load_npz(matrix_path)
        if not sparse.isspmatrix_csr(weights) or weights.shape != expected_shape:
            raise ValueError("Index matrix dimensions or format do not match")
        if weights.dtype != np.float64 or not np.isfinite(weights.data).all() or (weights.data < 0).any():
            raise ValueError("Index weights must be finite nonnegative float64 values")
        if not weights.has_canonical_format:
            raise ValueError("Index matrix must use canonical sparse storage")
        index.item_ids = ids
        index.vocabulary = {term: position for position, term in enumerate(vocabulary)}
        index.weights = weights
        index._prepare_ties()
        return index
