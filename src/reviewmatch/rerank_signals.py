"""Course-method signals for the Stage 5 v2 reranker.

Sparse TF-IDF cosine, dense static LSA (truncated SVD), a ridge projection between the review and
product LSA spaces, and category classifiers over the 4-level taxonomy. Every supervised signal is
produced out-of-fold for training-partition queries and their gold products.
"""

import numpy as np

from .field_bm25 import _top_rows
from .text import tokenize


CATEGORY_FEATURES = (
    "cat_leaf_agree", "cat_leaf_ratio_to_max", "cat_l3_agree", "cat_l2_agree", "cat_l1_agree", "cat_query_confidence", "cat_item_confidence",
)
SEMANTIC_FEATURES = ("tfidf_cosine", "tfidf_ratio_to_max", "lsa_cosine", "lsa_ratio_to_max", "proj_cosine", "proj_ratio_to_max")


def l2_rows(matrix):
    from sklearn.preprocessing import normalize

    return normalize(matrix, norm="l2", axis=1, copy=True)


def sublinear(counts):
    result = counts.astype(np.float64, copy=True).tocsr()
    result.data = 1.0 + np.log(result.data)
    return result


def ratio_to_max(values):
    top = values.max(axis=1, keepdims=True)
    return np.divide(values, top, out=np.zeros_like(values), where=top > 0)


class TextSpace:
    """Vocabulary, TF-IDF and LSA fitted on catalog documents plus training-partition review groups."""

    def __init__(self, item_documents, query_documents, text, lsa):
        from sklearn.decomposition import TruncatedSVD
        from sklearn.feature_extraction.text import CountVectorizer, TfidfTransformer

        if not text["sublinear_tf"]:
            raise ValueError("Only sublinear term frequency is implemented")
        self.vectorizer = CountVectorizer(analyzer=tokenize, min_df=text["min_df"], dtype=np.float64)
        counts = self.vectorizer.fit_transform(list(item_documents) + list(query_documents)).tocsr()
        n_items = len(item_documents)
        self.item_counts = counts[:n_items]
        self.fit_query_counts = counts[n_items:]
        self.tfidf = TfidfTransformer(sublinear_tf=True).fit(counts)
        weighted = self.tfidf.transform(counts)
        self.svd = TruncatedSVD(n_components=lsa["components"], n_iter=lsa["n_iter"], random_state=lsa["seed"]).fit(weighted)
        self.item_tfidf = weighted[:n_items].tocsr()
        self.item_tfidf_t = self.item_tfidf.transpose().tocsr()
        self.item_lsa = l2_rows(self.svd.transform(self.item_tfidf)).astype(np.float32)
        self.explained_variance = float(self.svd.explained_variance_ratio_.sum())

    @property
    def vocabulary_size(self):
        return len(self.vectorizer.vocabulary_)

    def counts(self, documents):
        return self.vectorizer.transform(documents).tocsr()

    def query_tf(self, counts):
        """Lecture convention: the query keeps sublinear tf only; IDF lives on the document side."""
        return l2_rows(sublinear(counts))

    def lsa(self, counts):
        return l2_rows(self.svd.transform(self.tfidf.transform(counts))).astype(np.float32)


def ridge_map(source, target, alpha):
    source = np.asarray(source, dtype=np.float64)
    gram = source.T @ source + alpha * np.eye(source.shape[1])
    return np.linalg.solve(gram, source.T @ np.asarray(target, dtype=np.float64))


def project(queries, mapping):
    return l2_rows(np.asarray(queries, dtype=np.float64) @ mapping).astype(np.float32)


def out_of_fold_projection(query_lsa, gold_lsa, folds, alpha):
    result = np.empty(query_lsa.shape, dtype=np.float32)
    for fit, held in folds:
        result[held] = project(query_lsa[held], ridge_map(query_lsa[fit], gold_lsa[fit], alpha))
    return result


def rank_dense(queries, items, tie_rank, gold_positions=None, top_k=0, batch_size=1024):
    """Full-catalog ranks for dense scores with the same tie rule as field_bm25.rank_queries."""
    ranks = None if gold_positions is None else np.empty(len(queries), dtype=np.int64)
    tops = np.empty((len(queries), top_k), dtype=np.int32) if top_k else None
    for start in range(0, len(queries), batch_size):
        scores = np.asarray(queries[start : start + batch_size], dtype=np.float32) @ items.T
        if gold_positions is not None:
            gold = np.asarray(gold_positions[start : start + batch_size])
            gold_scores = scores[np.arange(len(gold)), gold]
            higher = (scores > gold_scores[:, None]).sum(axis=1)
            tied = ((scores == gold_scores[:, None]) & (tie_rank[None, :] < tie_rank[gold][:, None])).sum(axis=1)
            ranks[start : start + len(gold)] = higher + tied + 1
        if top_k:
            tops[start : start + len(scores)] = _top_rows(scores, tie_rank, top_k)
    return ranks, tops


def candidate_dot(query_vectors, item_vectors, candidates, batch_size=256):
    result = np.empty(candidates.shape, dtype=np.float64)
    for start in range(0, len(candidates), batch_size):
        block = candidates[start : start + batch_size]
        result[start : start + batch_size] = np.einsum("qd,qcd->qc", query_vectors[start : start + batch_size], item_vectors[block])
    return result


def level_maps(taxonomy):
    paths = [path.split(" > ") for path in taxonomy]
    if any(len(path) != 4 for path in paths):
        raise ValueError("The category taxonomy must have exactly four levels")
    maps = {}
    for level in (1, 2, 3):
        keys = sorted({tuple(path[:level]) for path in paths})
        index = {key: position for position, key in enumerate(keys)}
        matrix = np.zeros((len(paths), len(keys)), dtype=np.float32)
        for row, path in enumerate(paths):
            matrix[row, index[tuple(path[:level])]] = 1.0
        maps[level] = matrix
    return maps


def taxonomy_order(probabilities, classes, taxonomy):
    """Reorder classifier columns (sorted class labels) into taxonomy order; absent classes get zero."""
    column = {label: position for position, label in enumerate(classes)}
    if set(column) - set(taxonomy):
        raise ValueError("Classifier produced labels outside the taxonomy")
    result = np.zeros((probabilities.shape[0], len(taxonomy)), dtype=np.float32)
    for position, path in enumerate(taxonomy):
        if path in column:
            result[:, position] = probabilities[:, column[path]]
    return result


def category_pipeline(alpha, category):
    from sklearn.feature_extraction.text import TfidfTransformer
    from sklearn.linear_model import SGDClassifier
    from sklearn.pipeline import make_pipeline

    return make_pipeline(
        TfidfTransformer(sublinear_tf=True),
        SGDClassifier(loss="log_loss", alpha=alpha, max_iter=category["epochs"], tol=None, random_state=category["seed"], n_jobs=category["n_jobs"]),
    )


def select_category_model(counts, labels, folds, category, taxonomy):
    """Choose alpha by out-of-fold leaf log loss; return OOF probabilities and the refit full model."""
    from sklearn.base import clone
    from sklearn.metrics import log_loss
    from sklearn.model_selection import cross_val_predict

    labels = np.asarray(labels)
    classes = np.unique(labels)
    trials = []
    for alpha in category["alphas"]:
        oof = cross_val_predict(category_pipeline(alpha, category), counts, labels, cv=folds, method="predict_proba")
        trials.append({"alpha": alpha, "oof": oof, "log_loss": float(log_loss(labels, oof, labels=classes)),
                       "accuracy": float((classes[oof.argmax(axis=1)] == labels).mean())})
    chosen = sorted(range(len(trials)), key=lambda i: (trials[i]["log_loss"], -trials[i]["accuracy"], i))[0]
    model = clone(category_pipeline(trials[chosen]["alpha"], category)).fit(counts, labels)
    oof = taxonomy_order(trials[chosen]["oof"], classes, taxonomy)
    record = {"selected_alpha": trials[chosen]["alpha"], "trials": [{key: value for key, value in trial.items() if key != "oof"} for trial in trials]}
    return model, oof, record


def predict_categories(model, counts, taxonomy):
    return taxonomy_order(model.predict_proba(counts), model.classes_, taxonomy)


def level_accuracy(probabilities, labels, taxonomy, maps):
    index = {path: position for position, path in enumerate(taxonomy)}
    truth = np.asarray([index[label] for label in labels])
    result = {"leaf": float((probabilities.argmax(axis=1) == truth).mean())}
    for level in (1, 2, 3):
        result[f"level_{level}"] = float(((probabilities @ maps[level]).argmax(axis=1) == maps[level][truth].argmax(axis=1)).mean())
    return result


def category_features(query_probabilities, item_probabilities, candidates, maps, batch_size=128):
    columns = {name: np.empty(candidates.shape, dtype=np.float64) for name in CATEGORY_FEATURES}
    query_levels = {level: query_probabilities @ maps[level] for level in maps}
    item_levels = {level: item_probabilities @ maps[level] for level in maps}
    for start in range(0, len(candidates), batch_size):
        stop = start + batch_size
        block = candidates[start:stop]
        columns["cat_leaf_agree"][start:stop] = np.einsum("qk,qck->qc", query_probabilities[start:stop], item_probabilities[block])
        for level in (1, 2, 3):
            columns[f"cat_l{level}_agree"][start:stop] = np.einsum("qk,qck->qc", query_levels[level][start:stop], item_levels[level][block])
    columns["cat_leaf_ratio_to_max"] = ratio_to_max(columns["cat_leaf_agree"])
    columns["cat_query_confidence"] = np.broadcast_to(query_probabilities.max(axis=1)[:, None], candidates.shape).astype(np.float64)
    columns["cat_item_confidence"] = item_probabilities.max(axis=1)[candidates].astype(np.float64)
    return columns


def semantic_features(query_tf, query_lsa, query_projection, space, candidates, gather):
    columns = {"tfidf_cosine": gather(query_tf, space.item_tfidf_t, candidates)}
    columns["lsa_cosine"] = candidate_dot(query_lsa, space.item_lsa, candidates)
    columns["proj_cosine"] = candidate_dot(query_projection, space.item_lsa, candidates)
    for name in ("tfidf", "lsa", "proj"):
        columns[f"{name}_ratio_to_max"] = ratio_to_max(columns[f"{name}_cosine"])
    return columns
