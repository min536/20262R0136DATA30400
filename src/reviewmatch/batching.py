import numpy as np


def length_batches(lengths, token_budget=8192, max_batch_size=128, pad_multiple=8):
    if min(token_budget, max_batch_size, pad_multiple) < 1:
        raise ValueError("Batch limits must be positive")
    lengths = np.asarray(lengths, dtype=np.int64)
    if np.any(lengths < 1):
        raise ValueError("Encoded lengths must be positive")
    order = np.argsort(lengths, kind="stable")
    batch = []
    padded = 0
    for index in order:
        size = int(lengths[index])
        size = ((size + pad_multiple - 1) // pad_multiple) * pad_multiple
        if size > token_budget:
            raise ValueError("A single sequence exceeds the token budget")
        if batch and (len(batch) >= max_batch_size or max(padded, size) * (len(batch) + 1) > token_budget):
            yield np.asarray(batch, dtype=np.int64)
            batch = []
            padded = 0
        batch.append(int(index))
        padded = max(padded, size)
    if batch:
        yield np.asarray(batch, dtype=np.int64)


def balanced_quotas(reviews, max_length):
    """Tokens each of the five reviews gets when max_length - 6 positions are dealt out one at a time, review by review."""
    if len(reviews) != 5 or max_length < 11:
        raise ValueError("Five reviews and at least eleven positions are required")
    budget = max_length - 6
    quotas = [0] * 5
    while budget and any(quotas[i] < len(reviews[i]) for i in range(5)):
        for i in range(5):
            if budget and quotas[i] < len(reviews[i]):
                quotas[i] += 1
                budget -= 1
    return quotas


def next_window_reviews(reviews, max_length):
    """What is left of each review after the balanced window of max_length took its share (the input of the next window)."""
    return [list(tokens[quota:]) for tokens, quota in zip(reviews, balanced_quotas(reviews, max_length))]


def review_window_tokens(reviews, max_length, cls_id, sep_id, window=1):
    """Window 1 is the balanced5 packing; window w packs, the same way, what windows 1..w-1 left of each review.
    A query whose reviews all fit earlier windows gets [CLS] and five [SEP] (an empty window)."""
    if window < 1:
        raise ValueError("Windows are numbered from 1")
    for _ in range(window - 1):
        reviews = next_window_reviews(reviews, max_length)
    return balanced_review_tokens(reviews, max_length, cls_id, sep_id)


def balanced_review_tokens(reviews, max_length, cls_id, sep_id):
    quotas = balanced_quotas(reviews, max_length)
    result = [cls_id]
    for tokens, quota in zip(reviews, quotas):
        result.extend(tokens[:quota])
        result.append(sep_id)
    return result


def pack_reviews(reviews, max_length, cls_id, sep_id, mode="balanced5"):
    if mode == "balanced5":
        return balanced_review_tokens(reviews, max_length, cls_id, sep_id)
    if mode != "concat_head":
        raise ValueError("Unsupported review packing mode")
    body = []
    for tokens in reviews:
        body.extend(tokens)
        body.append(sep_id)
    return [cls_id] + body[:max_length - 2] + [sep_id]


def block_topk(queries, catalog, k=100, query_batch=128, catalog_batch=4096):
    if queries.ndim != 2 or catalog.ndim != 2 or queries.shape[1] != catalog.shape[1]:
        raise ValueError("Embedding dimensions do not match")
    if not 1 <= k <= len(catalog) or min(query_batch, catalog_batch) < 1:
        raise ValueError("Invalid retrieval batch limits")
    if not np.isfinite(queries).all() or not np.isfinite(catalog).all():
        raise ValueError("Embeddings contain nonfinite values")
    result = np.empty((len(queries), k), dtype=np.int32)
    for start in range(0, len(queries), query_batch):
        query = np.asarray(queries[start:start + query_batch], dtype=np.float32)
        best_ids = np.empty((len(query), 0), dtype=np.int32)
        best_scores = np.empty((len(query), 0), dtype=np.float32)
        for offset in range(0, len(catalog), catalog_batch):
            scores = query @ np.asarray(catalog[offset:offset + catalog_batch], dtype=np.float32).T
            ids = np.broadcast_to(np.arange(offset, offset + scores.shape[1], dtype=np.int32), scores.shape)
            scores = np.concatenate((best_scores, scores), axis=1)
            ids = np.concatenate((best_ids, ids), axis=1)
            keep = min(k, scores.shape[1])
            order = np.lexsort((ids, -scores), axis=1)[:, :keep]
            best_scores = np.take_along_axis(scores, order, axis=1)
            best_ids = np.take_along_axis(ids, order, axis=1)
        result[start:start + len(query)] = best_ids
    return result


def reciprocal_rank_fusion(first, second, weight=0.5, constant=60, k=10):
    if first.shape[0] != second.shape[0] or not 0 <= weight <= 1 or constant <= 0:
        raise ValueError("Invalid rank fusion arguments")
    result = []
    for a, b in zip(first, second):
        scores = {}
        for values, w in ((a, weight), (b, 1 - weight)):
            if len(set(map(int, values))) != len(values):
                raise ValueError("Duplicate candidates in rank list")
            for rank, item in enumerate(values, 1):
                scores[int(item)] = scores.get(int(item), 0) + w / (constant + rank)
        if len(scores) < k:
            raise ValueError("Not enough fusion candidates")
        result.append(sorted(scores, key=lambda item: (-scores[item], item))[:k])
    return np.asarray(result, dtype=np.int32)
