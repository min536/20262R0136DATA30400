def evaluate_retrieval(predicted_ids, gold_ids):
    if len(predicted_ids) != len(gold_ids) or not len(gold_ids):
        raise ValueError("Predictions and gold labels must have matching nonzero lengths")
    hits = {1: 0, 5: 0, 10: 0}
    reciprocal_rank = 0.0
    for predictions, gold in zip(predicted_ids, gold_ids):
        if not predictions or len(predictions) != len(set(predictions)):
            raise ValueError("Each prediction row must contain unique candidate IDs")
        if gold in predictions[:10]:
            rank = list(predictions[:10]).index(gold) + 1
            reciprocal_rank += 1.0 / rank
            for cutoff in hits:
                hits[cutoff] += int(rank <= cutoff)
    n = len(gold_ids)
    return {
        "n_queries": n,
        "hits_at_10": hits[10],
        "recall_at_1": hits[1] / n,
        "recall_at_5": hits[5] / n,
        "recall_at_10": hits[10] / n,
        "mrr_at_10": reciprocal_rank / n,
    }
