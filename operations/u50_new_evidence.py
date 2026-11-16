import argparse
from pathlib import Path
import time

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from reviewmatch.artifacts import read_json, write_json
from reviewmatch.ce_fusion import bi_encoder_extras, ordered_ranks
from reviewmatch.data import sha256_file
from reviewmatch.dense_fusion import dense_cosines, dev_folds, load_dense, pool_ranks
from reviewmatch.field_bm25 import _top_rows
from reviewmatch.lexical_rerank import labels_for, predict, rank_summary
from reviewmatch.metrics import evaluate_retrieval
from reviewmatch.predictions import read_predictions, write_predictions
from reviewmatch.preparation import load_frozen
from reviewmatch.text import combine_reviews, tokenize
from u50_score_upgrade import bind_inputs, compare, fit_folds, load_split, make_features


CHAR_FEATURES = ("title_char_cosine", "title_char_coverage", "title_char_best_review", "title_char_rank")
NEIGHBOR_FEATURES = ("review_neighbor_cosine", "review_neighbor_rank")


def normalize(matrix):
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    return np.divide(matrix, norms, out=np.zeros_like(matrix), where=norms > 0)


class CharTitle:
    def __init__(self, catalog, config):
        self.encoder = TfidfVectorizer(analyzer="char_wb", ngram_range=(config["ngram_min"], config["ngram_max"]),
                                      min_df=config["min_df"], dtype=np.float32, lowercase=False, sublinear_tf=True)
        self.documents = self.encoder.fit_transform([" ".join(tokenize(row["title"] or "")) for row in catalog]).tocsr()
        self.length = np.asarray(self.documents.sum(axis=1)).ravel()

    def features(self, rows, candidates):
        n, width = candidates.shape
        features = np.empty((n, width, len(CHAR_FEATURES)), dtype=np.float32)
        for start in range(0, n, 64):
            sl = slice(start, min(n, start + 64))
            local = candidates[sl]
            review_text = [[" ".join(tokenize(review["text"])) for review in row["reviews"]] for row in rows[sl]]
            all_text = [" ".join(group) for group in review_text]
            packed = self.encoder.transform(all_text + [text for group in review_text for text in group]).tocsr()
            docs = self.documents[local.ravel()].tocoo()
            query_row = docs.row // width
            def dots(index):
                values = np.asarray(packed[index, docs.col]).ravel()
                score = np.bincount(docs.row, weights=values * docs.data, minlength=local.size).reshape(local.shape)
                return score, values
            cosine, values = dots(query_row)
            weight = np.bincount(docs.row, weights=(values > 0) * docs.data, minlength=local.size).reshape(local.shape)
            lengths = self.length[local]
            coverage = np.divide(weight, lengths, out=np.zeros_like(weight), where=lengths > 0)
            best_review = np.maximum.reduce([dots(len(local) + query_row * 5 + j)[0] for j in range(5)])
            features[sl] = np.stack((cosine, coverage, best_review, pool_ranks(cosine)), axis=2)
            if start == 0 or start % 2048 == 0 or sl.stop == n:
                print(f"Character evidence: {sl.stop}/{n} queries", flush=True)
        return features


class ReviewNeighbors:
    def __init__(self, bound, train, plan, prior):
        folder = Path(plan["frozen_run"])
        query_folder = folder / "features/balanced128/queries"
        manifest = read_json(query_folder / "manifest.json")
        token_manifest = read_json(prior["token_manifest"])
        if (not manifest["complete"] or read_json(folder / "session.json")["binding"]["tokens"] != token_manifest["cache_identity"]
                or sha256_file(query_folder / "mean.npy") != manifest["artifact_sha256"]["mean.npy"]):
            raise ValueError("Frozen query embeddings differ from the verified token run")
        self.query_vectors = np.load(query_folder / "mean.npy", mmap_mode="r", allow_pickle=False)
        if len(self.query_vectors) != len(token_manifest["query_ids"]):
            raise ValueError("Frozen embeddings do not cover the token row order")
        self.query_rows = bound["token_query_rows"]
        self.catalog, _, record = load_dense(bound["fusion"]["plan"], bound["item_ids"], {})
        if record["feature_sha256"] != bound["fusion"]["dense"]["feature_sha256"]:
            raise ValueError("Fine-tuned catalog embeddings differ")
        self.encoder = TfidfVectorizer(analyzer=tokenize, min_df=2, sublinear_tf=True, dtype=np.float32)
        self.train_tfidf = self.encoder.fit_transform([combine_reviews(row) for row in train]).T.tocsr()
        raw = self.query_vectors[[self.query_rows[row["query_id"]] for row in train]]
        self.center = raw.mean(axis=0)
        self.train_vectors = normalize(raw - self.center)
        item_row = {item: i for i, item in enumerate(bound["item_ids"])}
        self.train_products = self.catalog[[item_row[row["item_id"]] for row in train]]
        self.plan = plan

    def features(self, rows, candidates):
        text = self.encoder.transform([combine_reviews(row) for row in rows])
        dense = normalize(self.query_vectors[[self.query_rows[row["query_id"]] for row in rows]] - self.center)
        profiles = np.empty_like(dense)
        tie = np.arange(self.train_vectors.shape[0])
        for start in range(0, len(rows), 128):
            sl = slice(start, start + 128)
            mixed = (text[sl] @ self.train_tfidf).toarray() + self.plan["weight_centered_bert"] * (dense[sl] @ self.train_vectors.T)
            neighbors = _top_rows(mixed, tie, self.plan["count"])
            relevance = np.take_along_axis(mixed, neighbors, axis=1)
            weights = np.exp((relevance - relevance[:, :1]) / self.plan["temperature"])
            profiles[sl] = normalize(np.einsum("qn,qnd->qd", weights, self.train_products[neighbors]))
        score = dense_cosines(profiles, self.catalog, candidates)
        return np.stack([score, pool_ranks(score)], axis=2).astype(np.float32), profiles


def trial_features(trial, base, names, char, neighbor):
    blocks = [base]
    if trial in ("U50_char", "U50_char_neighbors"):
        blocks.append(char)
        names += CHAR_FEATURES
    if trial in ("U50_neighbors", "U50_char_neighbors"):
        blocks.append(neighbor)
        names += NEIGHBOR_FEATURES
    return np.concatenate(blocks, axis=2), names


def run(args):
    import lightgbm

    started = time.perf_counter()
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=False)
    plan = read_json(args.plan)
    write_json(output / "plan.json", plan)
    write_json(output / "status.json", {"state": "running"})
    try:
        prior = read_json(plan["reference"])
        data, _, train, dev = load_frozen(args.data_dir, args.baseline)
        bound = bind_inputs(prior, data)
        signals = load_split(bound, "dev", dev)
        candidates, base, names = make_features("U50_stack", signals, prior)
        id_to_row = {item: i for i, item in enumerate(bound["item_ids"])}
        gold = np.asarray([id_to_row[row["item_id"]] for row in dev])
        labels = labels_for(candidates, gold)
        ref = Path(prior["reference_run"])
        if sha256_file(ref / "dev_ranks.npz") != read_json(ref / "summary.json")["artifact_sha256"]["dev_ranks.npz"]:
            raise ValueError("U50 reference rank digest differs")
        with np.load(ref / "dev_ranks.npz", allow_pickle=False) as previous:
            ref_ranks, fold_of = previous["U50_stack"], previous["fold_of"]
            folds = bound["reference"]["dev_folds"]
            if previous["query_ids"].tolist() != signals["query_ids"] or not np.array_equal(fold_of, dev_folds(len(dev), folds["k"], folds["seed"])):
                raise ValueError("Evaluation folds or query order differ")
        method = next(m for m in bound["reference"]["methods"] if m["id"] == "U50_stack")
        write_json(output / "inputs.json", {"data": data.manifest(), "split_sha256": sha256_file(Path(args.baseline) / "split.json"),
                   "plan_sha256": sha256_file(args.plan), "source_sha256": sha256_file(__file__),
                   "base_operation_sha256": sha256_file(Path(__file__).with_name("u50_score_upgrade.py")), "dev_ce_sha256": signals["score_sha256"],
                   "ce_checkpoint": bound["checkpoint"]})
        title_scorer = CharTitle(data.catalog, plan["char"])
        char = title_scorer.features(dev, candidates)
        neighbor_scorer = ReviewNeighbors(bound, train, plan["neighbors"], prior)
        neighbor, profiles = neighbor_scorer.features(dev, candidates)
        retrieved = bi_encoder_extras(profiles, neighbor_scorer.catalog, candidates, plan["neighbors"]["retrieval_probe"])
        add_gold = (retrieved == gold[:, None]).any(axis=1)
        known_200 = np.concatenate([signals["base"], signals["extras"]], axis=1)
        new_gold = add_gold & ~(known_200 == gold[:, None]).any(axis=1)
        probe = {"extra_gold_outside_U50": int(add_gold.sum()), "extra_gold_outside_scored_200": int(new_gold.sum())}
        print(f"Neighbor retrieval coverage: {probe}", flush=True)
        results, ranks_by_trial, models, dev_scores = {}, {}, {}, {}
        for trial in plan["trials"]:
            features, feature_names = trial_features(trial, base, names, char, neighbor)
            scores, model = fit_folds(method, features, labels, fold_of, feature_names)
            ranks, _ = ordered_ranks(scores, candidates, gold, candidates.shape[1] + 1)
            pairing = compare(ranks, ref_ranks, plan["selection"], plan["selection"]["family_trials"])
            record = {**rank_summary(ranks, candidates.shape[1]), "paired": pairing, "passes": pairing["familywise_ci"][0] > 0}
            results[trial], ranks_by_trial[trial], models[trial], dev_scores[trial] = record, ranks, model, scores
            print(f"{trial}: {record['hits_at_10']}/{len(dev)}, pass {record['passes']}", flush=True)
        accepted = [trial for trial in plan["trials"] if results[trial]["passes"]]
        selected = min(accepted, key=lambda trial: (-results[trial]["hits_at_10"], -results[trial]["mrr_at_10"], plan["trials"].index(trial))) if accepted else None
        np.savez(output / "dev_ranks.npz", query_ids=np.asarray(signals["query_ids"]), fold_of=fold_of, U50_stack=ref_ranks, **ranks_by_trial)
        summary = {"selected_candidate": selected, "dev": results, "retrieval_probe": probe, "test_exported": False}
        write_json(output / "summary.json", summary)
        if selected is not None:
            ordered = np.take_along_axis(candidates, np.argsort(-dev_scores[selected], axis=1, kind="stable"), axis=1)[:, :10]
            dev_csv = output / "validation_predictions.csv"
            write_predictions(dev_csv, signals["query_ids"], [[bound["item_ids"][i] for i in row] for row in ordered], bound["item_ids"])
            _, _, predictions = read_predictions(dev_csv)
            metrics = evaluate_retrieval(predictions, [row["item_id"] for row in dev])
            if metrics["hits_at_10"] != results[selected]["hits_at_10"]:
                raise ValueError("Validation CSV scores differ")
            test_signals = load_split(bound, "test", data.test)
            test_candidates, test_base, test_names = make_features("U50_stack", test_signals, prior)
            test_char = title_scorer.features(data.test, test_candidates) if "char" in selected else None
            test_neighbor = neighbor_scorer.features(data.test, test_candidates)[0] if "neighbors" in selected else None
            features, _ = trial_features(selected, test_base, test_names, test_char, test_neighbor)
            scores = np.mean([predict(model, features) for model in models[selected]], axis=0)
            order = np.argsort(-scores, axis=1, kind="stable")[:, :10]
            ranked = np.take_along_axis(test_candidates, order, axis=1)
            summary["test_format"] = write_predictions(output / "test_predictions.csv", test_signals["query_ids"],
                                                       [[bound["item_ids"][i] for i in row] for row in ranked], bound["item_ids"])
            summary["test_csv_sha256"] = sha256_file(output / "test_predictions.csv")
            summary["test_exported"] = True
            for fold, model in enumerate(models[selected]):
                model.save_model(str(output / f"ranker_fold_{fold}.txt"), num_iteration=model.best_iteration)
            np.savez(output / "test_scores.npz", candidates=test_candidates.astype(np.int32), scores=scores)
        summary["seconds"] = round(time.perf_counter() - started, 1)
        write_json(output / "summary.json", summary)
        write_json(output / "status.json", {"state": "complete"})
        print(f"Selected candidate: {selected}; elapsed {summary['seconds']}s", flush=True)
    except Exception as error:
        write_json(output / "status.json", {"state": "failed", "error_type": type(error).__name__})
        raise


def main():
    parser = argparse.ArgumentParser()
    for name in ("data-dir", "baseline", "plan", "output"):
        parser.add_argument("--" + name, required=True)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
