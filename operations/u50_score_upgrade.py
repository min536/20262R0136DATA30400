import argparse
from pathlib import Path
import time

import lightgbm
import numpy as np

from reviewmatch.artifacts import environment_snapshot, read_json, source_fingerprint, write_json
from reviewmatch.ce_fusion import STACK_FEATURES, load_ce_scores, ordered_ranks, pool_lookup, score_run_identity, top_candidates, union_features, verified_preparation
from reviewmatch.data import sha256_file
from reviewmatch.dense_fusion import dense_cosines, dev_folds, load_dense, pool_ranks, zlinear_scores
from reviewmatch.field_bm25 import FieldCounts
from reviewmatch.lexical_rerank import FEATURES, ItemSide, build_features, gather, labels_for, predict, rank_summary, train_ranker
from reviewmatch.lexical_trials import paired_bootstrap
from reviewmatch.metrics import evaluate_retrieval
from reviewmatch.predictions import read_predictions, validate_prediction_file, write_predictions
from reviewmatch.preparation import load_frozen
from reviewmatch.rerank_signals import CATEGORY_FEATURES, SEMANTIC_FEATURES, TextSpace, category_features, category_pipeline, level_maps, predict_categories, project, ridge_map, select_category_model, semantic_features
from reviewmatch.signal_rerank import stack, stratified_folds
from reviewmatch.text import combine_metadata, combine_reviews


def bind_inputs(plan, dataset):
    reference = read_json(plan["reference_plan"])
    inputs = reference["inputs"]
    tokens = read_json(plan["token_manifest"])
    item_ids = [row["item_id"] for row in dataset.catalog]
    query_ids = [row["query_id"] for row in dataset.train + dataset.test]
    if tokens["dataset"] != dataset.manifest() or tokens["catalog_ids"] != item_ids or tokens["query_ids"] != query_ids:
        raise ValueError("Token manifest does not match the release order")
    token_identity = tokens["cache_identity"]
    base = Path(inputs["prepared"])
    extras = Path(inputs["extra_candidates"]["prepared"])
    base_manifest, extra_manifest = verified_preparation(base), verified_preparation(extras)
    if (base_manifest["data"] != dataset.manifest() or base_manifest["token_cache_identity"] != token_identity
            or extra_manifest["sources"]["base_preparation_manifest_sha256"] != sha256_file(base / "preparation_manifest.json")):
        raise ValueError("Prepared candidate sets do not belong together")
    ce_folder = Path(inputs["ce_results"])
    identity, checkpoint = score_run_identity(ce_folder, base_manifest, token_identity)
    parts = []
    expected = 0
    for part in inputs["extra_candidates"]["scores"]:
        first, stop = part["columns"]
        part_identity, part_checkpoint = score_run_identity(part["path"], extra_manifest, token_identity, part["columns"])
        if first != expected or stop <= first or part_checkpoint != checkpoint:
            raise ValueError("Extra scores do not use the expected columns and checkpoint")
        parts.append((Path(part["path"]), part_identity, stop - first))
        expected = stop
    if expected != extra_manifest["candidate_depth"] or expected != plan["screen"]["score_depth"]:
        raise ValueError("Extra score depth does not match the experiment")
    fusion = Path(inputs["fusion_run"])
    fusion_inputs = read_json(fusion / "inputs.json")
    weight = read_json(fusion / "summary.json")["selected_test_parameter"]["dense_weight"]
    stage5 = Path(fusion_inputs["plan"]["inputs"]["rerank_run"])
    if sha256_file(stage5 / "candidate_scores.npz") != fusion_inputs["candidate_scores_sha256"]:
        raise ValueError("Stage 5 score digest changed")
    return {"reference": reference, "base": base, "extras": extras, "base_ce": (ce_folder, identity),
            "parts": parts, "fusion": fusion_inputs, "weight": weight, "stage5": stage5,
            "checkpoint": checkpoint, "item_ids": item_ids, "token_query_rows": {qid: i for i, qid in enumerate(query_ids)}}


def load_split(bound, split, rows):
    qids = [row["query_id"] for row in rows]
    name = "validation" if split == "dev" else "test"
    base = np.load(bound["base"] / f"{split}_candidate_rows.npy", allow_pickle=False).astype(np.int64)
    extras = np.load(bound["extras"] / f"{split}_candidate_rows.npy", allow_pickle=False).astype(np.int64)
    expected = [bound["token_query_rows"][qid] for qid in qids]
    for prep in (bound["base"], bound["extras"]):
        if not np.array_equal(np.load(prep / f"{split}_query_rows.npy", allow_pickle=False), expected):
            raise ValueError("Prepared query order differs")
    if (np.diff(np.sort(np.concatenate([base, extras], axis=1), axis=1), axis=1) <= 0).any():
        raise ValueError("Candidate IDs repeat inside a query")
    folder, identity = bound["base_ce"]
    base_scores, base_manifest = load_ce_scores(folder, split, base.shape, identity)
    extra_parts = [load_ce_scores(folder, split, (len(rows), width), identity) for folder, identity, width in bound["parts"]]
    extra_scores = np.concatenate([scores for scores, _ in extra_parts], axis=1)
    if not np.isfinite(base_scores).all() or not np.isfinite(extra_scores).all():
        raise ValueError("Every candidate must have a finite CE score")
    catalog_vectors, query_vectors, record = load_dense(bound["fusion"]["plan"], bound["item_ids"], {split: qids})
    if record["feature_sha256"] != bound["fusion"]["dense"]["feature_sha256"]:
        raise ValueError("Dense score provenance differs")
    vectors = query_vectors[split]
    with np.load(bound["stage5"] / "candidate_scores.npz", allow_pickle=False) as saved:
        if saved[f"{name}_query_ids"].tolist() != qids or saved["item_ids"].tolist() != bound["item_ids"]:
            raise ValueError("Stage 5 candidate row order differs")
        pool, pool_scores = saved[f"{name}_candidates"].astype(np.int64), saved[f"{name}_scores"].astype(np.float64)
    pool_dense = dense_cosines(vectors, catalog_vectors, pool)
    rebuilt, _, _ = top_candidates(pool_scores, pool_dense, pool, bound["weight"], base.shape[1])
    if not np.array_equal(rebuilt, base):
        raise ValueError("Stage 5 order does not reproduce scored CE candidates")
    return {"base": base, "extras": extras, "ce": base_scores, "extra_ce": extra_scores,
            "pool": pool, "pool_scores": pool_scores, "pool_position": pool_ranks(zlinear_scores(pool_scores, pool_dense, bound["weight"])),
            "dense_base": dense_cosines(vectors, catalog_vectors, base), "dense_extras": dense_cosines(vectors, catalog_vectors, extras),
            "query_ids": qids, "score_sha256": [base_manifest["scores_sha256"], *[m["scores_sha256"] for _, m in extra_parts]]}


def build_candidates(signals, screen, screened=False):
    width = screen["total_extras"]
    keep = np.broadcast_to(np.arange(width), (len(signals["base"]), width))
    if screened:
        preserve = screen["preserve"]
        order = np.argsort(-signals["extra_ce"][:, preserve:], axis=1, kind="stable")[:, :width - preserve]
        keep = np.concatenate([keep[:, :preserve], order + preserve], axis=1)
    def join(base, extras):
        return np.concatenate([base, np.take_along_axis(extras, keep, axis=1)], axis=1)
    candidates = join(signals["base"], signals["extras"])
    ce = join(signals["ce"], signals["extra_ce"])
    dense = join(signals["dense_base"], signals["dense_extras"])
    rr = pool_lookup(signals["pool"], signals["pool_scores"], candidates)
    position = pool_lookup(signals["pool"], signals["pool_position"], candidates)
    return candidates, ce, rr, dense, position


def scale_against_pool(values, depth):
    top = values[:, :depth].max(axis=1, keepdims=True)
    return np.divide(values, top, out=np.zeros_like(values), where=top > 0)


class Stage5Scorer:
    def __init__(self, dataset, train, bound):
        folder = bound["stage5"]
        inputs, summary, selection = [read_json(folder / name) for name in ("inputs.json", "summary.json", "selection.json")]
        if inputs["data"] != dataset.manifest() or sha256_file(folder / "ranker.txt") != summary["artifact_sha256"]["ranker.txt"]:
            raise ValueError("Stage 5 scorer differs from the verified run")
        self.plan = inputs["plan"]
        self.ranker = lightgbm.Booster(model_file=str(folder / "ranker.txt"))
        self.names = FEATURES + CATEGORY_FEATURES + SEMANTIC_FEATURES
        if self.ranker.feature_name() != list(self.names):
            raise ValueError("Saved Stage 5 model has different features")
        self.items = ItemSide(FieldCounts(dataset.catalog), self.plan["lexical_setting"])
        self.space = TextSpace([combine_metadata(row) for row in dataset.catalog], [combine_reviews(row) for row in train], self.plan["text"], self.plan["lsa"])
        if self.space.vocabulary_size != selection["text_space"]["vocabulary_size"]:
            raise ValueError("Stage 5 text vocabulary differs")
        print("Stage 5 vocabulary and text space rebuilt", flush=True)
        item_row = {item: i for i, item in enumerate(bound["item_ids"])}
        gold_train = np.asarray([item_row[row["item_id"]] for row in train])
        labels = [row["category_path"] for row in train]
        self.taxonomy = dataset.taxonomy
        self.maps = level_maps(self.taxonomy)
        category = self.plan["category"]
        query_alpha = selection["category"]["query_side"]["selected_alpha"]
        item_alpha = selection["category"]["item_side"]["selected_alpha"]
        self.query_model = category_pipeline(query_alpha, category).fit(self.space.fit_query_counts, labels)
        folds = stratified_folds(labels, self.plan["folds"])
        item_model, item_oof, _ = select_category_model(self.space.item_counts[gold_train], labels, folds, {**category, "alphas": [item_alpha]}, self.taxonomy)
        self.item_probabilities = predict_categories(item_model, self.space.item_counts, self.taxonomy)
        self.item_probabilities[gold_train] = item_oof
        train_lsa = self.space.lsa(self.space.fit_query_counts)
        self.mapping = ridge_map(train_lsa, self.space.item_lsa[gold_train], selection["projection"]["selected_alpha"])
        print("Stage 5 classifiers and projection rebuilt", flush=True)

    def score(self, rows, signals, width, evidence_names):
        pool = signals["pool"]
        depth = pool.shape[1]
        extras = signals["extras"][:, :width]
        query_counts = self.space.counts([combine_reviews(row) for row in rows])
        query_lsa = self.space.lsa(query_counts)
        projected = project(query_lsa, self.mapping)
        query_tf = self.space.query_tf(query_counts)
        query_prob = predict_categories(self.query_model, query_counts, self.taxonomy)
        extra_scores = np.empty(extras.shape, dtype=np.float64)
        output_features = np.empty((len(rows), signals["base"].shape[1] + width, len(evidence_names)), dtype=np.float32)
        indices = [self.names.index(name) for name in evidence_names]
        max_difference = 0.0
        for start in range(0, len(rows), 512):
            sl = slice(start, start + 512)
            context = np.concatenate([pool[sl], extras[sl]], axis=1)
            lexical = build_features(rows[sl], context, self.items, self.items.counts.vocabulary)
            stage1_positions = np.broadcast_to(np.arange(1, depth + 1), pool[sl].shape)
            extra_positions = pool_lookup(pool[sl], stage1_positions, extras[sl])
            lexical[:, depth:, FEATURES.index("s1_rank")] = np.where(np.isnan(extra_positions), depth + 1, extra_positions)
            category = category_features(query_prob[sl], self.item_probabilities, context, self.maps)
            semantic = semantic_features(query_tf[sl], query_lsa[sl], projected[sl], self.space, context, gather)
            category["cat_leaf_ratio_to_max"] = scale_against_pool(category["cat_leaf_agree"], depth)
            for name in ("tfidf", "lsa", "proj"):
                semantic[f"{name}_ratio_to_max"] = scale_against_pool(semantic[f"{name}_cosine"], depth)
            features = np.concatenate([lexical, stack(category, semantic, names=CATEGORY_FEATURES + SEMANTIC_FEATURES)], axis=2)
            new_scores = predict(self.ranker, features)
            error = float(np.abs(new_scores[:, :depth] - signals["pool_scores"][sl]).max())
            max_difference = max(max_difference, error)
            extra_scores[sl] = new_scores[:, depth:]
            columns = pool_lookup(pool[sl], np.broadcast_to(np.arange(depth), pool[sl].shape), signals["base"][sl]).astype(np.int64)
            base_features = np.take_along_axis(features[:, :depth], columns[:, :, None], axis=1)
            output_features[sl] = np.concatenate([base_features[:, :, indices], features[:, depth:, indices]], axis=1)
            if start == 0 or start + 512 >= len(rows) or start % 4096 == 0:
                print(f"Stage 5 pair features: {min(start + 512, len(rows))}/{len(rows)} queries, max reference deviation {max_difference:.6g}", flush=True)
        return extra_scores, output_features, max_difference


def make_features(method, signals, plan, extended=None):
    candidates, ce, rr, dense, position = build_candidates(signals, plan["screen"], screened=method == "U50_screen_extra")
    if method == "U50_stage5_fill":
        missing = ~np.isfinite(rr[:, signals["base"].shape[1]:])
        rr[:, signals["base"].shape[1]:][missing] = extended[0][missing]
    features = union_features(ce, rr, dense, position)
    names = STACK_FEATURES
    if method == "U50_pair_evidence":
        features = np.concatenate([features, extended[1]], axis=2)
        names += tuple(plan["pair_evidence"])
    return candidates, features, names


def fit_folds(method, features, labels, fold_of, names):
    scores, models = np.empty(labels.shape, dtype=np.float64), []
    for fold in np.unique(fold_of):
        fit = np.flatnonzero(fold_of != fold)
        held = fold_of == fold
        shuffled = np.random.default_rng(method["ranker"]["seed"] + int(fold)).permutation(fit)
        count = int(round(method["early_stopping_fraction"] * len(fit)))
        stop, train = np.sort(shuffled[:count]), np.sort(shuffled[count:])
        model = train_ranker(lightgbm, method["configuration"], method["ranker"], features[train], labels[train], features[stop], labels[stop], feature_names=names)
        scores[held] = predict(model, features[held])
        models.append(model)
    return scores, models


def compare(ranks, reference, settings, trials):
    new, old = ranks <= 10, reference <= 10
    record = paired_bootstrap(new, old, settings["resamples"], settings["seed"])
    counts = np.array([record["wins"], record["losses"], len(ranks) - record["wins"] - record["losses"]])
    boot = np.random.default_rng(settings["seed"]).multinomial(len(ranks), counts / len(ranks), size=settings["resamples"])
    alpha = settings["family_alpha"] / (2 * trials)
    record["familywise_ci"] = [float(value) for value in np.quantile((boot[:, 0] - boot[:, 1]) / len(ranks), [alpha, 1 - alpha])]
    return record


def run(args):
    started = time.perf_counter()
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=False)
    plan = read_json(args.plan)
    write_json(output / "plan.json", plan)
    write_json(output / "status.json", {"state": "running"})
    try:
        dataset, _, train, dev = load_frozen(args.data_dir, args.baseline)
        bound = bind_inputs(plan, dataset)
        signals = load_split(bound, "dev", dev)
        item_ids = bound["item_ids"]
        positions = {item: i for i, item in enumerate(item_ids)}
        gold = np.asarray([positions[row["item_id"]] for row in dev])
        method = next(m for m in bound["reference"]["methods"] if m["id"] == "U50_stack")
        folds = bound["reference"]["dev_folds"]
        fold_of = dev_folds(len(dev), folds["k"], folds["seed"])
        ref = Path(plan["reference_run"])
        old_summary = read_json(ref / "summary.json")
        if sha256_file(ref / "dev_ranks.npz") != old_summary["artifact_sha256"]["dev_ranks.npz"]:
            raise ValueError("Reference DEV ranks changed")
        with np.load(ref / "dev_ranks.npz", allow_pickle=False) as previous:
            if previous["query_ids"].tolist() != signals["query_ids"] or not np.array_equal(previous["fold_of"], fold_of):
                raise ValueError("Reference folds or query order differ")
            reference = previous["U50_stack"]
        write_json(output / "inputs.json", {"data": dataset.manifest(), "split_sha256": sha256_file(Path(args.baseline) / "split.json"),
                   "environment": {**environment_snapshot(), "lightgbm": lightgbm.__version__}, "source": source_fingerprint(),
                   "operation_sha256": sha256_file(__file__), "plan_sha256": sha256_file(args.plan), "reference_summary_sha256": sha256_file(ref / "summary.json"),
                   "dev_ce_sha256": signals["score_sha256"], "ce_checkpoint": bound["checkpoint"]})
        results, all_ranks, models = {}, {}, {}
        trials = [trial["id"] for trial in plan["trials"]]
        def evaluate(trial, extended=None):
            candidates, features, names = make_features(trial, signals, plan, extended)
            labels = labels_for(candidates, gold)
            scores, fitted = fit_folds(method, features, labels, fold_of, names)
            ranks, _ = ordered_ranks(scores, candidates, gold, candidates.shape[1] + 1)
            record = rank_summary(ranks, candidates.shape[1])
            record["candidate_coverage"] = int(labels.any(axis=1).sum())
            record["fold_hits"] = [int((ranks[fold_of == f] <= 10).sum()) for f in np.unique(fold_of)]
            record["best_iterations"] = [int(model.best_iteration) for model in fitted]
            if trial == "U50_stack":
                if not np.array_equal(ranks, reference):
                    raise ValueError("U50 DEV ranks must reproduce exactly")
            else:
                record["paired"] = compare(ranks, reference, plan["selection"], len(trials))
                record["passes"] = record["paired"]["familywise_ci"][0] > 0
            results[trial], all_ranks[trial], models[trial] = record, ranks, fitted
            print(f"{trial}: {record['hits_at_10']}/{len(dev)}, coverage {record['candidate_coverage']}/{len(dev)}, pass {record.get('passes')}", flush=True)
        evaluate("U50_stack")
        evaluate("U50_screen_extra")
        scorer = Stage5Scorer(dataset, train, bound)
        extended = scorer.score(dev, signals, plan["screen"]["total_extras"], plan["pair_evidence"])
        if extended[2] > 1e-8:
            raise ValueError("Stage 5 scores do not reproduce the archived candidate scores")
        evaluate("U50_stage5_fill", extended)
        evaluate("U50_pair_evidence", extended)
        eligible = [trial for trial in trials if results[trial]["passes"]]
        selected = min(eligible, key=lambda trial: (-results[trial]["hits_at_10"], -results[trial]["mrr_at_10"], trials.index(trial))) if eligible else None
        np.savez(output / "dev_ranks.npz", query_ids=np.asarray(signals["query_ids"]), fold_of=fold_of, **all_ranks)
        summary = {"selected_candidate": selected, "stage5_reference_score_max_difference": extended[2], "dev": results,
                   "scope": "Reused DEV, matched candidates for score fill and pair evidence, fixed 150 candidates after screening",
                   "test_exported": False, "elapsed_seconds": round(time.perf_counter() - started, 1)}
        write_json(output / "summary.json", summary)
        if selected is not None:
            test = load_split(bound, "test", dataset.test)
            test_extended = None if selected == "U50_screen_extra" else scorer.score(dataset.test, test, plan["screen"]["total_extras"], plan["pair_evidence"])
            if test_extended is not None and test_extended[2] > 1e-8:
                raise ValueError("Stage 5 test score parity failed")
            candidates, features, names = make_features(selected, test, plan, test_extended)
            scores = np.mean([predict(model, features) for model in models[selected]], axis=0)
            order = np.argsort(-scores, axis=1, kind="stable")[:, :10]
            ranked = np.take_along_axis(candidates, order, axis=1)
            csv = output / "test_predictions.csv"
            write_predictions(csv, test["query_ids"], [[item_ids[index] for index in row] for row in ranked], item_ids)
            summary["test_exported"] = True
            summary["test_csv_sha256"] = sha256_file(csv)
            summary["test_format"] = validate_prediction_file(csv, test["query_ids"], item_ids)
            summary["test_ce_sha256"] = test["score_sha256"]
            for index, model in enumerate(models[selected]):
                model.save_model(str(output / f"ranker_fold_{index}.txt"), num_iteration=model.best_iteration)
            np.savez(output / "test_scores.npz", candidates=candidates.astype(np.int32), scores=scores)
        summary["elapsed_seconds"] = round(time.perf_counter() - started, 1)
        write_json(output / "summary.json", summary)
        write_json(output / "status.json", {"state": "complete"})
        print(f"Selected candidate: {selected}; elapsed {summary['elapsed_seconds']}s", flush=True)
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
