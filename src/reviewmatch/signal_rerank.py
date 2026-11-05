"""Stage 5 v2: LambdaMART over Stage 1 candidates with lexical, category and semantic signals."""

import argparse
from pathlib import Path
import time

import numpy as np

from .artifacts import environment_snapshot, read_json, seed_everything, source_fingerprint, write_json
from .data import sha256_file
from .field_bm25 import FIELDS, FieldCounts, rank_metrics, rank_queries, validate_setting
from .lexical_rerank import FEATURES, ItemSide, build_features, gather, gold_rank_buckets, labels_for, predict, rank_summary, ranks_of, rerank, train_ranker
from .lexical_trials import error_slices, paired_bootstrap, setting_id
from .metrics import evaluate_retrieval
from .predictions import read_predictions, write_predictions
from .preparation import load_frozen
from .rerank_signals import (
    CATEGORY_FEATURES, SEMANTIC_FEATURES, TextSpace, category_features, level_accuracy, level_maps, out_of_fold_projection, predict_categories,
    project, rank_dense, ridge_map, select_category_model, semantic_features,
)
from .text import combine_metadata, combine_reviews


PLAN_KEYS = {
    "schema_version", "stage", "question", "hypotheses", "candidates", "lexical_setting", "folds", "text", "tfidf_cosine", "lsa", "projection",
    "category", "feature_sets", "inner_split", "ranker", "trials", "selection", "dev_evaluation", "diagnostics", "bootstrap",
}
FEATURE_GROUPS = {"lexical": FEATURES, "category": CATEGORY_FEATURES, "semantic": SEMANTIC_FEATURES}
ALL_FEATURES = FEATURES + CATEGORY_FEATURES + SEMANTIC_FEATURES
OBJECTIVES = {"lambdarank", "binary", "rank_xendcg"}
OPTIONAL_KEYS = {"candidate_pools"}
DEFAULT_POOL = {"id": "s1_200", "projection_fill": 0}


def load_plan(path):
    plan = read_json(path)
    if not isinstance(plan, dict) or not PLAN_KEYS <= set(plan) or set(plan) - PLAN_KEYS - OPTIONAL_KEYS or plan["schema_version"] != 1:
        raise ValueError("Unsupported stage 5 v2 plan")
    pools = candidate_pools(plan)
    pool_ids = [pool["id"] for pool in pools]
    if len(pool_ids) != len(set(pool_ids)) or any(not isinstance(pool["projection_fill"], int) or pool["projection_fill"] < 0 for pool in pools):
        raise ValueError("Candidate pools need unique IDs and a nonnegative integer projection fill")
    validate_setting(plan["lexical_setting"])
    if plan["selection"]["metric"] != "hits_at_10" or plan["selection"]["ties"] != ["hits_at_100", "trial_order"]:
        raise ValueError("Selection rule differs from the implemented rule")
    if tuple(plan["feature_sets"]["category"]) != CATEGORY_FEATURES or tuple(plan["feature_sets"]["semantic"]) != SEMANTIC_FEATURES:
        raise ValueError("Planned feature names differ from the implemented features")
    ids = [trial["id"] for trial in plan["trials"]]
    if len(ids) != len(set(ids)) or not ids:
        raise ValueError("Trial IDs must be unique")
    for trial in plan["trials"]:
        if trial["objective"] not in OBJECTIVES or trial["configuration"] not in plan["ranker"]["configurations"]:
            raise ValueError(f"Unsupported trial {trial['id']}")
        if not trial["features"] or set(trial["features"]) - set(FEATURE_GROUPS):
            raise ValueError(f"Unknown feature group in {trial['id']}")
        if trial_pool(plan, trial) not in pool_ids:
            raise ValueError(f"Unknown candidate pool in {trial['id']}")
    return plan


def candidate_pools(plan):
    return plan.get("candidate_pools", [DEFAULT_POOL])


def trial_pool(plan, trial):
    return trial.get("pool", candidate_pools(plan)[0]["id"])


def pool_candidates(base, extra, fill):
    """Stage 1 candidates in their order, then the first `fill` projection candidates not already present."""
    if fill == 0:
        return base
    result = np.empty((len(base), base.shape[1] + fill), dtype=np.int64)
    for row in range(len(base)):
        present = set(base[row].tolist())
        added = [candidate for candidate in extra[row].tolist() if candidate not in present][:fill]
        if len(added) < fill:
            raise ValueError("The projection list is too short to fill the candidate pool")
        result[row, : base.shape[1]] = base[row]
        result[row, base.shape[1] :] = added
    return result


def cap_stage1_rank(features, depth):
    """Candidates added after the Stage 1 list are marked as rank depth + 1 (outside the Stage 1 list)."""
    features[:, depth:, FEATURES.index("s1_rank")] = depth + 1
    return features


def trial_features(trial):
    names = [name for group in trial["features"] for name in FEATURE_GROUPS[group]]
    return names, np.asarray([ALL_FEATURES.index(name) for name in names])


def stratified_folds(labels, folds):
    from sklearn.model_selection import StratifiedKFold

    splitter = StratifiedKFold(n_splits=folds["k"], shuffle=True, random_state=folds["seed"])
    return [(fit, held) for fit, held in splitter.split(np.zeros(len(labels)), labels)]


def stack(*column_sets, names):
    merged = {}
    for columns in column_sets:
        merged.update(columns)
    return np.stack([merged[name] for name in names], axis=2).astype(np.float32)


def run(args):
    import lightgbm
    import sklearn

    started = time.perf_counter()
    plan = load_plan(args.plan)
    dataset, split, training, validation = load_frozen(args.data_dir, args.baseline)
    stage1 = Path(plan["candidates"]["stage1_run"])
    reference = Path(plan["candidates"]["reference_rerank_run"])
    if read_json(stage1 / "summary.json")["selected"] != setting_id(plan["lexical_setting"]):
        raise ValueError("Stage 1 run does not match the planned lexical setting")
    depth = plan["candidates"]["depth"]
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "status.json", {"state": "running"})
    try:
        write_json(output / "inputs.json", {
            "plan": plan, "plan_sha256": sha256_file(args.plan), "data": dataset.manifest(), "split_sha256": sha256_file(Path(args.baseline) / "split.json"),
            "stage1_candidates_sha256": {name: sha256_file(stage1 / f"candidates_top200_{name}.npy") for name in ("train", "validation", "test")},
            "reference_rerank_summary_sha256": sha256_file(reference / "summary.json"),
            "source": source_fingerprint(), "environment": {**environment_snapshot(), "lightgbm": lightgbm.__version__, "scikit_learn": sklearn.__version__},
            "seeding": seed_everything(42),
        })
        counts = FieldCounts(dataset.catalog)
        positions = {item_id: index for index, item_id in enumerate(counts.item_ids)}
        catalog_by_id = {item["item_id"]: item for item in dataset.catalog}
        items = ItemSide(counts, plan["lexical_setting"])
        sets = {"train": training, "validation": validation, "test": dataset.test}
        stage1_candidates = {}
        for name, instances in sets.items():
            if read_json(stage1 / f"candidates_{name}_query_ids.json") != [row["query_id"] for row in instances]:
                raise ValueError(f"Stage 1 {name} candidate order differs from the frozen split")
            stage1_candidates[name] = np.load(stage1 / f"candidates_top200_{name}.npy", allow_pickle=False)[:, :depth].astype(np.int64)
        gold = {name: np.asarray([positions[row["item_id"]] for row in sets[name]]) for name in ("train", "validation")}
        taxonomy = dataset.taxonomy
        maps = level_maps(taxonomy)
        train_labels = [row["category_path"] for row in training]
        folds = stratified_folds(train_labels, plan["folds"])
        write_json(output / "folds.json", {"query_ids_by_fold": [[training[i]["query_id"] for i in held] for _, held in folds]})

        begin = time.perf_counter()
        item_documents = [combine_metadata(catalog_by_id[item_id]) for item_id in counts.item_ids]
        space = TextSpace(item_documents, [combine_reviews(row) for row in training], plan["text"], plan["lsa"])
        query_counts = {"train": space.fit_query_counts, **{name: space.counts([combine_reviews(row) for row in sets[name]]) for name in ("validation", "test")}}
        text_record = {"vocabulary_size": space.vocabulary_size, "lsa_explained_variance": space.explained_variance, "seconds": round(time.perf_counter() - begin, 1)}
        print(f"Text space: vocabulary {space.vocabulary_size}, LSA variance {space.explained_variance:.3f}", flush=True)

        begin = time.perf_counter()
        query_model, query_oof, query_record = select_category_model(query_counts["train"], train_labels, folds, plan["category"], taxonomy)
        query_probabilities = {"train": query_oof, **{name: predict_categories(query_model, query_counts[name], taxonomy) for name in ("validation", "test")}}
        item_model, item_oof, item_record = select_category_model(space.item_counts[gold["train"]], train_labels, folds, plan["category"], taxonomy)
        item_probabilities = predict_categories(item_model, space.item_counts, taxonomy)
        item_probabilities[gold["train"]] = item_oof
        validation_labels = [row["category_path"] for row in validation]
        category_record = {
            "query_side": {**query_record, "oof_accuracy": level_accuracy(query_oof, train_labels, taxonomy, maps),
                           "dev_accuracy": level_accuracy(query_probabilities["validation"], validation_labels, taxonomy, maps)},
            "item_side": {**item_record, "oof_accuracy": level_accuracy(item_oof, train_labels, taxonomy, maps),
                          "dev_gold_accuracy": level_accuracy(item_probabilities[gold["validation"]], validation_labels, taxonomy, maps)},
            "seconds": round(time.perf_counter() - begin, 1),
        }
        del query_model, item_model
        print(f"Category: query OOF leaf acc {category_record['query_side']['oof_accuracy']['leaf']:.3f}, item OOF leaf acc {category_record['item_side']['oof_accuracy']['leaf']:.3f}", flush=True)

        begin = time.perf_counter()
        query_lsa = {name: space.lsa(query_counts[name]) for name in sets}
        gold_lsa = space.item_lsa[gold["train"]]
        projection_trials = []
        for alpha in plan["projection"]["alphas"]:
            oof = out_of_fold_projection(query_lsa["train"], gold_lsa, folds, alpha)
            ranks, _ = rank_dense(oof, space.item_lsa, counts.tie_rank, gold["train"])
            projection_trials.append({"alpha": alpha, "oof": oof, "metrics": rank_metrics(ranks)})
        chosen = sorted(range(len(projection_trials)), key=lambda i: (-projection_trials[i]["metrics"]["hits_at_10"], -projection_trials[i]["metrics"]["hits_at_100"], i))[0]
        alpha = projection_trials[chosen]["alpha"]
        mapping = ridge_map(query_lsa["train"], gold_lsa, alpha)
        query_projection = {"train": projection_trials[chosen]["oof"], **{name: project(query_lsa[name], mapping) for name in ("validation", "test")}}
        projection_record = {"selected_alpha": alpha, "trials": [{"alpha": t["alpha"], "oof_full_catalog": t["metrics"]} for t in projection_trials],
                             "seconds": round(time.perf_counter() - begin, 1)}
        del projection_trials
        print(f"Projection alpha {alpha}: OOF hits@10 {projection_record['trials'][chosen]['oof_full_catalog']['hits_at_10']}", flush=True)

        pools = candidate_pools(plan)
        max_fill = max(pool["projection_fill"] for pool in pools)
        projection_top = {}
        if max_fill:
            for name in sets:
                _, projection_top[name] = rank_dense(query_projection[name], space.item_lsa, counts.tie_rank, top_k=depth + max_fill)
        candidates, features, labels, pool_records = {}, {}, {}, {}
        for pool in pools:
            pool_id, fill = pool["id"], pool["projection_fill"]
            candidates[pool_id], features[pool_id] = {}, {}
            for name, instances in sets.items():
                pooled = pool_candidates(stage1_candidates[name], projection_top.get(name), fill)
                lexical = cap_stage1_rank(build_features(instances, pooled, items, counts.vocabulary), depth)
                category_columns = category_features(query_probabilities[name], item_probabilities, pooled, maps)
                semantic_columns = semantic_features(space.query_tf(query_counts[name]), query_lsa[name], query_projection[name], space, pooled, gather)
                extra = stack(category_columns, semantic_columns, names=CATEGORY_FEATURES + SEMANTIC_FEATURES)
                candidates[pool_id][name] = pooled
                features[pool_id][name] = np.concatenate((lexical, extra), axis=2)
                del lexical, extra, category_columns, semantic_columns
                print(f"Pool {pool_id} features {name}: {features[pool_id][name].shape}", flush=True)
            labels[pool_id] = {name: labels_for(candidates[pool_id][name], gold[name]) for name in gold}
            pool_records[pool_id] = {"size": int(candidates[pool_id]["validation"].shape[1]), "projection_fill": fill,
                                     "train_recall": float(labels[pool_id]["train"].max(axis=1).mean()),
                                     "dev_recall": float(labels[pool_id]["validation"].max(axis=1).mean())}

        rng = np.random.default_rng(plan["inner_split"]["seed"])
        order = rng.permutation(len(training))
        holdout = np.sort(order[: plan["inner_split"]["holdout_queries"]])
        fit = np.sort(order[plan["inner_split"]["holdout_queries"] :])
        write_json(output / "inner_split.json", {"fit_query_ids": [training[i]["query_id"] for i in fit], "holdout_query_ids": [training[i]["query_id"] for i in holdout]})

        trials, models = [], {}
        for trial in plan["trials"]:
            names, columns = trial_features(trial)
            pool_id = trial_pool(plan, trial)
            size = pool_records[pool_id]["size"]
            pool_features, pool_labels, pool_candidates_train = features[pool_id]["train"], labels[pool_id]["train"], candidates[pool_id]["train"]
            ranker = {**plan["ranker"], "objective": trial["objective"]}
            config = {"id": trial["configuration"], **plan["ranker"]["configurations"][trial["configuration"]]}
            begin = time.perf_counter()
            model = train_ranker(lightgbm, config, ranker, pool_features[fit][:, :, columns], pool_labels[fit],
                                 pool_features[holdout][:, :, columns], pool_labels[holdout], feature_names=names)
            ordered = rerank(predict(model, pool_features[holdout][:, :, columns]), pool_candidates_train[holdout])
            metrics = rank_summary(ranks_of(ordered, gold["train"][holdout], size + 1), size)
            importance = dict(zip(names, (float(v) for v in model.feature_importance(importance_type="gain", iteration=model.best_iteration))))
            models[trial["id"]] = (model, columns, pool_id)
            trials.append({"id": trial["id"], "role": trial["role"], "features": trial["features"], "objective": trial["objective"], "configuration": trial["configuration"],
                           "pool": pool_id, "best_iteration": int(model.best_iteration), "inner_holdout": metrics, "gain_importance": importance,
                           "seconds": round(time.perf_counter() - begin, 1)})
            print(f"Trial {trial['id']}: inner hits@10={metrics['hits_at_10']}/{len(holdout)} rounds={model.best_iteration}", flush=True)
        stage1_inner = rank_summary(ranks_of(stage1_candidates["train"][holdout], gold["train"][holdout], depth + 1), depth)
        chosen = sorted(range(len(trials)), key=lambda i: (-trials[i]["inner_holdout"]["hits_at_10"], -trials[i]["inner_holdout"]["hits_at_100"], i))[0]
        selected = trials[chosen]["id"]
        model, columns, selected_pool = models[selected]
        model.save_model(str(output / "ranker.txt"), num_iteration=model.best_iteration)
        write_json(output / "selection.json", {"rule": plan["selection"], "selected": selected, "trials": trials, "stage1_order_inner_holdout": stage1_inner,
                                               "text_space": text_record, "category": category_record, "projection": projection_record, "candidate_pools": pool_records})
        print(f"Selected {selected}", flush=True)

        stage1_ranks = ranks_of(stage1_candidates["validation"], gold["validation"], depth + 1)
        dev_ranks, dev_ordered, dev_sizes = {}, {}, {}
        for trial_id, (trial_model, trial_columns, pool_id) in models.items():
            dev_sizes[trial_id] = pool_records[pool_id]["size"]
            dev_ordered[trial_id] = rerank(predict(trial_model, features[pool_id]["validation"][:, :, trial_columns]), candidates[pool_id]["validation"])
            dev_ranks[trial_id] = ranks_of(dev_ordered[trial_id], gold["validation"], dev_sizes[trial_id] + 1)
        reference_summary = read_json(reference / "summary.json")
        reference_dev = reference_summary["dev"]["reranked"]["hits_at_10"] if "dev" in reference_summary else reference_summary["dev_selected"]["hits_at_10"]
        anchor = {"trial": plan["trials"][0]["id"], "dev_hits_at_10": int((dev_ranks[plan["trials"][0]["id"]] <= 10).sum()), "reference_run": reference.name, "reference_dev_hits_at_10": reference_dev}
        anchor["matches_reference"] = anchor["dev_hits_at_10"] == reference_dev
        selected_ranks = dev_ranks[selected]
        dev = {
            "stage1_order": rank_summary(stage1_ranks, depth),
            "trials": {trial_id: rank_summary(ranks, dev_sizes[trial_id]) for trial_id, ranks in dev_ranks.items()},
            "selected": selected,
        }
        if dev["stage1_order"]["hits_at_10"] != read_json(stage1 / "summary.json")["dev_metrics"]["S1_selected"]["hits_at_10"]:
            raise ValueError("Stage 1 candidate order does not reproduce the Stage 1 DEV result")
        comparisons = {
            "selected_vs_stage1": paired_bootstrap(selected_ranks <= 10, stage1_ranks <= 10, plan["bootstrap"]["resamples"], plan["bootstrap"]["seed"]),
            **{f"{trial_id}_vs_{anchor['trial']}": paired_bootstrap(ranks <= 10, dev_ranks[anchor["trial"]] <= 10, plan["bootstrap"]["resamples"], plan["bootstrap"]["seed"])
               for trial_id, ranks in dev_ranks.items() if trial_id != anchor["trial"]},
        }
        write_json(output / "dev_evaluation.json", {
            "role": plan["dev_evaluation"]["role"], "results": dev, "anchor": anchor, "paired_bootstrap": comparisons,
            "gold_rank": {"stage1_order": gold_rank_buckets(stage1_ranks, depth), **{trial_id: gold_rank_buckets(r, dev_sizes[trial_id]) for trial_id, r in dev_ranks.items()}},
        })
        metadata_lengths = {item_id: int(sum(counts.lengths[field][index] for field in FIELDS)) for index, item_id in enumerate(counts.item_ids)}
        roles = {"stage1_order": stage1_ranks, anchor["trial"]: dev_ranks[anchor["trial"]], "selected": selected_ranks}
        write_json(output / "error_slices.json", error_slices(validation, catalog_by_id, metadata_lengths, roles))
        np.savez(output / "dev_ranks.npz", query_ids=np.asarray([row["query_id"] for row in validation]), stage1_order=stage1_ranks, **dev_ranks)

        diagnostics = {}
        tfidf_ranks, _ = rank_queries(space.query_tf(query_counts["validation"]), space.item_tfidf_t, counts.tie_rank, gold["validation"])
        diagnostics["tfidf_cosine_full_catalog_dev"] = rank_metrics(tfidf_ranks)
        lsa_ranks, _ = rank_dense(query_lsa["validation"], space.item_lsa, counts.tie_rank, gold["validation"])
        diagnostics["lsa_cosine_full_catalog_dev"] = rank_metrics(lsa_ranks)
        k_max = max(plan["diagnostics"]["candidate_union"]["k"])
        proj_ranks, proj_top = rank_dense(query_projection["validation"], space.item_lsa, counts.tie_rank, gold["validation"], top_k=k_max)
        diagnostics["proj_cosine_full_catalog_dev"] = rank_metrics(proj_ranks)
        in_stage1 = (stage1_candidates["validation"] == gold["validation"][:, None]).any(axis=1)
        union = {"stage1_top200_recall": float(in_stage1.mean())}
        for k in plan["diagnostics"]["candidate_union"]["k"]:
            in_proj = (proj_top[:, :k] == gold["validation"][:, None]).any(axis=1)
            union[f"union_proj_top{k}_recall"] = float((in_stage1 | in_proj).mean())
            union[f"union_proj_top{k}_added_gold"] = int((in_proj & ~in_stage1).sum())
        diagnostics["candidate_union_dev"] = union
        write_json(output / "diagnostics.json", {"role": plan["diagnostics"]["role"], **diagnostics})

        selected_scores = {}
        for name in ("validation", "test"):
            selected_scores[name] = predict(model, features[selected_pool][name][:, :, columns])
            ordered = rerank(selected_scores[name], candidates[selected_pool][name])
            if name == "validation" and not np.array_equal(ordered, dev_ordered[selected]):
                raise ValueError("Saved ranker scores do not reproduce the selected DEV order")
            write_predictions(output / f"{name}_predictions.csv", [row["query_id"] for row in sets[name]], [[counts.item_ids[i] for i in row[:10]] for row in ordered], counts.item_ids)
        # Selected-trial scores per candidate (catalog positions in FieldCounts order) for later score fusion.
        np.savez(output / "candidate_scores.npz", item_ids=np.asarray(counts.item_ids),
                 **{f"{name}_{kind}": value for name in ("validation", "test") for kind, value in
                    (("query_ids", np.asarray([row["query_id"] for row in sets[name]])), ("candidates", candidates[selected_pool][name].astype(np.int32)),
                     ("scores", selected_scores[name].astype(np.float64)))})
        _, _, rows = read_predictions(output / "validation_predictions.csv")
        csv_metrics = evaluate_retrieval(rows, [row["item_id"] for row in validation])
        if csv_metrics["hits_at_10"] != dev["trials"][selected]["hits_at_10"]:
            raise ValueError("Validation CSV does not reproduce the rank-based result")
        artifacts = {name: sha256_file(output / name) for name in ("ranker.txt", "validation_predictions.csv", "test_predictions.csv", "dev_ranks.npz", "candidate_scores.npz")}
        summary = {
            "state": "complete", "stage": plan["stage"], "plan_sha256": sha256_file(args.plan), "selected": selected, "selected_features": trial_features(trials[chosen])[0],
            "dev_stage1": dev["stage1_order"], "dev_selected": dev["trials"][selected], "anchor": anchor, "dev_comparison": comparisons["selected_vs_stage1"],
            "validation_csv_metrics": csv_metrics, "artifact_sha256": artifacts, "elapsed_seconds": round(time.perf_counter() - started, 1),
            "kaggle_submitted": False, "runtime_llm_api_calls": 0,
        }
        write_json(output / "summary.json", summary)
        write_json(output / "status.json", {"state": "complete"})
        print(f"Complete in {summary['elapsed_seconds']} s: DEV hits@10 S1 {dev['stage1_order']['hits_at_10']} -> {selected} {dev['trials'][selected]['hits_at_10']}", flush=True)
    except Exception as error:
        write_json(output / "status.json", {"state": "failed", "error_type": type(error).__name__})
        raise


def main():
    parser = argparse.ArgumentParser(prog="reviewmatch.signal_rerank")
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
