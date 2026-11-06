"""Stage 6 fusion: the AWS cross-encoder scores combined with the S5-dense signals inside the same top-50 candidates.

The cross-encoder scored the top 50 of the S5-dense order (v2 z-score + 0.5 x BERT z-score, the weight used for the
S5-dense test predictions). Every fusion choice is made on four DEV folds and applied to the fifth, as in Stage 5.
The candidate set itself uses the weight chosen on all of DEV, so the anchor here is that in-sample order (2,489
DEV hits@10); the out-of-fold S5-dense result (2,485) is reported beside it.
"""

import argparse
from pathlib import Path
import time

import numpy as np

from .artifacts import environment_snapshot, read_json, seed_everything, source_fingerprint, write_json
from .data import sha256_file
from .dense_fusion import cross_select, best_parameter, dense_cosines, dev_folds, load_dense, pool_ranks, zscore
from .lexical_rerank import labels_for, predict, rank_summary, ranks_of, train_ranker
from .lexical_trials import paired_bootstrap
from .metrics import evaluate_retrieval
from .predictions import read_predictions, validate_prediction_file, write_predictions
from .preparation import load_frozen
from .token_cache import verify_tokens


STACK_FEATURES = ("ce_score", "ce_rank", "ce_gap_to_top", "rr_score", "rr_rank", "dense_cosine", "dense_rank", "s5_rank")


def top_candidates(rerank_scores, dense_scores, candidates, weight, depth):
    fused = zscore(rerank_scores) + weight * zscore(dense_scores)
    order = np.lexsort((np.broadcast_to(np.arange(candidates.shape[1]), candidates.shape), -fused), axis=1)[:, :depth]
    take = lambda values: np.take_along_axis(values, order, axis=1)
    return take(candidates), take(rerank_scores), take(dense_scores)


def ordered_ranks(scores, candidates, gold, missing):
    """Rank of gold after sorting candidates by descending score; ties keep the S5-dense candidate order."""
    order = np.lexsort((np.broadcast_to(np.arange(scores.shape[1]), scores.shape), -scores), axis=1)
    return ranks_of(np.take_along_axis(candidates, order, axis=1), gold, missing), order


def stack_features(ce, rr, dense):
    position = np.broadcast_to(np.arange(1, ce.shape[1] + 1, dtype=np.float64), ce.shape)
    columns = (ce, pool_ranks(ce), ce - ce.max(axis=1, keepdims=True), rr, pool_ranks(rr), dense, pool_ranks(dense), position)
    return np.stack([np.asarray(c, dtype=np.float64) for c in columns], axis=2).astype(np.float32)


def run(args):
    import lightgbm

    started = time.perf_counter()
    plan = read_json(args.plan)
    inputs = plan["inputs"]
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "status.json", {"state": "running"})
    try:
        dataset, split, training, validation = load_frozen(args.data_dir, args.baseline)
        fusion_run, ce_folder, prepared = Path(inputs["fusion_run"]), Path(inputs["ce_results"]), Path(inputs["prepared"])
        fusion_summary, fusion_inputs = read_json(fusion_run / "summary.json"), read_json(fusion_run / "inputs.json")
        weight, depth = fusion_summary["selected_test_parameter"]["dense_weight"], read_json(prepared / "preparation_manifest.json")["candidate_depth"]
        rerank_run = Path(fusion_inputs["plan"]["inputs"]["rerank_run"])
        if sha256_file(rerank_run / "candidate_scores.npz") != fusion_inputs["candidate_scores_sha256"]:
            raise ValueError("Candidate scores differ from those the S5-dense run used")
        saved = np.load(rerank_run / "candidate_scores.npz", allow_pickle=False)
        item_ids = [item["item_id"] for item in dataset.catalog]
        sets = {"dev": ("validation", validation), "test": ("test", dataset.test)}
        query_ids = {key: [row["query_id"] for row in rows] for key, (_, rows) in sets.items()}
        catalog_vectors, query_vectors, dense_record = load_dense(fusion_inputs["plan"], item_ids, query_ids)
        if dense_record["feature_sha256"] != fusion_inputs["dense"]["feature_sha256"]:
            raise ValueError("Dense features differ from those the S5-dense run used")
        token_manifest = verify_tokens(Path(args.tokens))
        token_row = {cid: i for i, cid in enumerate(token_manifest["catalog_ids"])}
        to_token = np.asarray([token_row[cid] for cid in item_ids], dtype=np.int64)

        signals = {}
        for key, (name, rows) in sets.items():
            if list(saved[f"{name}_query_ids"]) != query_ids[key]:
                raise ValueError(f"Saved {name} query order differs")
            pool = saved[f"{name}_candidates"].astype(np.int64)
            cand, rr, dense = top_candidates(saved[f"{name}_scores"].astype(np.float64), dense_cosines(query_vectors[key], catalog_vectors, pool), pool, weight, depth)
            if not np.array_equal(to_token[cand], np.load(prepared / f"{key}_candidate_rows.npy")):
                raise ValueError(f"Rebuilt {key} top-{depth} differs from the candidates the cross-encoder scored")
            manifest = read_json(ce_folder / key / "manifest.json")
            if sha256_file(ce_folder / key / "scores.npy") != manifest["scores_sha256"]:
                raise ValueError(f"Cross-encoder {key} scores changed")
            ce = np.load(ce_folder / key / "scores.npy", allow_pickle=False).astype(np.float64)
            if ce.shape != cand.shape or not np.isfinite(ce).all():
                raise ValueError(f"Cross-encoder {key} scores do not match the candidates")
            signals[key] = {"candidates": cand, "rr": rr, "dense": dense, "s5": zscore(rr) + weight * zscore(dense), "ce": ce}

        positions = {item_id: index for index, item_id in enumerate(item_ids)}
        gold = np.asarray([positions[row["item_id"]] for row in validation])
        missing = depth + 1
        dev = signals["dev"]
        fold_of = dev_folds(len(validation), plan["dev_folds"]["k"], plan["dev_folds"]["seed"])
        write_json(output / "inputs.json", {
            "plan": plan, "plan_sha256": sha256_file(args.plan), "data": dataset.manifest(), "fusion_summary_sha256": sha256_file(fusion_run / "summary.json"),
            "ce_dev_scores_sha256": read_json(ce_folder / "dev" / "manifest.json")["scores_sha256"], "ce_test_scores_sha256": read_json(ce_folder / "test" / "manifest.json")["scores_sha256"],
            "s5_weight": weight, "depth": depth, "source": source_fingerprint(), "environment": {**environment_snapshot(), "lightgbm": lightgbm.__version__}, "seeding": seed_everything(42),
        })

        def grid_scores(method, parameter, s):
            if method["type"] == "s5_plus_ce":
                return zscore(s["s5"]) + parameter["ce_weight"] * zscore(s["ce"])
            return zscore(s["rr"]) + parameter["dense_weight"] * zscore(s["dense"]) + parameter["ce_weight"] * zscore(s["ce"])

        def grid(method):
            if method["type"] == "s5_plus_ce":
                return [{"ce_weight": w} for w in method["ce_weights"]]
            return [{"dense_weight": a, "ce_weight": b} for a in method["dense_weights"] for b in method["ce_weights"]]

        results, oof_ranks, oof_scores, test_scores = {}, {}, {}, {}
        for method in plan["methods"]:
            begin = time.perf_counter()
            if method["type"] == "anchor":
                scores = -np.broadcast_to(np.arange(depth, dtype=np.float64), dev["s5"].shape).copy()
                ranks, _ = ordered_ranks(scores, dev["candidates"], gold, missing)
                if int((ranks <= 10).sum()) != inputs["anchor_dev_hits_at_10"]:
                    raise ValueError("Top-50 order does not reproduce the recorded S5-dense in-sample DEV hits")
                record, test_scores[method["id"]] = {"parameters": None}, -np.broadcast_to(np.arange(depth, dtype=np.float64), signals["test"]["s5"].shape).copy()
            elif method["type"] == "ce_only":
                scores = dev["ce"]
                ranks, _ = ordered_ranks(scores, dev["candidates"], gold, missing)
                record, test_scores[method["id"]] = {"parameters": None}, signals["test"]["ce"]
            elif method["type"] in ("s5_plus_ce", "three_way"):
                parameters = grid(method)
                scored = [grid_scores(method, p, dev) for p in parameters]
                ranks_by = [ordered_ranks(s, dev["candidates"], gold, missing)[0] for s in scored]
                ranks, chosen = cross_select(ranks_by, fold_of)
                scores = np.empty_like(dev["ce"])
                for fold, index in enumerate(chosen):
                    scores[fold_of == fold] = scored[index][fold_of == fold]
                full = best_parameter(ranks_by)
                record = {"cross_selected_by_fold": [parameters[i] for i in chosen], "test_parameter": parameters[full],
                          "in_sample_grid": [{"parameter": p, "hits_at_10": int((r <= 10).sum())} for p, r in zip(parameters, ranks_by)]}
                test_scores[method["id"]] = grid_scores(method, parameters[full], signals["test"])
            else:
                features, labels = stack_features(dev["ce"], dev["rr"], dev["dense"]), labels_for(dev["candidates"], gold)
                scores, models, folds = np.empty(labels.shape), [], []
                for fold in range(plan["dev_folds"]["k"]):
                    fit, held = np.flatnonzero(fold_of != fold), fold_of == fold
                    shuffled = np.random.default_rng(method["ranker"]["seed"] + fold).permutation(fit)
                    stop_count = int(round(method["early_stopping_fraction"] * len(fit)))
                    stop, train = np.sort(shuffled[:stop_count]), np.sort(shuffled[stop_count:])
                    model = train_ranker(lightgbm, method["configuration"], method["ranker"], features[train], labels[train], features[stop], labels[stop], feature_names=STACK_FEATURES)
                    scores[held] = predict(model, features[held])
                    gain = model.feature_importance(importance_type="gain")
                    folds.append({"fold": fold, "best_iteration": int(model.best_iteration), "gain_share": {n: float(g) / (float(gain.sum()) or 1.0) for n, g in zip(STACK_FEATURES, gain)}})
                    models.append(model)
                ranks, _ = ordered_ranks(scores, dev["candidates"], gold, missing)
                test_features = stack_features(signals["test"]["ce"], signals["test"]["rr"], signals["test"]["dense"])
                test_scores[method["id"]] = np.mean([predict(m, test_features) for m in models], axis=0)
                record = {"folds": folds}
            oof_ranks[method["id"]], oof_scores[method["id"]] = ranks, scores
            results[method["id"]] = {"type": method["type"], "dev_out_of_fold": rank_summary(ranks, depth), "seconds": round(time.perf_counter() - begin, 1), **record}
            print(f"{method['id']}: DEV hits@10 {results[method['id']]['dev_out_of_fold']['hits_at_10']}", flush=True)

        order = [m["id"] for m in plan["methods"]]
        anchor = order[0]
        eligible = [m for m in order if plan["methods"][order.index(m)]["type"] not in ("anchor", "ce_only")]
        selected = sorted(eligible, key=lambda m: (-results[m]["dev_out_of_fold"]["hits_at_10"], -results[m]["dev_out_of_fold"]["mrr_at_10"], order.index(m)))[0]
        resamples, seed = plan["bootstrap"]["resamples"], plan["bootstrap"]["seed"]
        comparisons = {f"{m}_vs_{anchor}": paired_bootstrap(oof_ranks[m] <= 10, oof_ranks[anchor] <= 10, resamples, seed) for m in order if m != anchor}
        s5_oof = np.load(fusion_run / "dev_ranks.npz")["F2_zlinear"]
        comparisons["selected_vs_s5_out_of_fold"] = paired_bootstrap(oof_ranks[selected] <= 10, s5_oof <= 10, resamples, seed)
        adopt = results[selected]["dev_out_of_fold"]["hits_at_10"] > int((s5_oof <= 10).sum()) and comparisons["selected_vs_s5_out_of_fold"]["ci95"][0] > 0
        write_json(output / "dev_evaluation.json", {
            "role": "out-of-fold DEV; " + plan["limits"], "selected": selected, "adopt_over_s5_dense": bool(adopt), "methods": results, "paired_bootstrap": comparisons,
            "references": {"s5_dense_out_of_fold_hits_at_10": int((s5_oof <= 10).sum()), "candidate_recall_at_depth": float((oof_ranks[anchor] <= depth).mean())},
            "rescued_vs_anchor": {m: {"gained": int(((oof_ranks[m] <= 10) & (oof_ranks[anchor] > 10)).sum()), "lost": int(((oof_ranks[m] > 10) & (oof_ranks[anchor] <= 10)).sum())} for m in order if m != anchor},
        })
        np.savez(output / "dev_ranks.npz", query_ids=np.asarray(query_ids["dev"]), fold_of=fold_of, **oof_ranks)
        for key, scores in (("validation", oof_scores[selected]), ("test", test_scores[selected])):
            s = signals["dev" if key == "validation" else "test"]
            ordered = np.take_along_axis(s["candidates"], np.lexsort((np.broadcast_to(np.arange(depth), scores.shape), -scores), axis=1), axis=1)
            write_predictions(output / f"{key}_predictions.csv", query_ids["dev" if key == "validation" else "test"], [[item_ids[i] for i in row[:10]] for row in ordered], item_ids)
        _, _, rows = read_predictions(output / "validation_predictions.csv")
        csv_metrics = evaluate_retrieval(rows, [row["item_id"] for row in validation])
        if csv_metrics["hits_at_10"] != results[selected]["dev_out_of_fold"]["hits_at_10"]:
            raise ValueError("Validation CSV does not reproduce the out-of-fold result")
        test_check = validate_prediction_file(output / "test_predictions.csv", query_ids["test"], item_ids)
        summary = {"state": "complete", "stage": plan["stage"], "selected": selected, "adopt_over_s5_dense": bool(adopt), "selected_test_parameter": results[selected].get("test_parameter"),
                   "dev_anchor": results[anchor]["dev_out_of_fold"], "dev_selected_out_of_fold": results[selected]["dev_out_of_fold"],
                   "selected_vs_s5_out_of_fold": comparisons["selected_vs_s5_out_of_fold"], "validation_csv_metrics": csv_metrics, "test_csv_check": test_check,
                   "artifact_sha256": {n: sha256_file(output / n) for n in ("validation_predictions.csv", "test_predictions.csv", "dev_ranks.npz")},
                   "elapsed_seconds": round(time.perf_counter() - started, 1), "kaggle_submitted": False, "runtime_llm_api_calls": 0}
        write_json(output / "summary.json", summary)
        write_json(output / "status.json", {"state": "complete"})
        print(f"Selected {selected}: DEV hits@10 {results[selected]['dev_out_of_fold']['hits_at_10']} (S5-dense out-of-fold {int((s5_oof <= 10).sum())}); adopt={adopt}", flush=True)
    except Exception as error:
        write_json(output / "status.json", {"state": "failed", "error_type": type(error).__name__})
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    for name in ("--data-dir", "--baseline", "--plan", "--tokens", "--output"):
        parser.add_argument(name, required=True)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
