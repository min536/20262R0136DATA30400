import argparse
from pathlib import Path
import time

import lightgbm
import numpy as np

from reviewmatch.artifacts import read_json, write_json
from reviewmatch.ce_fusion import ordered_ranks
from reviewmatch.data import sha256_file
from reviewmatch.dense_fusion import dev_folds
from reviewmatch.lexical_rerank import labels_for, predict, train_ranker
from reviewmatch.metrics import evaluate_retrieval
from reviewmatch.predictions import read_predictions, write_predictions
from reviewmatch.preparation import load_frozen
from u50_score_upgrade import bind_inputs, compare, load_split, make_features


def run(args):
    start = time.perf_counter()
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=False)
    plan = read_json(args.plan)
    settings = {**plan["selection"], "family_alpha": 0.05}
    inner_models, family_trials = 5, 7
    write_json(output / "plan.json", {
        "reference": args.plan, "reference_sha256": sha256_file(args.plan),
        "script_sha256": sha256_file(__file__), "reference_run": plan["reference_run"],
        "hypothesis": "Averaging rankers with disjoint early-stopping sets reduces U50 ranking variance",
        "inner_models": inner_models, "family_trials": family_trials, "settings": settings,
    })
    data, _, train, dev = load_frozen(args.data_dir, args.baseline)
    bound = bind_inputs(plan, data)
    signals = load_split(bound, "dev", dev)
    candidates, features, names = make_features("U50_stack", signals, plan)
    item_ids = bound["item_ids"]
    item_row = {item: i for i, item in enumerate(item_ids)}
    gold = np.asarray([item_row[row["item_id"]] for row in dev])
    labels = labels_for(candidates, gold)
    ref = Path(plan["reference_run"])
    if sha256_file(ref / "dev_ranks.npz") != read_json(ref / "summary.json")["artifact_sha256"]["dev_ranks.npz"]:
        raise ValueError("Reference ranks changed")
    with np.load(ref / "dev_ranks.npz", allow_pickle=False) as f:
        reference, fold_of = f["U50_stack"], f["fold_of"]
        folds = bound["reference"]["dev_folds"]
        if f["query_ids"].tolist() != signals["query_ids"] or not np.array_equal(fold_of, dev_folds(len(dev), folds["k"], folds["seed"])):
            raise ValueError("Query IDs or folds differ")
    method = next(m for m in bound["reference"]["methods"] if m["id"] == "U50_stack")
    first, scores = np.empty(labels.shape), np.empty(labels.shape)
    models = []
    for fold in np.unique(fold_of):
        fit = np.flatnonzero(fold_of != fold)
        held = fold_of == fold
        shuffled = np.random.default_rng(method["ranker"]["seed"] + int(fold)).permutation(fit)
        stops = np.array_split(shuffled, inner_models)
        predictions = []
        for stop in stops:
            train_rows = np.setdiff1d(fit, stop)
            stop = np.sort(stop)
            model = train_ranker(lightgbm, method["configuration"], method["ranker"], features[train_rows], labels[train_rows],
                                 features[stop], labels[stop], feature_names=names)
            models.append(model)
            predictions.append(predict(model, features[held]))
        first[held] = predictions[0]
        scores[held] = np.mean(predictions, axis=0)
        print(f"Outer fold {int(fold) + 1}/{int(fold_of.max()) + 1}: {len(stops)} fits", flush=True)
    baseline, _ = ordered_ranks(first, candidates, gold, candidates.shape[1] + 1)
    if not np.array_equal(baseline, reference):
        raise ValueError("First fit per outer fold does not reproduce U50")
    ranks, order = ordered_ranks(scores, candidates, gold, candidates.shape[1] + 1)
    pairing = compare(ranks, reference, settings, family_trials)
    accepted = pairing["familywise_ci"][0] > 0
    np.savez(output / "dev_ranks.npz", query_ids=np.asarray(signals["query_ids"]), fold_of=fold_of, U50_stack=reference, U50_bagged=ranks)
    summary = {"hits_at_10": int((ranks <= 10).sum()), "ref_hits_at_10": int((reference <= 10).sum()), "queries": len(ranks),
               "paired": pairing, "accepted": accepted, "test_exported": False}
    write_json(output / "summary.json", summary)
    print(f"U50_bagged: {summary['hits_at_10']}/{len(ranks)}, passes {accepted}", flush=True)
    if accepted:
        dev_ranked = np.take_along_axis(candidates, order[:, :10], axis=1)
        dev_csv = output / "validation_predictions.csv"
        write_predictions(dev_csv, signals["query_ids"], [[item_ids[i] for i in row] for row in dev_ranked], item_ids)
        if evaluate_retrieval(read_predictions(dev_csv)[2], [row["item_id"] for row in dev])["hits_at_10"] != summary["hits_at_10"]:
            raise ValueError("DEV CSV and rank metrics differ")
        test = load_split(bound, "test", data.test)
        test_cands, test_features, _ = make_features("U50_stack", test, plan)
        test_scores = np.zeros(test_cands.shape)
        for index, model in enumerate(models):
            test_scores += predict(model, test_features) / len(models)
            model.save_model(str(output / f"ranker_{index:02d}.txt"), num_iteration=model.best_iteration)
        test_ranked = np.take_along_axis(test_cands, np.argsort(-test_scores, axis=1, kind="stable")[:, :10], axis=1)
        summary["test_format"] = write_predictions(output / "test_predictions.csv", test["query_ids"],
                                                   [[item_ids[i] for i in row] for row in test_ranked], item_ids)
        summary["test_sha256"] = sha256_file(output / "test_predictions.csv")
        summary["test_exported"] = True
        np.savez(output / "test_scores.npz", candidates=test_cands.astype(np.int32), scores=test_scores)
    summary["seconds"] = round(time.perf_counter() - start, 1)
    write_json(output / "summary.json", summary)


def main():
    parser = argparse.ArgumentParser()
    for name in ("data-dir", "baseline", "plan", "output"):
        parser.add_argument("--" + name, required=True)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
