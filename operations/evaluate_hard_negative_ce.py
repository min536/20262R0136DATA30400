import argparse
from pathlib import Path

import numpy as np

from reviewmatch.artifacts import read_json, write_json
from reviewmatch.ce_fusion import ce_columns, load_ce_scores, ordered_ranks, score_run_identity, union_features, verified_preparation
from reviewmatch.data import sha256_file
from reviewmatch.dense_fusion import dev_folds
from reviewmatch.lexical_rerank import labels_for, rank_summary
from reviewmatch.lexical_trials import paired_bootstrap
from reviewmatch.metrics import evaluate_retrieval
from reviewmatch.predictions import read_predictions, write_predictions
from reviewmatch.preparation import load_frozen
from u50_score_upgrade import bind_inputs, build_candidates, fit_folds, load_split, make_features


def run(args):
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=False)
    data, _, train, dev = load_frozen(args.data_dir, args.baseline)
    control = Path(args.control)
    receipt = read_json(control / "inputs.json")
    prepared = control / "private_overlay"
    prep_file = prepared / "preparation_manifest.json"
    plan_file = prepared / "hard_negative_plan.json"
    if (sha256_file(prep_file) != receipt["pilot"]["preparation_manifest_sha256"]
            or sha256_file(plan_file) != receipt["pilot"]["plan_sha256"]):
        raise ValueError("Pilot configuration or prepared inputs changed")
    preparation = verified_preparation(prepared)
    plan = read_json(args.reference_plan)
    bound = bind_inputs(plan, data)
    signals = load_split(bound, "dev", dev)
    candidates, features, names = make_features("U50_stack", signals, plan)
    if not np.array_equal(candidates, np.load(prepared / "dev_candidate_rows.npy", allow_pickle=False)):
        raise ValueError("Pilot changed the U50 candidate set or order")
    if not np.array_equal(np.load(prepared / "dev_query_rows.npy", allow_pickle=False),
                          [bound["token_query_rows"][qid] for qid in signals["query_ids"]]):
        raise ValueError("Pilot query order differs from DEV")
    item_ids = bound["item_ids"]
    item_row = {item: i for i, item in enumerate(item_ids)}
    gold = np.asarray([item_row[row["item_id"]] for row in dev])
    labels = labels_for(candidates, gold)
    reference = Path(plan["reference_run"])
    summary = read_json(reference / "summary.json")
    if sha256_file(reference / "dev_ranks.npz") != summary["artifact_sha256"]["dev_ranks.npz"]:
        raise ValueError("U50 reference ranks changed")
    method = next(m for m in bound["reference"]["methods"] if m["id"] == "U50_stack")
    folds = bound["reference"]["dev_folds"]
    fold_of = dev_folds(len(dev), folds["k"], folds["seed"])
    with np.load(reference / "dev_ranks.npz", allow_pickle=False) as saved:
        if saved["query_ids"].tolist() != signals["query_ids"] or not np.array_equal(fold_of, saved["fold_of"]):
            raise ValueError("DEV reference query or fold order differs")
        ref_ranks = saved["U50_stack"]
    scores, _ = fit_folds(method, features, labels, fold_of, names)
    old_ranks, _ = ordered_ranks(scores, candidates, gold, candidates.shape[1] + 1)
    if not np.array_equal(old_ranks, ref_ranks):
        raise ValueError("Matched q256 ranker does not reproduce the reference")
    result = {"reference": rank_summary(old_ranks, candidates.shape[1]), "candidate_coverage": int(labels.any(axis=1).sum()),
              "reference_ranks_verified": True, "gpu_candidate_evaluated": False, "scope": "Reused DEV with fixed U50 candidates and folds",
              "pilot_plan_sha256": sha256_file(plan_file), "evaluator_sha256": sha256_file(__file__)}
    if args.ce_results:
        folder = Path(args.ce_results)
        queue = folder.parent.parent
        session = read_json(queue / "session.json")
        done = read_json(queue / "dev_complete.json")
        training = read_json(folder / "training.json")
        expected_plan = read_json(plan_file)
        if (session["binding"]["plan"] != expected_plan or session["binding"]["source"]["sha256"] != receipt["base_receipt"]["source_fingerprint_sha256"]
                or not done["dev_complete"] or folder.name not in done["test_deferred"] or (folder / "test").exists()):
            raise ValueError("Returned GPU session differs from the frozen DEV-only plan")
        steps = len(train) // expected_plan["trials"][0]["queries_per_update"] * expected_plan["trials"][0]["epochs"]
        if not training["complete"] or training["completed_steps"] != steps or training["target_steps"] != steps:
            raise ValueError("The planned optimizer steps did not complete")
        identity, checkpoint = score_run_identity(folder, preparation, preparation["token_cache_identity"])
        ce, manifest = load_ce_scores(folder, "dev", candidates.shape, identity)
        if not np.isfinite(ce).all() or manifest["pairs"] != candidates.size or manifest["binding"]["device"] != "cuda":
            raise ValueError("Expected complete GPU scores for every DEV pair")
        _, old_ce, rr, dense, position = build_candidates(signals, plan["screen"])
        candidate_names = names
        if args.auxiliary_features:
            auxiliary = np.stack(ce_columns(ce)[1:], axis=2).astype(features.dtype)
            ce_features = np.concatenate([features, auxiliary], axis=2)
            candidate_names += ("hard_negative_ce_rank", "hard_negative_ce_gap_to_top")
        else:
            ce_features = union_features(ce, rr, dense, position)
        stacked, models = fit_folds(method, ce_features, labels, fold_of, candidate_names)
        new_ranks, order = ordered_ranks(stacked, candidates, gold, candidates.shape[1] + 1)
        old_direct, _ = ordered_ranks(old_ce, candidates, gold, candidates.shape[1] + 1)
        new_direct, _ = ordered_ranks(ce, candidates, gold, candidates.shape[1] + 1)
        paired = paired_bootstrap(new_ranks <= 10, old_ranks <= 10, 30000, 42)
        ranked = np.take_along_axis(candidates, order[:, :10], axis=1)
        csv = output / "validation_predictions.csv"
        write_predictions(csv, signals["query_ids"], [[item_ids[i] for i in row] for row in ranked], item_ids)
        metrics = evaluate_retrieval(read_predictions(csv)[2], [row["item_id"] for row in dev])
        if metrics["hits_at_10"] != int((new_ranks <= 10).sum()):
            raise ValueError("Rank and validation CSV metrics differ")
        np.savez(output / "dev_ranks.npz", query_ids=np.asarray(signals["query_ids"]), fold_of=fold_of,
                 reference=old_ranks, hard_negative=new_ranks, original_ce=old_direct, hard_negative_ce=new_direct)
        result.update(gpu_candidate_evaluated=True, candidate=metrics, paired=paired, passes=paired["ci95"][0] > 0,
                      original_ce_only=rank_summary(old_direct, candidates.shape[1]), new_ce_only=rank_summary(new_direct, candidates.shape[1]),
                      training={k: training[k] for k in training if k != "loss_history"}, checkpoint_sha256=checkpoint,
                      dev_scores_sha256=manifest["scores_sha256"], score_seconds=manifest["seconds"],
                      score_precision=manifest["binding"]["precision"], device=session["device"], environment=session["environment"],
                      validation_csv_sha256=sha256_file(csv), dev_ranks_sha256=sha256_file(output / "dev_ranks.npz"))
        if args.auxiliary_features:
            lost = (old_ranks <= 10) & (new_ranks > 10)
            won = (old_ranks > 10) & (new_ranks <= 10)
            result.update(mode="auxiliary_features", ranker_device="cpu", feature_names=candidate_names,
                          best_iterations=[int(model.best_iteration) for model in models],
                          fold_hits=[{"fold": int(fold), "queries": int((fold_of == fold).sum()),
                                      "reference": int(((fold_of == fold) & (old_ranks <= 10)).sum()),
                                      "candidate": int(((fold_of == fold) & (new_ranks <= 10)).sum())}
                                     for fold in np.unique(fold_of)],
                          lost_from_ranks_6_to_10=int((lost & (old_ranks >= 6)).sum()),
                          gained_from_ranks_11_to_20=int((won & (old_ranks <= 20)).sum()))
    write_json(output / "summary.json", result)
    print({"reference_hits": result["reference"]["hits_at_10"], "candidate_hits": result.get("candidate", {}).get("hits_at_10"),
           "passes": result.get("passes")}, flush=True)


def main():
    parser = argparse.ArgumentParser()
    for name in ("control", "data-dir", "baseline", "reference-plan", "output"):
        parser.add_argument("--" + name, required=True)
    parser.add_argument("--ce-results")
    parser.add_argument("--auxiliary-features", action="store_true")
    args = parser.parse_args()
    if args.auxiliary_features and not args.ce_results:
        parser.error("--auxiliary-features requires --ce-results")
    run(args)


if __name__ == "__main__":
    main()
