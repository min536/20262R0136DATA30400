"""Does the mean of the seed-42 and seed-7 q256 cross-encoder scores, used in place of the seed-42 score, put more DEV gold
products in the top 10 of the 8-feature stack than C4?

Fixed before the run (2026-11-10):
- Candidates: the S5-dense top-100 that both seeds scored. The 50 bi-encoder extras of U50 have seed-42 scores only, so this
  is a C4-level comparison (reference C4_stack, 2,769 DEV hits), not a U50-level one.
- Same 8 features, ranker, folds and early-stopping split as C4. Only the cross-encoder score entering ce_score, ce_rank and
  ce_gap_to_top changes.
- Primary variant: M_mean_logit (mean of the two raw scores). Secondary: M_mean_z (mean of the per-query z-scores).
  Control: S7_replace (seed 7 alone in place of seed 42), which shows how far a seed swap alone moves the stack.
  C6_stack_seed7 (seed 7 as three added features, 11-07) is refit for the same table.
- A variant passes only if its paired bootstrap against C4 (30,000 resamples, seed 42) has a 95% lower bound above 0.
- DEV (4,000) is the reused selection set. No test CSV is written and nothing is submitted.
"""

import argparse
from pathlib import Path
import time

import lightgbm
import numpy as np

from reviewmatch.artifacts import environment_snapshot, read_json, source_fingerprint, write_json
from reviewmatch.ce_fusion import load_ce_scores, ordered_ranks, score_run_identity, stack_features, stack_names, top_candidates, verified_preparation
from reviewmatch.data import sha256_file
from reviewmatch.dense_fusion import dense_cosines, dev_folds, load_dense, zscore
from reviewmatch.lexical_rerank import labels_for, predict, rank_summary, train_ranker
from reviewmatch.lexical_trials import paired_bootstrap
from reviewmatch.preparation import load_frozen

RESAMPLES, BOOTSTRAP_SEED = 30000, 42


def run(args):
    started = time.perf_counter()
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=False)
    plan = read_json(args.plan)
    inputs = plan["inputs"]
    dataset, _, _, validation = load_frozen(args.data_dir, args.baseline)
    fusion_run, prepared = Path(inputs["fusion_run"]), Path(inputs["prepared"])
    fusion_summary, fusion_inputs = read_json(fusion_run / "summary.json"), read_json(fusion_run / "inputs.json")
    base_manifest = verified_preparation(prepared)
    weight, depth = fusion_summary["selected_test_parameter"]["dense_weight"], base_manifest["candidate_depth"]
    rerank_run = Path(fusion_inputs["plan"]["inputs"]["rerank_run"])
    if sha256_file(rerank_run / "candidate_scores.npz") != fusion_inputs["candidate_scores_sha256"]:
        raise ValueError("Candidate scores differ from those the S5-dense run used")
    item_ids = [item["item_id"] for item in dataset.catalog]
    query_ids = [row["query_id"] for row in validation]
    tokens = read_json(args.token_manifest)
    if (tokens["dataset"] != dataset.manifest() or tokens["catalog_ids"] != item_ids
            or base_manifest["token_cache_identity"] != tokens["cache_identity"] or base_manifest["data"] != dataset.manifest()):
        raise ValueError("Token manifest or prepared candidates do not match the release")
    token_row = {cid: i for i, cid in enumerate(tokens["catalog_ids"])}
    to_token = np.asarray([token_row[cid] for cid in item_ids], dtype=np.int64)
    catalog_vectors, query_vectors, dense_record = load_dense(fusion_inputs["plan"], item_ids, {"dev": query_ids})
    if dense_record["feature_sha256"] != fusion_inputs["dense"]["feature_sha256"]:
        raise ValueError("Dense features differ from those the S5-dense run used")
    with np.load(rerank_run / "candidate_scores.npz", allow_pickle=False) as saved:
        if list(saved["item_ids"]) != item_ids or list(saved["validation_query_ids"]) != query_ids:
            raise ValueError("Stage 5 candidate order differs")
        pool, pool_scores = saved["validation_candidates"].astype(np.int64), saved["validation_scores"].astype(np.float64)
    cand, rr, dense = top_candidates(pool_scores, dense_cosines(query_vectors["dev"], catalog_vectors, pool), pool, weight, depth)
    if not np.array_equal(to_token[cand], np.load(prepared / "dev_candidate_rows.npy")):
        raise ValueError("Rebuilt top-100 differs from the candidates the cross-encoders scored")

    seed7 = next(e for e in inputs["extra_ce"] if e["id"] == "seed7")
    folders = {"seed42": Path(inputs["ce_results"]), "seed7": Path(seed7["path"])}
    ce, score_sha, checkpoints = {}, {}, {}
    for name, folder in folders.items():
        identity, checkpoints[name] = score_run_identity(folder, base_manifest, tokens["cache_identity"])
        ce[name], manifest = load_ce_scores(folder, "dev", cand.shape, identity)
        score_sha[name] = manifest["scores_sha256"]
    if checkpoints["seed42"] == checkpoints["seed7"]:
        raise ValueError("The two score sets come from the same checkpoint")

    positions = {item_id: index for index, item_id in enumerate(item_ids)}
    gold = np.asarray([positions[row["item_id"]] for row in validation])
    labels = labels_for(cand, gold)
    fold_of = dev_folds(len(validation), plan["dev_folds"]["k"], plan["dev_folds"]["seed"])
    method = next(m for m in plan["methods"] if m["id"] == "C4_stack")
    reference_run = Path(args.reference_run)
    with np.load(reference_run / "dev_ranks.npz", allow_pickle=False) as previous:
        if list(previous["query_ids"]) != query_ids or not np.array_equal(previous["fold_of"], fold_of):
            raise ValueError("Reference folds or query order differ")
        recorded = {name: previous[name] for name in ("C1_ce_only", "C4_stack", "C6_stack_seed7")}

    mean_logit = (ce["seed42"] + ce["seed7"]) / 2
    mean_z = (zscore(ce["seed42"]) + zscore(ce["seed7"])) / 2
    alone = {name: ordered_ranks(scores, cand, gold, depth + 1)[0] for name, scores in
             (("seed42", ce["seed42"]), ("seed7", ce["seed7"]), ("mean_logit", mean_logit), ("mean_z", mean_z))}
    if not np.array_equal(alone["seed42"], recorded["C1_ce_only"]):
        raise ValueError("Seed-42 cross-encoder order does not reproduce the recorded C1")

    def fit(features, names):
        scores, iterations = np.empty(labels.shape), []
        for fold in range(plan["dev_folds"]["k"]):
            rows, held = np.flatnonzero(fold_of != fold), fold_of == fold
            shuffled = np.random.default_rng(method["ranker"]["seed"] + fold).permutation(rows)
            count = int(round(method["early_stopping_fraction"] * len(rows)))
            stop, train = np.sort(shuffled[:count]), np.sort(shuffled[count:])
            model = train_ranker(lightgbm, method["configuration"], method["ranker"], features[train], labels[train], features[stop], labels[stop], feature_names=names)
            scores[held] = predict(model, features[held])
            iterations.append(int(model.best_iteration))
        return ordered_ranks(scores, cand, gold, depth + 1)[0], iterations

    variants = {
        "C4_stack": (stack_features(ce["seed42"], rr, dense), stack_names([])),
        "C6_stack_seed7": (stack_features(ce["seed42"], rr, dense, [ce["seed7"]]), stack_names(["seed7"])),
        "M_mean_logit": (stack_features(mean_logit, rr, dense), stack_names([])),
        "M_mean_z": (stack_features(mean_z, rr, dense), stack_names([])),
        "S7_replace": (stack_features(ce["seed7"], rr, dense), stack_names([])),
    }
    ranks, results = {}, {}
    for name, (features, names) in variants.items():
        ranks[name], iterations = fit(features, names)
        if name in recorded and not np.array_equal(ranks[name], recorded[name]):
            raise ValueError(f"{name} does not reproduce its recorded DEV ranks")
        record = {**rank_summary(ranks[name], depth), "best_iterations": iterations,
                  "fold_hits": [int((ranks[name][fold_of == f] <= 10).sum()) for f in range(plan["dev_folds"]["k"])],
                  "reproduces_recorded_ranks": name in recorded or None}
        if name != "C4_stack":
            record["paired_vs_C4"] = paired_bootstrap(ranks[name] <= 10, ranks["C4_stack"] <= 10, RESAMPLES, BOOTSTRAP_SEED)
            record["passes"] = record["paired_vs_C4"]["ci95"][0] > 0
        results[name] = record
        paired = record.get("paired_vs_C4")
        print(f"{name}: {record['hits_at_10']}/{len(validation)}" + (f", wins {paired['wins']} losses {paired['losses']}, ci95 {[round(100 * v, 3) for v in paired['ci95']]}%p, pass {record['passes']}" if paired else ""), flush=True)

    hit = {name: r <= 10 for name, r in alone.items()}
    ce_alone = {name: {"hits_at_10": int(h.sum()), "wins_vs_seed42": int((h & ~hit["seed42"]).sum()), "losses_vs_seed42": int((~h & hit["seed42"]).sum())} for name, h in hit.items()}
    np.savez(output / "dev_ranks.npz", query_ids=np.asarray(query_ids), fold_of=fold_of, **ranks)
    write_json(output / "summary.json", {
        "question": __doc__.splitlines()[0] + " " + __doc__.splitlines()[1], "date": "2026-11-10",
        "reference": {"method": "C4_stack", "run": str(reference_run), "dev_ranks_sha256": sha256_file(reference_run / "dev_ranks.npz")},
        "candidates": {"depth": depth, "dev_queries": len(validation), "dev_gold_in_candidates": int(labels.any(axis=1).sum())},
        "ce_alone": ce_alone, "stack": results, "bootstrap": {"resamples": RESAMPLES, "seed": BOOTSTRAP_SEED},
        "passing_variants": [name for name, record in results.items() if record.get("passes")],
        "inputs": {"plan_sha256": sha256_file(args.plan), "dev_scores_sha256": score_sha, "checkpoint_sha256": checkpoints,
                   "operation_sha256": sha256_file(__file__), "source": source_fingerprint()["sha256"],
                   "environment": {**environment_snapshot(), "lightgbm": lightgbm.__version__}},
        "scope": "Reused DEV, S5-dense top-100 only, out-of-fold over 5 DEV folds. No test output, no Kaggle submission, no LLM API call.",
        "elapsed_seconds": round(time.perf_counter() - started, 1),
    })
    print(f"elapsed {round(time.perf_counter() - started, 1)}s", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    for name in ("data-dir", "baseline", "plan", "token-manifest", "reference-run", "output"):
        parser.add_argument("--" + name, required=True)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
