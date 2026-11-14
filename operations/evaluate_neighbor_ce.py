import argparse
from pathlib import Path

import numpy as np

from reviewmatch.artifacts import read_json, write_json
from reviewmatch.ce_fusion import load_ce_scores, ordered_ranks, score_run_identity, verified_preparation
from reviewmatch.data import sha256_file
from reviewmatch.dense_fusion import dense_cosines, dev_folds, load_dense
from reviewmatch.lexical_rerank import labels_for, rank_summary
from reviewmatch.preparation import load_frozen
from u50_score_upgrade import bind_inputs, compare, fit_folds, load_split, make_features


def run(args):
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=False)
    plan = read_json(args.reference_plan)
    dataset, _, _, dev = load_frozen(args.data_dir, args.baseline)
    bound = bind_inputs(plan, dataset)
    signals = load_split(bound, "dev", dev)
    prepped = verified_preparation(args.pilot_inputs)
    depth = prepped["candidate_depth"]
    if prepped["data"] != dataset.manifest() or prepped["sources"]["checkpoint_sha256"] != bound["checkpoint"]:
        raise ValueError("Pilot data or checkpoint differs")
    if prepped["sources"]["base_preparation_manifest_sha256"] != sha256_file(bound["base"] / "preparation_manifest.json"):
        raise ValueError("Pilot inputs use a different U50 candidate pool")
    if prepped["sources"]["previous_extras_manifest_sha256"] != sha256_file(bound["extras"] / "preparation_manifest.json"):
        raise ValueError("Pilot inputs use a different set of already scored candidates")
    width = plan["screen"]["total_extras"]
    wider = {**plan, "screen": {**plan["screen"], "total_extras": width + depth}}
    if width + depth > signals["extras"].shape[1]:
        raise ValueError("No matching width in the scored control candidates")
    reference = Path(plan["reference_run"])
    if sha256_file(reference / "dev_ranks.npz") != read_json(reference / "summary.json")["artifact_sha256"]["dev_ranks.npz"]:
        raise ValueError("Reference ranks differ")
    with np.load(reference / "dev_ranks.npz", allow_pickle=False) as archive:
        folds = bound["reference"]["dev_folds"]
        fold_of = archive["fold_of"]
        if archive["query_ids"].tolist() != signals["query_ids"] or not np.array_equal(fold_of, dev_folds(len(dev), folds["k"], folds["seed"])):
            raise ValueError("Reference queries or folds differ")
        base_ranks = archive["U50_stack"]
    method = next(m for m in bound["reference"]["methods"] if m["id"] == "U50_stack")
    positions = {item: i for i, item in enumerate(bound["item_ids"])}
    gold = np.asarray([positions[row["item_id"]] for row in dev])
    def evaluate(inputs, experiment):
        cands, features, names = make_features("U50_stack", inputs, experiment)
        scores, _ = fit_folds(method, features, labels_for(cands, gold), fold_of, names)
        return ordered_ranks(scores, cands, gold, cands.shape[1] + 1)[0]
    settings = plan["selection"]
    control = evaluate(signals, wider)
    control_id = f"same_width_BERT_{width + depth}"
    result = {"U50": rank_summary(base_ranks, signals["base"].shape[1] + width),
              control_id: rank_summary(control, signals["base"].shape[1] + width + depth),
              "neighbor_gpu_evaluated": False}
    ranks = {"U50": base_ranks, control_id: control}
    if args.ce_results:
        token_identity = read_json(plan["token_manifest"])["cache_identity"]
        identity, checkpoint = score_run_identity(args.ce_results, prepped, token_identity)
        if checkpoint != bound["checkpoint"]:
            raise ValueError("New candidates were not scored with the original model")
        neighbors = np.load(Path(args.pilot_inputs) / "dev_candidate_rows.npy", allow_pickle=False)
        rows = np.load(Path(args.pilot_inputs) / "dev_query_rows.npy", allow_pickle=False)
        if not np.array_equal(rows, [bound["token_query_rows"][qid] for qid in signals["query_ids"]]):
            raise ValueError("Neighbor rows do not align with DEV")
        known = np.concatenate([signals["base"], signals["extras"]], axis=1)
        if neighbors.shape != (len(dev), depth) or any(set(row).intersection(other) for row, other in zip(neighbors, known)):
            raise ValueError("Neighbor candidates must be new and have the declared width")
        ce, manifest = load_ce_scores(args.ce_results, "dev", neighbors.shape, identity)
        if not np.isfinite(ce).all():
            raise ValueError("Neighbor scores must cover all DEV queries")
        catalog, vectors, _ = load_dense(bound["fusion"]["plan"], bound["item_ids"], {"dev": signals["query_ids"]})
        dense = dense_cosines(vectors["dev"], catalog, neighbors)
        extended = {**signals, "extras": np.concatenate([signals["extras"][:, :width], neighbors], axis=1),
                    "extra_ce": np.concatenate([signals["extra_ce"][:, :width], ce], axis=1),
                    "dense_extras": np.concatenate([signals["dense_extras"][:, :width], dense], axis=1)}
        candidate_ranks = evaluate(extended, wider)
        comparisons = {name: compare(candidate_ranks, ref, settings, 2) for name, ref in (("U50", base_ranks), (control_id, control))}
        result.update(neighbor_gpu_evaluated=True, neighbor_scores_sha256=manifest["scores_sha256"],
                      neighbor=rank_summary(candidate_ranks, signals["base"].shape[1] + width + depth),
                      paired=comparisons, passes=all(row["familywise_ci"][0] > 0 for row in comparisons.values()))
        ranks["neighbor"] = candidate_ranks
    write_json(output / "summary.json", result)
    np.savez(output / "dev_ranks.npz", query_ids=np.asarray(signals["query_ids"]), fold_of=fold_of, **ranks)
    print({name: int((row <= 10).sum()) for name, row in ranks.items()}, flush=True)


def main():
    parser = argparse.ArgumentParser()
    for name in ("data-dir", "baseline", "reference-plan", "pilot-inputs", "output"):
        parser.add_argument("--" + name, required=True)
    parser.add_argument("--ce-results")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
