import argparse
from pathlib import Path
import shutil
import time

import numpy as np

from reviewmatch.artifacts import read_json, write_json
from reviewmatch.ce_fusion import bi_encoder_extras
from reviewmatch.data import sha256_file
from reviewmatch.preparation import load_frozen
from u50_new_evidence import ReviewNeighbors
from u50_score_upgrade import bind_inputs


def run(args):
    started = time.perf_counter()
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=False)
    plan = read_json(args.plan)
    prior = read_json(plan["reference"])
    dataset, _, train, dev = load_frozen(args.data_dir, args.baseline)
    bound = bind_inputs(prior, dataset)
    base = bound["base"]
    base_manifest = read_json(base / "preparation_manifest.json")
    depth = args.depth
    if not 10 <= depth <= 50:
        raise ValueError("Neighbor pilot depth must be between 10 and 50")
    scorer = ReviewNeighbors(bound, train, plan["neighbors"], prior)
    prep = output / "ce_inputs"
    prep.mkdir()
    counts = {}
    for split, rows in (("dev", dev), ("test", dataset.test)):
        candidate = np.load(base / f"{split}_candidate_rows.npy", allow_pickle=False)
        previous_extras = np.load(bound["extras"] / f"{split}_candidate_rows.npy", allow_pickle=False)
        known = np.concatenate([candidate, previous_extras], axis=1)
        _, profiles = scorer.features(rows, candidate[:, :1])
        result = bi_encoder_extras(profiles, scorer.catalog, known, depth)
        if any(len(set(row).intersection(present)) for row, present in zip(result, known)):
            raise ValueError("New neighbors overlap the scored pool")
        if (np.diff(np.sort(result, axis=1), axis=1) <= 0).any():
            raise ValueError("New neighbor candidate rows repeat")
        np.save(prep / f"{split}_candidate_rows.npy", result.astype(np.int32), allow_pickle=False)
        counts[split] = {"queries": len(rows), "depth": depth, "new_pairs": int(result.size)}
        if split == "dev":
            gold = np.load(base / "dev_gold_rows.npy", allow_pickle=False)
            counts[split]["additional_gold"] = {str(k): int((result[:, :k] == gold[:, None]).any(axis=1).sum()) for k in sorted({10, depth})}
        print(f"Neighbor candidates {split}: {counts[split]}", flush=True)
    for name in base_manifest["artifact_sha256"]:
        if name not in ("dev_candidate_rows.npy", "test_candidate_rows.npy"):
            shutil.copyfile(base / name, prep / name)
            if sha256_file(prep / name) != base_manifest["artifact_sha256"][name]:
                raise ValueError("Unchanged preparation row files differ")
    hashes = {p.name: sha256_file(p) for p in prep.glob("*.npy")}
    write_json(prep / "preparation_manifest.json", {
        "complete": True, "kind": "cross_encoder_neighbor_candidates", "data": dataset.manifest(),
        "token_cache_identity": base_manifest["token_cache_identity"], "candidate_depth": depth, "negative_pool": base_manifest["negative_pool"],
        "sources": {"base_preparation_manifest_sha256": sha256_file(base / "preparation_manifest.json"),
                    "previous_extras_manifest_sha256": sha256_file(bound["extras"] / "preparation_manifest.json"),
                    "neighbor_plan_sha256": sha256_file(args.plan), "neighbor_implementation_sha256": sha256_file(Path(__file__).with_name("u50_new_evidence.py")),
                    "checkpoint_sha256": bound["checkpoint"]},
        "rule": "Top scores from training-neighbor product prototypes outside all 200 already scored candidates",
        "counts": counts, "artifact_sha256": hashes,
    })
    score = read_json(args.scoring_plan)
    score["stage"] = "neighbor_candidate_dev_pilot"
    score["question"] = "Does scoring new training-neighbor candidates with the frozen q256 model improve DEV Recall@10?"
    score["max_session_seconds"] = 5400
    score["reserve_seconds"] = 300
    score["candidates"] = {"depth": depth, "dev_test": "Candidates outside the previously scored 200, selected by training-neighbor product profiles"}
    score["trials"][0]["id"] = "ce_neighbor_q256"
    if score["trials"][0]["init_checkpoint"]["sha256"] != bound["checkpoint"]:
        raise ValueError("Neighbor pilot must use the same q256 model")
    score["evaluation"]["dev_role"] = "Reused DEV; run DEV-only first. Compare union against the matched U50 and a same-width control."
    write_json(output / "neighbor_ce_plan.json", score)
    write_json(output / "receipt.json", {"counts": counts, "checkpoint_sha256": bound["checkpoint"],
               "prep_manifest_sha256": sha256_file(prep / "preparation_manifest.json"), "seconds": round(time.perf_counter() - started, 1),
               "gpu_scored": False})


def main():
    parser = argparse.ArgumentParser()
    for name in ("data-dir", "baseline", "plan", "scoring-plan", "output"):
        parser.add_argument("--" + name, required=True)
    parser.add_argument("--depth", type=int, default=25)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
