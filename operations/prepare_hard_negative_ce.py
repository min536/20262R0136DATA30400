import argparse
from pathlib import Path
import shutil

import numpy as np

from reviewmatch.artifacts import read_json, write_json
from reviewmatch.ce_fusion import verified_preparation
from reviewmatch.data import sha256_file


def main():
    parser = argparse.ArgumentParser()
    for name in ("reference-plan", "training-plan", "output"):
        parser.add_argument("--" + name, required=True)
    args = parser.parse_args()
    plan = read_json(args.reference_plan)
    inputs = read_json(plan["reference_plan"])["inputs"]
    base = Path(inputs["prepared"])
    extras = Path(inputs["extra_candidates"]["prepared"])
    base_manifest, extra_manifest = verified_preparation(base), verified_preparation(extras)
    base_digest = sha256_file(base / "preparation_manifest.json")
    if extra_manifest["sources"]["base_preparation_manifest_sha256"] != base_digest:
        raise ValueError("Candidate sets do not belong to the same original run")
    original = np.load(base / "train_negative_pool.npy", allow_pickle=False)
    train_gold = np.load(base / "train_gold_rows.npy", allow_pickle=False)
    if original.shape != (len(train_gold), 99) or (original < 0).any() or (original == train_gold[:, None]).any():
        raise ValueError("Expected 99 valid BM25F negatives per original query")
    columns = np.concatenate([np.arange(10), np.linspace(10, 98, 10, dtype=np.int64)])
    chosen = original[:, columns]
    if (np.diff(np.sort(chosen, axis=1), axis=1) <= 0).any():
        raise ValueError("Repeated training negatives")
    output = Path(args.output)
    prepared = output / "ce_inputs"
    prepared.mkdir(parents=True, exist_ok=False)
    np.save(prepared / "train_negative_pool.npy", chosen, allow_pickle=False)
    width = plan["screen"]["total_extras"]
    for split in ("dev", "test"):
        old = np.load(base / f"{split}_candidate_rows.npy", allow_pickle=False)
        new = np.load(extras / f"{split}_candidate_rows.npy", allow_pickle=False)[:, :width]
        union = np.concatenate([old, new], axis=1)
        if (np.diff(np.sort(union, axis=1), axis=1) <= 0).any():
            raise ValueError("Repeated candidates in U50")
        np.save(prepared / f"{split}_candidate_rows.npy", union, allow_pickle=False)
    for name in base_manifest["artifact_sha256"]:
        if name not in ("train_negative_pool.npy", "dev_candidate_rows.npy", "test_candidate_rows.npy"):
            shutil.copyfile(base / name, prepared / name)
    depth = base_manifest["candidate_depth"] + width
    write_json(prepared / "preparation_manifest.json", {
        "complete": True, "kind": "hard_negative_ce_on_U50", "data": base_manifest["data"],
        "token_cache_identity": base_manifest["token_cache_identity"], "negative_pool": len(columns), "candidate_depth": depth,
        "sources": {"base_preparation_manifest_sha256": base_digest, "extras_manifest_sha256": sha256_file(extras / "preparation_manifest.json"),
                    "reference_plan_sha256": sha256_file(args.reference_plan), "prepare_script_sha256": sha256_file(__file__)},
        "negative_source_positions": (columns + 1).tolist(),
        "artifact_sha256": {p.name: sha256_file(p) for p in prepared.glob("*.npy")},
    })
    score = read_json(args.training_plan)
    if len(score["trials"]) != 1 or score["trials"][0].get("init_checkpoint") or score["input"]["variant"] != "balanced256":
        raise ValueError("Expected the original q256 training plan")
    score["stage"] = "hard_negative_ce_on_U50"
    score["question"] = "Do harder negatives improve final U50 ranking with candidates, architecture, seed and updates held constant?"
    score["candidates"] = {"depth": depth, "dev_test": "Fixed U50, ordered as original 100 plus first 50 extras",
                           "train_negatives": "First 10 BM25F negatives and 10 spaced among the remaining 89"}
    score["trials"][0]["id"] = "ce_e2_q256_mixed20"
    score["evaluation"]["dev_role"] = "Compare against original q256 scores with the same U50 pool and ranker folds. DEV-only first."
    write_json(output / "hard_negative_plan.json", score)
    print(f"Prepared {len(train_gold)} training rows, {len(columns)} negatives each, and {depth} fixed U50 candidates.", flush=True)


if __name__ == "__main__":
    main()
