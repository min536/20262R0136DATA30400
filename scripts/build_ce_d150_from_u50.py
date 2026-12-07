"""Build a depth-150 cross-encoder preparation folder for a new token cache, preserving the exact U50/M3 150 candidates.

Reads the verified d100 base (prepared/ce_20261106_d100) and the first 50 extra candidates of
prepared/ce_20261107_bert_extra100, maps every query/catalog index by exact ID into the target token cache,
and asserts zero duplicate candidates and exact DEV pool recall (3,648/4,000).
"""

import argparse
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from reviewmatch.artifacts import read_json, source_fingerprint, write_json  # noqa: E402
from reviewmatch.data import sha256_file  # noqa: E402
from reviewmatch.token_cache import verify_tokens  # noqa: E402


def verify_prep_folder(folder):
    folder = Path(folder)
    manifest = read_json(folder / "preparation_manifest.json")
    for name, digest in manifest["artifact_sha256"].items():
        if sha256_file(folder / name) != digest:
            raise ValueError(f"Prepared artifact checksum mismatch: {folder / name}")
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--source-tokens", type=Path, default=Path("prepared/tokens_20261102_clean"))
    parser.add_argument("--base-d100", type=Path, default=Path("prepared/ce_20261106_d100"))
    parser.add_argument("--extra-d100", type=Path, default=Path("prepared/ce_20261107_bert_extra100"))
    parser.add_argument("--extra-width", type=int, default=50)
    parser.add_argument("--target-tokens", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    src_tok = verify_tokens(args.source_tokens)
    dst_tok = verify_tokens(args.target_tokens)
    base_manifest = verify_prep_folder(args.base_d100)
    extra_manifest = verify_prep_folder(args.extra_d100)
    if src_tok["dataset"] != dst_tok["dataset"]:
        raise ValueError("Source and target token caches were built from different release datasets")
    if base_manifest["token_cache_identity"] != src_tok["cache_identity"] or extra_manifest["token_cache_identity"] != src_tok["cache_identity"]:
        raise ValueError("Source CE preparation folders do not match source token cache")

    dst_q_map = {qid: i for i, qid in enumerate(dst_tok["query_ids"])}
    dst_c_map = {cid: i for i, cid in enumerate(dst_tok["catalog_ids"])}
    q_remap = np.asarray([dst_q_map[qid] for qid in src_tok["query_ids"]], dtype=np.int32)
    c_remap = np.asarray([dst_c_map[cid] for cid in src_tok["catalog_ids"]], dtype=np.int32)

    def remap_catalog(arr):
        out = np.full(arr.shape, -1, dtype=np.int32)
        valid = arr >= 0
        out[valid] = c_remap[arr[valid]]
        return out

    base_arrays = {name: np.load(args.base_d100 / f"{name}.npy", allow_pickle=False) for name in (
        "train_query_rows", "train_gold_rows", "train_negative_pool",
        "dev_query_rows", "dev_candidate_rows", "dev_gold_rows",
        "test_query_rows", "test_candidate_rows",
    )}
    extra_dev = np.load(args.extra_d100 / "dev_candidate_rows.npy", allow_pickle=False)[:, : args.extra_width]
    extra_test = np.load(args.extra_d100 / "test_candidate_rows.npy", allow_pickle=False)[:, : args.extra_width]
    if not np.array_equal(base_arrays["dev_query_rows"], np.load(args.extra_d100 / "dev_query_rows.npy", allow_pickle=False)):
        raise ValueError("DEV query row order differs between base d100 and extra candidates")
    if not np.array_equal(base_arrays["test_query_rows"], np.load(args.extra_d100 / "test_query_rows.npy", allow_pickle=False)):
        raise ValueError("Test query row order differs between base d100 and extra candidates")

    dev_cands = remap_catalog(np.concatenate([base_arrays["dev_candidate_rows"], extra_dev], axis=1))
    test_cands = remap_catalog(np.concatenate([base_arrays["test_candidate_rows"], extra_test], axis=1))
    for label, mat in (("dev", dev_cands), ("test", test_cands)):
        if (mat < 0).any():
            raise ValueError(f"{label} candidates contain invalid negative index")
        if (np.diff(np.sort(mat, axis=1), axis=1) <= 0).any():
            raise ValueError(f"{label} 150-candidate pool contains duplicate item IDs")

    train_gold = remap_catalog(base_arrays["train_gold_rows"])
    train_neg = remap_catalog(base_arrays["train_negative_pool"])
    if (train_neg == train_gold[:, None]).any():
        raise ValueError("Train negative pool contains gold product")
    dev_gold = remap_catalog(base_arrays["dev_gold_rows"])
    dev_in_pool = int((dev_cands == dev_gold[:, None]).any(axis=1).sum())
    if dev_in_pool != 3648:
        raise ValueError(f"Expected 3,648 DEV gold hits in U50 150-candidate pool, got {dev_in_pool}")

    out_arrays = {
        "train_query_rows": q_remap[base_arrays["train_query_rows"]],
        "train_gold_rows": train_gold,
        "train_negative_pool": train_neg,
        "dev_query_rows": q_remap[base_arrays["dev_query_rows"]],
        "dev_candidate_rows": dev_cands,
        "dev_gold_rows": dev_gold,
        "test_query_rows": q_remap[base_arrays["test_query_rows"]],
        "test_candidate_rows": test_cands,
    }
    args.output.mkdir(parents=True, exist_ok=False)
    for name, value in out_arrays.items():
        np.save(args.output / f"{name}.npy", value.astype(np.int32), allow_pickle=False)
    files = {f"{name}.npy": sha256_file(args.output / f"{name}.npy") for name in out_arrays}
    manifest = {
        "complete": True,
        "kind": "cross_encoder_inputs_u50_d150",
        "data": dst_tok["dataset"],
        "token_cache_identity": dst_tok["cache_identity"],
        "candidate_depth": int(dev_cands.shape[1]),
        "negative_pool": int(train_neg.shape[1]),
        "sources": {
            "source_token_cache_identity": src_tok["cache_identity"],
            "base_d100_manifest_sha256": sha256_file(args.base_d100 / "preparation_manifest.json"),
            "extra_d100_manifest_sha256": sha256_file(args.extra_d100 / "preparation_manifest.json"),
            "extra_width": int(args.extra_width),
            "source_fingerprint": source_fingerprint()["sha256"],
        },
        "counts": {name: list(value.shape) for name, value in out_arrays.items()},
        "dev_checks": {"pool_gold_hits_at_150": dev_in_pool, "pool_recall_at_150": dev_in_pool / len(dev_gold)},
        "privacy": "Index arrays derived from course data and DEV labels; keep private, never commit or send to an LLM",
        "artifact_sha256": files,
    }
    write_json(args.output / "preparation_manifest.json", manifest)
    print({"output": str(args.output), "depth": dev_cands.shape[1], "dev_in_pool": dev_in_pool, "test_queries": len(test_cands)})


if __name__ == "__main__":
    main()
