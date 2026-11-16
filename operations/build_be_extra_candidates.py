"""Extra cross-encoder candidates from a bi-encoder trial of operations/biencoder_trial.py.

Same rule as scripts/build_ce_extra_candidates.py (which is tied to the bert_top2 AWS run): for every DEV and test query,
the first K catalog items of the full-catalog bi-encoder order (mean vectors, dot product, ties by lower catalog position)
that are not in the top-100 the cross-encoder already scored. Only the encoder differs. The rule uses no labels and is the
same for DEV and test; DEV labels are read only for the recorded check. The scored top-100 is read back from the base
folder instead of being rebuilt, and the train arrays are copied unchanged (a score-only trial does not read them).

  PYTHONPATH=src .venv-rerank/bin/python operations/build_be_extra_candidates.py --data-dir ../project_release \
    --baseline runs/bm25_baseline_20261028 --tokens prepared/tokens_20261102_clean --base prepared/ce_20261106_d100 \
    --features runs/kaggle_be_s1_20261115_raw/runs/balanced256_top4/features --encoder balanced256_top4 \
    --previous prepared/ce_20261107_bert_extra100 --extra 50 --output prepared/ce_20261115_b256top4_extra50
"""

import argparse
from pathlib import Path
import shutil

import numpy as np

from reviewmatch.artifacts import read_json, source_fingerprint, write_json
from reviewmatch.ce_fusion import bi_encoder_extras, verified_preparation
from reviewmatch.data import sha256_file
from reviewmatch.preparation import load_frozen
from reviewmatch.token_cache import verify_tokens

COPIED = ("train_query_rows.npy", "train_gold_rows.npy", "train_negative_pool.npy", "dev_query_rows.npy", "dev_gold_rows.npy", "test_query_rows.npy")


def load_features(folder, group):
    manifest = read_json(folder / group / "manifest.json")
    path = folder / group / "mean.npy"
    if not manifest.get("complete") or sha256_file(path) != manifest["artifact_sha256"]["mean.npy"]:
        raise ValueError(f"Bi-encoder {group} features are incomplete or changed")
    return np.load(path, allow_pickle=False).astype(np.float32), manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--baseline", required=True)
    parser.add_argument("--tokens", type=Path, required=True)
    parser.add_argument("--base", type=Path, required=True, help="cross-encoder inputs whose top-100 candidates were scored")
    parser.add_argument("--features", type=Path, required=True, help="features folder of one biencoder_trial run")
    parser.add_argument("--encoder", required=True, help="trial name recorded in the manifest")
    parser.add_argument("--previous", type=Path, help="earlier extra-candidate folder, for the recorded overlap only")
    parser.add_argument("--extra", type=int, default=50)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    base = verified_preparation(args.base)
    if base.get("kind") != "cross_encoder_inputs":
        raise ValueError("The base folder must be the scored cross-encoder inputs")
    dataset, _, _, validation = load_frozen(args.data_dir, args.baseline)
    tokens = verify_tokens(args.tokens)
    if tokens["cache_identity"] != base["token_cache_identity"] or tokens["dataset"] != dataset.manifest():
        raise ValueError("Token cache differs from the one the base inputs use")
    item_ids = [item["item_id"] for item in dataset.catalog]
    token_row = {cid: i for i, cid in enumerate(tokens["catalog_ids"])}
    to_token = np.asarray([token_row[cid] for cid in item_ids], dtype=np.int64)
    from_token = np.empty(len(to_token), dtype=np.int64)
    from_token[to_token] = np.arange(len(to_token))

    catalog, catalog_manifest = load_features(args.features, "catalog")
    queries, query_manifest = load_features(args.features, "queries")
    feature_ids = read_json(args.features / "queries" / "query_ids.json")
    if len(catalog) != len(item_ids) or len(feature_ids) != len(queries) or len(set(feature_ids)) != len(feature_ids):
        raise ValueError("Bi-encoder features do not match the catalog or their query IDs")
    catalog = catalog[to_token]  # the trial encodes the catalog in token-cache order
    feature_row = {qid: i for i, qid in enumerate(feature_ids)}
    sets = {"dev": validation, "test": dataset.test}
    positions = {cid: i for i, cid in enumerate(item_ids)}
    previous = verified_preparation(args.previous) if args.previous else None

    args.output.mkdir(parents=True, exist_ok=False)
    arrays, checks = {}, {}
    for key, rows in sets.items():
        ids = [row["query_id"] for row in rows]
        if [tokens["query_ids"][i] for i in np.load(args.base / f"{key}_query_rows.npy")] != ids:
            raise ValueError(f"Base {key} query rows are not in the frozen query order")
        scored = from_token[np.load(args.base / f"{key}_candidate_rows.npy").astype(np.int64)]
        extras = bi_encoder_extras(queries[[feature_row[qid] for qid in ids]], catalog, scored, args.extra)
        if any(len(set(row.tolist())) != args.extra for row in extras) or any(np.isin(extras[i], scored[i]).any() for i in range(len(extras))):
            raise ValueError("Extra candidates repeat within a query or overlap the scored candidates")
        arrays[f"{key}_candidate_rows"] = to_token[extras].astype(np.int32)
        checks[key] = {"queries": len(ids)}
        if previous:
            old = np.load(args.previous / f"{key}_candidate_rows.npy")[:, :args.extra]
            checks[key]["pairs_also_in_previous_first_k"] = int(sum(np.isin(arrays[f"{key}_candidate_rows"][i], old[i]).sum() for i in range(len(old))))
        if key == "dev":
            gold = np.asarray([positions[row["item_id"]] for row in rows])
            if not np.array_equal(to_token[gold], np.load(args.base / "dev_gold_rows.npy")):
                raise ValueError("Base DEV gold rows differ from the frozen labels")
            in_scored = (scored == gold[:, None]).any(axis=1)
            added = {k: int((extras[:, :k] == gold[:, None]).any(axis=1).sum()) for k in sorted({25, args.extra})}
            checks[key].update({"gold_in_scored_top": int(in_scored.sum()), "gold_added_by_first_k_extras": added, "gold_in_union": int(in_scored.sum()) + added[args.extra]})

    for name, value in arrays.items():
        np.save(args.output / f"{name}.npy", value, allow_pickle=False)
    for name in COPIED:
        shutil.copyfile(args.base / name, args.output / name)
    files = {name: sha256_file(args.output / name) for name in sorted([f"{n}.npy" for n in arrays] + list(COPIED))}
    if any(files[name] != base["artifact_sha256"][name] for name in COPIED):
        raise ValueError("Copied arrays differ from the base folder")
    write_json(args.output / "preparation_manifest.json", {
        "complete": True, "kind": "cross_encoder_extra_candidates", "data": dataset.manifest(), "token_cache_identity": tokens["cache_identity"],
        "candidate_depth": args.extra, "negative_pool": base["negative_pool"], "dense_weight": base["dense_weight"],
        "rule": f"first {args.extra} items of the full-catalog bi-encoder order ({args.encoder} mean, dot product, ties by lower catalog position) not in the scored S5-dense top-{base['candidate_depth']}",
        "sources": {"base_preparation_manifest_sha256": sha256_file(args.base / "preparation_manifest.json"), "encoder": args.encoder,
                    "feature_sha256": {"catalog/mean.npy": catalog_manifest["artifact_sha256"]["mean.npy"], "queries/mean.npy": query_manifest["artifact_sha256"]["mean.npy"],
                                       "queries/query_ids.json": sha256_file(args.features / "queries" / "query_ids.json")},
                    "feature_binding": catalog_manifest["binding"], "source_fingerprint": source_fingerprint()["sha256"], "builder": "operations/build_be_extra_candidates.py"},
        "counts": {name.removesuffix(".npy"): list(np.load(args.output / name, mmap_mode="r").shape) for name in files}, "dev_checks": checks["dev"], "test_checks": checks["test"],
        "train_arrays": "copied unchanged from the base folder; a score-only trial does not read them",
        "privacy": "Index arrays derived from the course data and DEV labels; keep private, never commit or send to an LLM",
        "artifact_sha256": files,
    })
    print({"output": str(args.output), **checks})


if __name__ == "__main__":
    main()
