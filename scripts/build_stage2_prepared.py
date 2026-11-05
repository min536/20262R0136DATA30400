import argparse
import json
import shutil
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from reviewmatch.artifacts import read_json, write_json  # noqa: E402
from reviewmatch.data import sha256_file  # noqa: E402


COPIED = ("data_manifest.json", "split.json", "query_ids.json", "catalog_ids.json", "validation_gold.json", "cpu_trials.json")


def main():
    parser = argparse.ArgumentParser(description="Rebuild queue preparation inputs with Stage 1 lexical candidates (BM25 top-100 for fusion and one hard negative per training pair)")
    parser.add_argument("--base", type=Path, required=True, help="Existing preparation directory (kept unchanged)")
    parser.add_argument("--stage1-run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    base, run, output = args.base, args.stage1_run, args.output
    if read_json(run / "summary.json").get("state") != "complete":
        raise SystemExit("Stage 1 run is not complete")
    base_manifest = read_json(base / "preparation_manifest.json")
    for name, expected in base_manifest["artifact_sha256"].items():
        if sha256_file(base / name) != expected:
            raise SystemExit(f"Base preparation artifact changed: {name}")
    query_ids = read_json(base / "query_ids.json")
    catalog_ids = read_json(base / "catalog_ids.json")
    split = read_json(base / "split.json")
    gold = read_json(base / "validation_gold.json")
    old_pairs = np.load(base / "train_pairs.npy", allow_pickle=False)

    position = {qid: i for i, qid in enumerate(query_ids)}
    top100 = np.full((len(query_ids), 100), -1, dtype=np.int64)
    filled = np.zeros(len(query_ids), dtype=bool)
    exports = {}
    for name in ("train", "validation", "test"):
        ids = read_json(run / f"candidates_{name}_query_ids.json")
        rows = np.load(run / f"candidates_top200_{name}.npy", allow_pickle=False)
        if rows.shape != (len(ids), 200):
            raise SystemExit(f"Unexpected candidate shape for {name}")
        target = np.asarray([position[qid] for qid in ids])
        if filled[target].any():
            raise SystemExit("A query appears in more than one candidate export")
        top100[target] = rows[:, :100]
        filled[target] = True
        exports[name] = (ids, rows)
    if not filled.all():
        raise SystemExit("Stage 1 candidates do not cover every preparation query")
    if (top100 < 0).any() or (top100 >= len(catalog_ids)).any():
        raise SystemExit("Candidate index outside the catalog")

    if split["train_query_ids"] != exports["train"][0]:
        raise SystemExit("Training candidate order differs from the frozen split")
    train_rows = exports["train"][1]
    pairs = []
    for row_number, (query, positive, _) in enumerate(old_pairs.tolist()):
        if query_ids[query] != exports["train"][0][row_number]:
            raise SystemExit("Training pair order differs from the Stage 1 export")
        negative = next(int(value) for value in train_rows[row_number] if value != positive)
        pairs.append((query, positive, negative))
    pairs = np.asarray(pairs, dtype=np.int32)

    catalog_position = {item: i for i, item in enumerate(catalog_ids)}
    validation_positions = [position[qid] for qid in split["validation_query_ids"]]
    validation_hits = int(sum(catalog_position[gold[qid]] in top100[pos] for qid, pos in zip(split["validation_query_ids"], validation_positions)))

    output.mkdir(parents=True, exist_ok=False)
    for name in COPIED:
        shutil.copy2(base / name, output / name)
    shutil.copytree(base / "audit", output / "audit")
    base_dtype = np.load(base / "bm25_top100.npy", mmap_mode="r", allow_pickle=False).dtype
    np.save(output / "bm25_top100.npy", top100.astype(base_dtype), allow_pickle=False)
    np.save(output / "train_pairs.npy", pairs, allow_pickle=False)
    stage1 = read_json(run / "summary.json")
    write_json(output / "lexical_source.json", {
        "stage1_run": run.name,
        "selected": stage1["selected"],
        "stage1_inputs_source_sha256": read_json(run / "inputs.json")["source"]["sha256"],
        "candidate_artifact_sha256": read_json(run / "export_check.json")["artifact_sha256"],
        "base_preparation": base.name,
        "base_manifest_sha256": sha256_file(base / "preparation_manifest.json"),
        "validation_candidate_hits_at_100": validation_hits,
        "validation_candidate_recall_at_100": validation_hits / len(validation_positions),
        "train_negatives_changed": int((pairs[:, 2] != old_pairs[:, 2]).sum()),
        "train_negative_equals_positive": int((pairs[:, 2] == pairs[:, 1]).sum()),
        "note": "bm25_top100.npy and train_pairs.npy come from the Stage 1 BM25F setting; other files are copied unchanged from the base preparation.",
    })
    checksums = {path.name: sha256_file(path) for path in output.iterdir() if path.is_file()}
    manifest = {**base_manifest, "artifact_sha256": checksums, "train_pairs": len(pairs), "candidate_k": int(top100.shape[1]), "lexical_source": "lexical_source.json"}
    write_json(output / "preparation_manifest.json", manifest)
    print(json.dumps({"output": str(output), "validation_candidate_recall_at_100": validation_hits / len(validation_positions), "train_negatives_changed": int((pairs[:, 2] != old_pairs[:, 2]).sum())}))


if __name__ == "__main__":
    main()
