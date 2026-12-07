"""Build M3+CSLS-reordered Test candidate matrix and column-index map for P3-B top-K Test scoring (S0-4).

Uses ONLY saved Test scores (runs/hubness_rerank_20261129/scores.npz, zero labels): averages the 5 fold
rankers' Test scores, divides by global Test std, applies CSLS(k=3, lam=0.35, pad="median"), and reorders
each query's 150 candidates descending so columns 0..K-1 are the exact M3+CSLS top-K.
Verifies that columns 0..9 reproduce the 0.75073 M3+CSLS CSV (db6f596b...) on all 19,858 rows.

  PYTHONPATH=src .venv-rerank/bin/python operations/build_p3b_test_topk.py \
      --output runs/p3b_test_topk_order_20261202
"""

import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "operations"))
sys.path.insert(0, str(ROOT / "src"))

from hubness_rerank_probe import Bank  # noqa: E402
from reviewmatch.artifacts import write_json  # noqa: E402
from reviewmatch.preparation import load_frozen  # noqa: E402

EXPECTED_M3_CSLS_CSV_SHA = "db6f596b1ba96d0ecf3553806e0d9ff7e94c89f990519e5f6d4d9646fbc0fa13"


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def restore_150_from_topk(topk_scores, orig_cols, width=150):
    """Map (N, K) top-K scores back into the frozen (N, 150) candidate column order with NaN outside top-K."""
    topk_scores = np.asarray(topk_scores, dtype=np.float32)
    orig_cols = np.asarray(orig_cols, dtype=np.int64)
    if topk_scores.shape != orig_cols.shape:
        raise ValueError(f"Shape mismatch: scores {topk_scores.shape} vs orig_cols {orig_cols.shape}")
    out = np.full((len(topk_scores), width), np.nan, dtype=np.float32)
    rows = np.arange(len(topk_scores))[:, None]
    out[rows, orig_cols] = topk_scores
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--scores-npz", type=Path, default=Path("runs/hubness_rerank_20261129/scores.npz"))
    parser.add_argument("--prepared-deberta", type=Path, default=Path("prepared/ce_deberta_20261201_d150"))
    parser.add_argument("--m3-csls-csv", type=Path, default=Path("submissions/candidates_20261129/m3_csls/2024320196_final.csv"))
    parser.add_argument("--data-dir", type=Path, default=Path("../project_release"))
    parser.add_argument("--baseline", type=Path, default=Path("runs/bm25_baseline_20261028"))
    parser.add_argument("--top-k", type=int, default=None, help="Optional K to also export sliced (19858, K) arrays")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    started = time.time()
    csv_sha = sha(args.m3_csls_csv)
    if csv_sha != EXPECTED_M3_CSLS_CSV_SHA:
        raise ValueError(f"M3+CSLS reference CSV SHA mismatch: {csv_sha} != {EXPECTED_M3_CSLS_CSV_SHA}")

    with np.load(args.scores_npz, allow_pickle=False) as saved:
        test_scores = saved["test_scores"].astype(np.float64)
        test_cand = saved["test_candidates"].astype(np.int64)
    if test_scores.shape != (5, 19858, 150) or test_cand.shape != (19858, 150):
        raise ValueError(f"Unexpected shapes: test_scores={test_scores.shape}, test_cand={test_cand.shape}")

    deberta_cand = np.load(args.prepared_deberta / "test_candidate_rows.npy", allow_pickle=False).astype(np.int64)
    if not np.array_equal(test_cand, deberta_cand):
        raise ValueError("test_candidates in scores.npz does not match prepared/ce_deberta_20261201_d150/test_candidate_rows.npy")

    mean_test = test_scores.mean(axis=0)
    csls_scores = Bank(mean_test / mean_test.std(), test_cand).csls(k=3, lam=0.35, pad="median")
    col_order = np.argsort(-csls_scores, axis=1, kind="stable").astype(np.int32)
    reordered = np.take_along_axis(test_cand, col_order, axis=1).astype(np.int64)

    # Strict verification: top-10 must match 0.75073 M3+CSLS CSV on all 19,858 rows
    dataset, _, _, _ = load_frozen(str(args.data_dir), str(args.baseline))
    item_ids = [row["item_id"] for row in dataset.catalog]
    test_qids = [row["query_id"] for row in dataset.test]
    positions = {item: i for i, item in enumerate(item_ids)}
    with args.m3_csls_csv.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.reader(handle))
    if len(rows) - 1 != 19858 or [r[0] for r in rows[1:]] != test_qids:
        raise ValueError("Reference CSV query order mismatch")
    ref_top10 = np.asarray([[positions[x] for x in r[1:11]] for r in rows[1:]], dtype=np.int64)
    exact_rows = int((reordered[:, :10] == ref_top10).all(axis=1).sum())
    if exact_rows != 19858:
        raise ValueError(f"Top-10 mismatch vs 0.75073 CSV: matched {exact_rows}/19858 rows")

    # Round-trip bijection sanity check on row permutations
    for probe_i in (0, 100, 9999, 19857):
        assert sorted(col_order[probe_i].tolist()) == list(range(150))

    args.output.mkdir(parents=True, exist_ok=True)
    reordered_path = args.output / "reordered_test_candidates_19858x150.npy"
    col_order_path = args.output / "col_order_19858x150.npy"
    np.save(reordered_path, reordered, allow_pickle=False)
    np.save(col_order_path, col_order, allow_pickle=False)

    artifacts = {
        reordered_path.name: sha(reordered_path),
        col_order_path.name: sha(col_order_path),
    }
    if args.top_k is not None:
        if not (1 <= args.top_k <= 150):
            raise ValueError(f"--top-k must be in 1..150, got {args.top_k}")
        tk_cand_path = args.output / f"test_top{args.top_k}_candidates.npy"
        tk_cols_path = args.output / f"test_top{args.top_k}_orig_cols.npy"
        np.save(tk_cand_path, reordered[:, : args.top_k], allow_pickle=False)
        np.save(tk_cols_path, col_order[:, : args.top_k], allow_pickle=False)
        artifacts[tk_cand_path.name] = sha(tk_cand_path)
        artifacts[tk_cols_path.name] = sha(tk_cols_path)

    manifest = {
        "scores_npz": str(args.scores_npz),
        "scores_npz_sha256": sha(args.scores_npz),
        "m3_csls_csv_sha256": csv_sha,
        "csls_params": {"k": 3, "lam": 0.35, "pad": "median"},
        "exact_top10_rows_matched_vs_075073": exact_rows,
        "total_test_queries": 19858,
        "top_k": args.top_k,
        "artifacts_sha256": artifacts,
        "elapsed_seconds": round(time.time() - started, 2),
    }
    write_json(args.output / "manifest.json", manifest)
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
