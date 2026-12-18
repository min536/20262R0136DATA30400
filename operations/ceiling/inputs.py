"""Validated, pre-review ranker scores and immutable row bindings."""
from __future__ import annotations

import csv
import hashlib
import json
import random
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
RUNS = ROOT / "runs"
RELEASE = ROOT.parent / "project_release"
BIND = RUNS / "simcse_nli_kaggle_20261218_utXmOS" / "rows"
REF = RUNS / "ranker_p3bx50_csls_20261218_Hk3RzW"
SPLIT = RUNS / "bm25_baseline_20261028/split.json"
U50 = RUNS / "u50_eval_validation_20261110/baseline/u50_dev.npz"
EXTRA = RUNS / "p3c_extra_diag_20261202"
E_COLS = ROOT / "prepared/ce_20261205_electra_top50"
BASE_C = RUNS / "p3b_extra50_8col_dev_20261218_yKlilK/ranker_dev_scores_C.npy"
SOURCE = {
    "C": RUNS / "c60_eight_col_p3bx50_20261218_yfTdu5/ranker_scores.npz",
    "A": RUNS / "eval_p4_ranker_precheck_20261205/base23_inner5_seed42.npz",
    "E": RUNS / "eval_p4a_electra_r4_20261206_final/cand26_electra_inner5_r4_seed42.npz",
    "CE": RUNS / "electra_on_p3bx50_8col_dev_20261218_vxh9Ir/ranker_dev_scores_CE.npy",
    "D": RUNS / "p3b_full200_8col_dev_20261218_tLfRbz/ranker_dev_scores_D.npy",
    "CN": BIND.parent / "ranker_dev_scores_CN.npy",
    "CR": RUNS / "retromae_stage1_kaggle_20261218_Ax1KxL/ranker_dev_scores_CR.npy",
}
NAME = "2024320196_final.csv"
BASE_HASH = "9c590e769d23b9ebc28ec3b0d0f1e0139f1106694240df52aa356f1f053ddce4"
SEED = 42


def seed_all() -> None:
    random.seed(SEED)
    np.random.seed(SEED)


def sha(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def load(path: Path) -> dict | list:
    with path.open(encoding="utf-8") as stream:
        return json.load(stream)


def save(path: Path, data: object) -> None:
    with path.open("x", encoding="utf-8") as stream:
        json.dump(data, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write("\n")


def check(ok: bool, message: str) -> None:
    if not ok:
        raise ValueError(message)


def protocol(stem: str = "protocol") -> None:
    expected = (HERE / f"{stem}.sha256").read_text().strip().split()[0]
    check(expected == sha(HERE / f"{stem}.md"), f"changed protocol: {stem}")


def binding(mode: str) -> tuple:
    check(mode in ("dev", "test"), "invalid split")
    c = np.load(BIND / f"{mode}_c200.npy", allow_pickle=False)
    n = 4000 if mode == "dev" else 19858
    check(c.shape == (n, 200) and c.dtype.kind in "iu", "candidate shape")
    check(c.min() >= 0 and c.max() < 50000, "bad catalog index")
    check(np.all(np.diff(np.sort(c, axis=1), axis=1) > 0), "duplicate candidate")
    check(np.array_equal(c[:, 150:], np.load(EXTRA / f"{mode}_extra50_rows.npy")), "extra50")
    cols = np.load(E_COLS / f"{mode}_top50_cols.npy").astype(int)
    top = np.load(E_COLS / f"{mode}_candidate_rows.npy")
    check(np.array_equal(np.take_along_axis(c, cols, axis=1), top), "binding mismatch")
    expected = {
        "dev": "8715ceeaa1da7e63c6d5d1b27474f9ceaa2647859b5e58a7d9ddd53a336e27c4",
        "test": "2798fd0e03ac30b1a9b9e8bf16793bd4377af71e6831e4be9474225bc1003ebd",
    }
    check(hashlib.sha256(c.astype("<i8").tobytes()).hexdigest() == expected[mode],
          "unbound candidate rows")
    catalog = [d["item_id"] for d in load(RELEASE / "catalog.json")]
    check(len(set(catalog)) == len(catalog) == 50000, "catalog size")
    if mode == "test":
        qids = [r["query_id"] for r in load(RELEASE / "test_queries.json")]
        check(len(qids) == len(set(qids)) == n, "test qids")
        return c, catalog, qids
    split = load(SPLIT)
    qids = split["validation_query_ids"]
    gold_map = {d["query_id"]: d["item_id"] for d in load(RELEASE / "train_gold.json")}
    tr = split["train_query_ids"]
    check(len(set(qids)) == n and len(set(tr)) == 16000, "wrong split")
    check(set(qids) | set(tr) == set(gold_map), "split coverage")
    check(not {gold_map[q] for q in qids} & {gold_map[q] for q in tr}, "item overlap")
    pos = {item: i for i, item in enumerate(catalog)}
    gold = np.array([pos[gold_map[q]] for q in qids])
    with np.load(U50, allow_pickle=False) as data:
        check(data["query_ids"].tolist() == qids, "dev ids")
        check(np.array_equal(gold, data["gold"]), "dev gold order")
        check(np.array_equal(c[:, :150], data["candidates"]), "U50 candidates")
        folds = data["fold_of"]
    check(np.unique(folds).size == 5, "folds")
    return c, gold, folds, qids


def scores(key: str, mode: str = "dev") -> np.ndarray:
    path = SOURCE[key]
    if path.suffix == ".npz":
        with np.load(path, allow_pickle=False) as z:
            if mode == "dev":
                result = z["dev_scores"].astype(float)
            else:
                a = z["test_scores"]
                check(a.shape == (5, 19858, 200), f"bad score tensor: {key}")
                result = a.mean(0, dtype=np.float64)
    else:
        if mode == "dev":
            result = np.load(path, allow_pickle=False).astype(float)
        else:
            check(key == "CE", f"{key} test scores missing")
            result = np.load(HERE / "ce_test" / "mean.npy", allow_pickle=False)
    check(result.shape == (4000 if mode == "dev" else 19858, 200), "bad scores")
    check(np.isfinite(result).all() and result.std() > 0, "degenerate scores")
    if key == "C" and mode == "dev":
        check(np.array_equal(result, np.load(BASE_C)), "C differs from 23-feature gate")
    return result


def read_csv(path: Path, catalog: list, qids: list) -> np.ndarray:
    pos = {item: i for i, item in enumerate(catalog)}
    out = []
    with path.open(encoding="utf-8", newline="") as stream:
        reader = csv.reader(stream)
        check(next(reader) == ["query_id"] + [f"item_id_{i}" for i in range(1, 11)], "header")
        for row, query in zip(reader, qids, strict=True):
            check(len(row) == 11 and row[0] == query and len(set(row[1:])) == 10, "bad CSV")
            out.append([pos[item] for item in row[1:]])
    return np.array(out, dtype=np.int32)


def fingerprint() -> dict:
    files = [*SOURCE.values(), SPLIT, U50, BASE_C, REF / NAME]
    for mode in ["dev", "test"]:
        files.extend([BIND / f"{mode}_c200.npy", EXTRA / f"{mode}_extra50_rows.npy",
                      E_COLS / f"{mode}_top50_cols.npy", E_COLS / f"{mode}_candidate_rows.npy"])
    result = {str(p.relative_to(ROOT)): sha(p) for p in files}
    for key in ("catalog", "test_queries", "train_gold"):
        result[f"../project_release/{key}.json"] = sha(RELEASE / f"{key}.json")
    check(sha(REF / NAME) == BASE_HASH, "reference changed")
    check(sha(SOURCE["C"]) == load(REF / "summary.json")["scores_sha256"], "C provenance")
    return result
