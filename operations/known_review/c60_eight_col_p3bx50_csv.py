"""8-column known-review CSV on a ranker whose DeBERTa first-window block also covers the extra 50 candidates.

DOES NOT SUBMIT. Two changes from c52_no_prior_9col_csv.py (both pre-registered in
runs/eight_col_slot_20261218_54lWcQ/protocol.md and runs/p3b_extra50_8col_dev_20261218_yKlilK/protocol.md):
  1. the `known` column (candidate is a train_gold item) is dropped: 8 columns;
  2. the 23-feature inner5 ranker is refit with DeBERTa first-window scores on the 50 RoBERTa-bi-encoder candidates.
Everything else follows c52: S1 = 0.50 design, review TF-IDF fit on labeled train_gold reviews, no test offset,
fixed CSLS (k=10, 0.35, median) with the test score bank. No leaderboard score, no test-overlap estimate.

Run from the project root:
  .venv-rerank/bin/python operations/known_review/c60_eight_col_p3bx50_csv.py \
      --p3b-extra50-test runs/<kaggle run>/test_extra50_scores_19858x50.npy --out runs/<fresh run id>
"""
import argparse
import gc
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "operations" / "known_review"), str(ROOT / "operations"), str(ROOT / "src")]

import c52_no_prior_9col_csv as c52  # noqa: E402
import eval_p4_ranker_precheck as pre  # noqa: E402
from build_p3_final_submission import (  # noqa: E402
    DIST_LARGE, M3_SCORES_NPZ, P3A_DEV, P3A_TEST, RETRIEVED_LARGE, batched_gather_dots, build_base8_200,
)
from build_p3b_test_topk import restore_150_from_topk  # noqa: E402
from ce_ensemble_check import triple  # noqa: E402
from eval_p3_gate import finite_triple  # noqa: E402
from hubness_rerank_probe import Bank  # noqa: E402
from kaggle_large_test_session import read  # noqa: E402
from reviewmatch.ce_fusion import STACK_FEATURES  # noqa: E402
from reviewmatch.lexical_rerank import labels_for  # noqa: E402
from reviewmatch.predictions import validate_prediction_file, write_predictions  # noqa: E402
from reviewmatch.preparation import load_frozen  # noqa: E402
import u50_feature_eval as evaluation  # noqa: E402
import u50_score_upgrade as base_builder  # noqa: E402

RELEASE = "../project_release"
SPLIT_RUN = "runs/bm25_baseline_20261028"
P3B_EXTRA50_DEV = ROOT / "runs/kaggle_p4_dev_gates_20261204_retrieved/p1_dev_extra50_scores_4000x50.npy"
DEV_GATE_RUN = ROOT / "runs/p3b_extra50_8col_dev_20261218_yKlilK"
A8_CSV = ROOT / "runs/eight_col_slot_20261218_54lWcQ/a8/2024320196_final.csv"
EXPECTED_DEV_EIGHT = (3346, 3363)
RANKER_SEED = 42
KNOWN_COLUMN = 1
EIGHT = [i for i in range(len(c52.NAMES)) if i != KNOWN_COLUMN]
NAMES8 = [c52.NAMES[i] for i in EIGHT]
CSV_NAME = "2024320196_final.csv"


def say(tag, obj):
    print("C60", tag, json.dumps(obj, ensure_ascii=False), flush=True)


def scatter(scores, cols, rows):
    out = np.full((rows, 200), np.nan, dtype=np.float64)
    out[np.arange(rows)[:, None], cols] = scores
    return out


def build_features(p3b_extra50_test):
    """Same assembly as eval_p4_ranker_precheck.main; only the p3b block's last 50 columns are filled."""
    context = evaluation.load_u50(RELEASE, SPLIT_RUN, "experiments/u50_feature_eval.json")
    large_dev_feat, large_names = evaluation.read_features("runs/ce_large_ensemble_s7_20261125/add_large_s7.npz", context)
    large_dev_raw = large_dev_feat[:, :, 0].astype(np.float64)
    plan_large = read(DIST_LARGE / "plan.json")
    bound = base_builder.bind_inputs(context["plan"], context["dataset"])
    bound["plan_screen"] = context["plan"]["screen"]
    gold, fold_of, method, dev_cand_150 = context["gold"], context["fold_of"], context["method"], context["candidates"]
    dev_signals = base_builder.load_split(bound, "dev", context["dev"])
    test_signals = base_builder.load_split(bound, "test", context["dataset"].test)
    test_qids = list(test_signals["query_ids"])
    del context
    gc.collect()
    test_prebuilt = base_builder.build_candidates(test_signals, bound["plan_screen"])
    dev_extra50 = np.load(pre.A2_EXTRA_DIR / "dev_extra50_rows.npy", allow_pickle=False)
    test_extra50 = np.load(pre.A2_EXTRA_DIR / "test_extra50_rows.npy", allow_pickle=False)
    dev_c, base8_dev = build_base8_200(dev_signals, bound, "dev", dev_extra50)
    del dev_signals
    gc.collect()
    test_c, base8_test = build_base8_200(test_signals, bound, "test", test_extra50, prebuilt=test_prebuilt)
    del test_signals, test_prebuilt, bound
    gc.collect()

    pieces = [np.load(RETRIEVED_LARGE / "scores" / f"g{g}" / "test" / "scores.npy", allow_pickle=False)
              for g in range(len(plan_large["parts"]))]
    large_dev_mat = np.concatenate([large_dev_raw, np.full((4000, 50), np.nan)], axis=1)
    large_test_mat = np.concatenate([np.concatenate(pieces, axis=1).astype(np.float64), np.full((19858, 50), np.nan)], axis=1)
    p3a_dev_mat = np.concatenate([np.load(P3A_DEV, allow_pickle=False).astype(np.float64),
                                  np.load(pre.A2_P3A_DEV, allow_pickle=False).astype(np.float64)], axis=1)
    p3a_test_mat = np.concatenate([np.load(P3A_TEST, allow_pickle=False).astype(np.float64),
                                   np.load(pre.A2_P3A_TEST, allow_pickle=False).astype(np.float64)], axis=1)

    p3b_dev_150 = np.load(pre.P3B_DEV, allow_pickle=False).astype(np.float64)
    with np.load(M3_SCORES_NPZ, allow_pickle=False) as m3_cache:
        m3_dev_s = m3_cache["dev_scores"].astype(np.float64)
    m3_scaled = np.empty_like(m3_dev_s)
    for f in np.unique(fold_of):
        rows = np.flatnonzero(fold_of == f)
        m3_scaled[rows] = m3_dev_s[rows] / m3_dev_s[rows].std()
    topk_cols = np.argsort(-Bank(m3_scaled, dev_cand_150).csls(k=3, lam=0.35, pad="median"), axis=1, kind="stable")[:, :100]
    mask100 = np.zeros_like(m3_dev_s, dtype=bool)
    mask100[np.arange(len(m3_dev_s))[:, None], topk_cols] = True
    p3b_extra_dev = np.load(P3B_EXTRA50_DEV, allow_pickle=False).astype(np.float64)
    p3b_extra_test = np.load(p3b_extra50_test, allow_pickle=False).astype(np.float64)
    assert p3b_extra_dev.shape == (4000, 50) and p3b_extra_test.shape == (19858, 50)
    assert np.isfinite(p3b_extra_dev).all() and np.isfinite(p3b_extra_test).all()
    p3b_dev_mat = np.concatenate([np.where(mask100, p3b_dev_150, np.nan), p3b_extra_dev], axis=1)
    raw_tk = np.load(pre.P3B_TEST_K100, allow_pickle=False)
    orig_c = np.load(pre.P3B_ORIG_COLS, allow_pickle=False)[:, : raw_tk.shape[1]]
    p3b_test_mat = np.concatenate([restore_150_from_topk(raw_tk, orig_c, width=150).astype(np.float64), p3b_extra_test], axis=1)

    cat_m = np.load(pre.A2_EXTRA_DIR / "catalog_mean.npy", allow_pickle=False)
    p3c_dev_mat = batched_gather_dots(np.load(pre.A2_EXTRA_DIR / "dev_mean.npy", allow_pickle=False), cat_m, dev_c)
    p3c_test_mat = batched_gather_dots(np.load(pre.A2_EXTRA_DIR / "test_mean.npy", allow_pickle=False), cat_m, test_c)
    del cat_m
    w2_dev_mat = scatter(np.load(pre.W2_DEV_SCORES, allow_pickle=False).astype(np.float64),
                         np.load(pre.W2_DEV_COLS, allow_pickle=False).astype(np.int64), 4000)
    w2_test_mat = scatter(np.load(pre.W2_TEST_SCORES, allow_pickle=False).astype(np.float64),
                          np.load(pre.W2_TEST_COLS, allow_pickle=False).astype(np.int64), 19858)

    def assemble(base8, large, p3a, p3b, p3c, w2):
        return np.concatenate([
            base8,
            np.stack(finite_triple(large), axis=2).astype(np.float32),
            np.stack(triple(p3a), axis=2).astype(np.float32),
            np.stack(finite_triple(p3b), axis=2).astype(np.float32),
            np.stack(triple(p3c), axis=2).astype(np.float32),
            np.stack(finite_triple(w2), axis=2).astype(np.float32),
        ], axis=2)

    names = tuple(list(STACK_FEATURES) + list(large_names) + ["p3a_score", "p3a_rank", "p3a_gap"]
                  + ["p3b_score", "p3b_rank", "p3b_gap"] + ["p3c_dense_score", "p3c_dense_rank", "p3c_dense_gap"]
                  + ["p3b_w2_score", "p3b_w2_rank", "p3b_w2_gap"])
    return {"dev_x": assemble(base8_dev, large_dev_mat, p3a_dev_mat, p3b_dev_mat, p3c_dev_mat, w2_dev_mat),
            "test_x": assemble(base8_test, large_test_mat, p3a_test_mat, p3b_test_mat, p3c_test_mat, w2_test_mat),
            "names": names, "labels": labels_for(dev_c, gold), "dev_c": dev_c.astype(np.int64),
            "test_c": test_c.astype(np.int64), "gold": np.asarray(gold), "fold_of": np.asarray(fold_of), "method": method,
            "test_qids": test_qids}


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--p3b-extra50-test", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    out = args.out.resolve()
    assert out.is_dir() and not (out / CSV_NAME).exists()
    extra_sha = c52.sha256(args.p3b_extra50_test)

    feats = build_features(args.p3b_extra50_test)
    cands, test_c, gold, fold = feats["dev_c"], feats["test_c"], feats["gold"], feats["fold_of"]
    assert feats["dev_x"].shape == (4000, 200, 23) and feats["test_x"].shape == (19858, 200, 23)
    dev_scores, per_fold_test, iters = pre.fit_inner5_bagging(feats["method"], feats["dev_x"], feats["test_x"],
                                                              feats["labels"], fold, feats["names"], RANKER_SEED)
    gate_scores = np.load(DEV_GATE_RUN / "ranker_dev_scores_C.npy")
    ranker_check = {"max_abs_diff_vs_dev_gate_run": float(np.abs(dev_scores - gate_scores).max()),
                    "best_iterations_mean": float(np.mean(iters))}
    say("RANKER", ranker_check)
    assert ranker_check["max_abs_diff_vs_dev_gate_run"] == 0.0, "DEV 관문 실행과 랭커 점수가 다르다"
    np.savez(out / "ranker_scores.npz", dev_scores=dev_scores, test_scores=per_fold_test.astype(np.float32))
    test_mean = per_fold_test.mean(0)
    del feats["dev_x"], feats["test_x"], per_fold_test
    gc.collect()

    # ---- 8 columns: c52's S1 split, TF-IDF and folds ----
    dataset, _split, training, dev = load_frozen(RELEASE, SPLIT_RUN)
    catalog_ids = [c["item_id"] for c in dataset.catalog]
    pos = {item: i for i, item in enumerate(catalog_ids)}
    n_items = len(catalog_ids)
    assert np.array_equal(np.array([pos[r["item_id"]] for r in dev]), gold)
    assert feats["test_qids"] == [r["query_id"] for r in dataset.test]
    tr_item = np.array([pos[r["item_id"]] for r in training])
    labels = cands == gold[:, None]
    inpool = labels.any(1)
    rng = np.random.default_rng(42)
    perm_dev = [rng.permutation(5) for _ in dev]
    draw = rng.random(len(dev))
    perm_tr = [rng.permutation(5)[:2] for _ in training]
    known_gold = draw < c52.S1_RATIO
    split_a = [[r["reviews"][i] for i in p[:3]] for r, p in zip(dev, perm_dev)]
    split_b = [[r["reviews"][i] for i in p[3:]] for r, p in zip(dev, perm_dev)]
    tr2 = [[r["reviews"][i] for i in p] for r, p in zip(training, perm_tr)]
    vec = TfidfVectorizer(sublinear_tf=True, ngram_range=(1, 2), min_df=2, max_df=0.5, stop_words="english", dtype=np.float32)
    vec.fit([c52.join(r["reviews"]) for r in training] + [c52.join(r["reviews"]) for r in dev])  # no test documents
    xa, xb, xt2 = (vec.transform([c52.join(g) for g in grp]).tocsr() for grp in (split_a, split_b, tr2))
    kq = np.flatnonzero(known_gold)
    dev_bank = [(tr_item, xt2, c52.summary(tr2), c52.seconds(tr2)),
                (gold[kq], xb[kq], c52.summary(split_b)[kq], c52.seconds(split_b)[kq])]
    known, rr, tg, rg, nt = c52.evidence(xa, c52.summary(split_a), c52.seconds(split_a), cands, dev_bank, n_items)
    x_dev = c52.design((dev_scores / dev_scores.std()).astype(np.float32), known, rr, tg, rg, nt)[:, :, EIGHT]
    sc = np.zeros(cands.shape)
    for f in np.unique(fold):
        sc[fold == f] = x_dev[fold == f] @ c52.fit(x_dev, labels, (fold != f) & inpool)
    eight = np.stack([(c52.top10(sc, cands) == gold[:, None]).any(1), (c52.top10(c52.csls(sc, cands), cands) == gold[:, None]).any(1)])
    say("DEV_EIGHT_NESTED", [int(h.sum()) for h in eight])
    assert tuple(int(h.sum()) for h in eight) == EXPECTED_DEV_EIGHT, eight.sum(1)
    with np.load(DEV_GATE_RUN / "dev_hits.npz") as z:
        assert np.array_equal(z["pre_C8"], eight[0]) and np.array_equal(z["post_C8"], eight[1])
    w_full = c52.fit(x_dev, labels, inpool)
    say("WEIGHTS_FULL_DEV", dict(zip(NAMES8, np.round(w_full, 4).tolist())))
    del xa, xb, xt2, dev_bank, rr, tg, rg, nt, x_dev
    gc.collect()

    # ---- test: known docs = train_gold items (5 reviews), query = test 5 reviews, no offset, CSLS ----
    groups_tr, groups_dev, groups_test = ([r["reviews"] for r in part] for part in (training, dev, dataset.test))
    xt5, xd5, xq5 = (vec.transform([c52.join(g) for g in grp]).tocsr() for grp in (groups_tr, groups_dev, groups_test))
    test_bank = [(tr_item, xt5, c52.summary(groups_tr), c52.seconds(groups_tr)),
                 (gold, xd5, c52.summary(groups_dev), c52.seconds(groups_dev))]
    tk, trr, ttg, trg, tnt = c52.evidence(xq5, c52.summary(groups_test), c52.seconds(groups_test), test_c, test_bank, n_items)
    x_test = c52.design((test_mean / test_mean.std()).astype(np.float32), tk, trr, ttg, trg, tnt)[:, :, EIGHT]
    top = c52.top10(c52.csls(x_test @ w_full, test_c), test_c)
    csv_path = out / CSV_NAME
    write_predictions(csv_path, feats["test_qids"], [[catalog_ids[i] for i in row] for row in top], catalog_ids)
    validate_prediction_file(csv_path, feats["test_qids"], catalog_ids)
    csv_sha = c52.sha256(csv_path)
    (out / f"{CSV_NAME}.sha256").write_text(f"{csv_sha}  {CSV_NAME}\n")
    extra_set = [set(row) for row in test_c[:, 150:]]
    compare = {"extra_items_in_top10_mean": float(np.mean([len(set(row) & extra) for row, extra in zip(top, extra_set)]))}
    if A8_CSV.exists():
        qids, other = c52.read_top10(A8_CSV, pos)
        assert qids == feats["test_qids"]
        overlap = np.array([len(set(a) & set(b)) for a, b in zip(top, other)])
        compare["vs_a8_9f9f97ac"] = {"mean_top10_overlap": round(float(overlap.mean()), 3),
                                     "rows_identical_set": int((overlap == 10).sum())}
    say("CSV", {"sha256": csv_sha, "rows": len(top), **compare})
    np.savez(out / "dev_nested_hits.npz", eight=eight, known_gold=known_gold, w_full=w_full)
    (out / "summary.json").write_text(json.dumps({
        "csv_sha256": csv_sha, "dev_eight_nested_pre_post": [int(h.sum()) for h in eight],
        "weights_full_dev": dict(zip(NAMES8, w_full.tolist())), "ranker": ranker_check, "compare": compare,
        "inputs": {"p3b_extra50_test": extra_sha, "p3b_extra50_dev": c52.sha256(P3B_EXTRA50_DEV), "s1_ratio": c52.S1_RATIO,
                   "csls": list(c52.CSLS_ARGS), "ranker_seed": RANKER_SEED},
        "submitted": False}, ensure_ascii=False, indent=2))
    print("C60DONE", flush=True)


if __name__ == "__main__":
    main()
