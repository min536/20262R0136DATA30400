"""Build and fully validate the M3 + P3-A (RoBERTa-large) + CSLS candidate submission (CPU only, NO Kaggle submission).

Reproduces M3 baseline + P3-A 14-feature A_add_triple (DEV 2,925 pre-CSLS), runs the exact primary (DEV fold f + 19,858 Test)
and auxiliary (DEV-only) 5-fold nested CSLS evaluation over the fixed 31-point CSLS grid, applies the all-5-fold primary CSLS
selection to the mean 5-fold Test scores, and writes & validates runs/p3a_csls_candidate_20261202/2024320196_final.csv.
"""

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

from ce_ensemble_check import triple  # noqa: E402
from hubness_rerank_probe import Bank, gold_ranks, hub_stats  # noqa: E402
from kaggle_large_test_session import array_sha, read  # noqa: E402
from reviewmatch.artifacts import write_json  # noqa: E402
from reviewmatch.ce_fusion import STACK_FEATURES, ordered_ranks, union_features  # noqa: E402
from reviewmatch.lexical_rerank import predict  # noqa: E402
from reviewmatch.lexical_trials import paired_bootstrap  # noqa: E402
from reviewmatch.predictions import validate_prediction_file, write_predictions  # noqa: E402
import u50_feature_eval as evaluation  # noqa: E402
import u50_score_upgrade as base  # noqa: E402


OUT = ROOT / "runs/p3a_csls_candidate_20261202"
P3A_DEV = ROOT / "runs/aws_p3a_roberta_20261201_retrieved/final_project/runs/aws_p3a_roberta_20261201/results/p3a_roberta_large_q256/dev/scores.npy"
P3A_TEST = ROOT / "runs/kaggle_p3a_roberta_test_20261202_retrieved/test_scores_19858x150.npy"
DIST_LARGE = ROOT / "dist/kaggle_large_seed7_test_20261125"
RETRIEVED_LARGE = ROOT / "runs/kaggle_large_seed7_test_20261125_retrieved"
M3_CSLS_CSV = ROOT / "submissions/candidates_20261129/m3_csls/2024320196_final.csv"

EXPECTED_P3A_DEV_SHA = "1bf9093de7cb4f22498ac9de26544b1ad90594b80e309822c4f147d23b6297ec"
EXPECTED_P3A_TEST_SHA = "0bc1e54b60a3b75546e220a19d24f94885edd2fb8809ced257e93c1d293af0c9"

CSLS_GRID = [("identity", {})] + [
    ("csls", {"k": k, "lam": lam, "pad": pad})
    for k in (1, 3, 10)
    for lam in (0.1, 0.2, 0.35, 0.5, 0.75)
    for pad in ("median", "p10")
]
RESAMPLES, BOOT_SEED = 10000, 42


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main():
    started = time.time()
    OUT.mkdir(parents=True, exist_ok=True)

    p3a_dev_sha = sha(P3A_DEV)
    p3a_test_sha = sha(P3A_TEST)
    assert p3a_dev_sha == EXPECTED_P3A_DEV_SHA, p3a_dev_sha
    assert p3a_test_sha == EXPECTED_P3A_TEST_SHA, p3a_test_sha

    # 1. Load frozen U50/M3 DEV context & reproduce M3 baseline
    context = evaluation.load_u50("../project_release", "runs/bm25_baseline_20261028", "experiments/u50_feature_eval.json")
    large_dev, large_names = evaluation.read_features("runs/ce_large_ensemble_s7_20261125/add_large_s7.npz", context)
    m3_dev_feats = np.concatenate([context["features"], large_dev], axis=2)
    m3_names = STACK_FEATURES + tuple(large_names)

    # Verify baseline M3 + CSLS primary from cached hubness_rerank_20261129
    m3_cache = np.load(ROOT / "runs/hubness_rerank_20261129/scores.npz", allow_pickle=False)
    m3_dev_ranks = m3_cache["dev_ranks"]
    m3_hits = m3_dev_ranks <= 10
    assert int(m3_hits.sum()) == 2853

    # 2. Build P3-A 14-feature DEV matrix & fit 5 fold LightGBM rankers
    p3a_dev = np.load(P3A_DEV, allow_pickle=False).astype(np.float32)
    assert p3a_dev.shape == (4000, 150) and np.isfinite(p3a_dev).all()
    dev_feats = np.concatenate([m3_dev_feats, np.stack(triple(p3a_dev), axis=2).astype(np.float32)], axis=2)
    fnames = m3_names + ("p3a_score", "p3a_rank", "p3a_gap")
    dev_scores, models = base.fit_folds(context["method"], dev_feats, context["labels"], context["fold_of"], fnames)
    dev_ranks, _ = ordered_ranks(dev_scores, context["candidates"], context["gold"], 151)
    pre_hits = dev_ranks <= 10
    assert int(pre_hits.sum()) == 2925, int(pre_hits.sum())

    # 3. Build Test 14-feature matrix with exact candidate order binding check
    plan_large = read(DIST_LARGE / "plan.json")
    bound = base.bind_inputs(context["plan"], context["dataset"])
    signals = base.load_split(bound, "test", context["dataset"].test)
    test_cand, ce, rr, dense, position = base.build_candidates(signals, context["plan"]["screen"])
    if array_sha(test_cand) != plan_large["test_binding"]["candidate_rows_sha256"]:
        raise ValueError("Test candidate order differs from frozen M3 binding!")

    large_pieces = [np.load(RETRIEVED_LARGE / "scores" / f"g{g}" / "test" / "scores.npy", allow_pickle=False) for g in range(len(plan_large["parts"]))]
    large_test = np.concatenate(large_pieces, axis=1)
    p3a_test = np.load(P3A_TEST, allow_pickle=False).astype(np.float32)
    assert p3a_test.shape == (19858, 150) and np.isfinite(p3a_test).all()

    test_feats = np.concatenate([
        union_features(ce, rr, dense, position),
        np.stack(triple(large_test), axis=2).astype(np.float32),
        np.stack(triple(p3a_test), axis=2).astype(np.float32),
    ], axis=2)
    per_fold_test = np.stack([predict(m, test_feats) for m in models]).astype(np.float64)
    mean_test = per_fold_test.mean(axis=0)

    # 4. Primary (DEV fold f + 19,858 Test) & Auxiliary (DEV-only) 5-fold nested CSLS
    dev_c, gold, fold_of = context["candidates"], context["gold"], context["fold_of"]
    folds = np.unique(fold_of)
    n_dev = len(gold)

    primary_banks, aux_scaled = {}, np.empty_like(dev_scores, dtype=np.float64)
    for f in folds:
        rows = np.flatnonzero(fold_of == f)
        s = np.concatenate([dev_scores[rows], per_fold_test[f]])
        primary_banks[f] = (rows, Bank(s / s.std(), np.concatenate([dev_c[rows], test_cand])))
        aux_scaled[rows] = dev_scores[rows] / dev_scores[rows].std()
    aux_bank = Bank(aux_scaled, dev_c)

    def eval_primary_grid(banks):
        out = []
        for m, p in CSLS_GRID:
            r = np.empty(n_dev, dtype=np.int64)
            for f, (rows, bank) in banks.items():
                r[rows] = gold_ranks(bank.apply(m, p)[: len(rows)], dev_c[rows], gold[rows])
            out.append(r)
        return np.stack(out)

    rank_p = eval_primary_grid(primary_banks)
    rank_a = np.stack([gold_ranks(aux_bank.apply(m, p), dev_c, gold) for m, p in CSLS_GRID])
    assert np.array_equal(rank_p[0], dev_ranks) and np.array_equal(rank_a[0], dev_ranks)

    hit_p, hit_a = rank_p <= 10, rank_a <= 10
    fold_hits_p = np.stack([hit_p[:, fold_of == f].sum(axis=1) for f in folds], axis=1)
    fold_hits_a = np.stack([hit_a[:, fold_of == f].sum(axis=1) for f in folds], axis=1)

    # Nested selection on primary bank
    sel_p, nested_p_hits = [], np.zeros(n_dev, dtype=bool)
    for f in folds:
        inner = fold_hits_p[:, folds != f].sum(axis=1)
        best = int(np.argmax(inner))
        mask = fold_of == f
        nested_p_hits[mask] = hit_p[best, mask]
        sel_p.append({"outer_fold": int(f), "method": CSLS_GRID[best][0], "params": CSLS_GRID[best][1],
                      "outer_hits": int(hit_p[best, mask].sum())})

    # Nested selection on auxiliary bank
    sel_a, nested_a_hits = [], np.zeros(n_dev, dtype=bool)
    for f in folds:
        inner = fold_hits_a[:, folds != f].sum(axis=1)
        best = int(np.argmax(inner))
        mask = fold_of == f
        nested_a_hits[mask] = hit_a[best, mask]
        sel_a.append({"outer_fold": int(f), "method": CSLS_GRID[best][0], "params": CSLS_GRID[best][1],
                      "outer_hits": int(hit_a[best, mask].sum())})

    # Compare vs M3+CSLS primary nested hits (reproduce M3+CSLS primary bank hits cleanly)
    m3_dev_s, m3_test_s = m3_cache["dev_scores"], m3_cache["test_scores"]
    m3_primary = {}
    for f in folds:
        rows = np.flatnonzero(fold_of == f)
        s = np.concatenate([m3_dev_s[rows], m3_test_s[f]])
        m3_primary[f] = (rows, Bank(s / s.std(), np.concatenate([dev_c[rows], test_cand])))
    m3_rank_p = eval_primary_grid(m3_primary)
    m3_hit_p = m3_rank_p <= 10
    m3_fh_p = np.stack([m3_hit_p[:, fold_of == f].sum(axis=1) for f in folds], axis=1)
    m3_nested_p = np.zeros(n_dev, dtype=bool)
    for f in folds:
        best = int(np.argmax(m3_fh_p[:, folds != f].sum(axis=1)))
        m3_nested_p[fold_of == f] = m3_hit_p[best, fold_of == f]

    boot_vs_m3 = paired_bootstrap(nested_p_hits, m3_hits, RESAMPLES, BOOT_SEED)
    boot_vs_m3_csls = paired_bootstrap(nested_p_hits, m3_nested_p, RESAMPLES, BOOT_SEED)

    # 5. Apply all-5-fold primary best CSLS to test-only bank (mean of 5 fold rankers)
    final_idx = int(np.argmax(fold_hits_p.sum(axis=1)))
    final_method, final_params = CSLS_GRID[final_idx]
    test_bank = Bank(mean_test / mean_test.std(), test_cand)
    test_csls_scores = test_bank.apply(final_method, final_params)

    new_top = np.take_along_axis(test_cand, np.argsort(-test_csls_scores, axis=1, kind="stable")[:, :10], axis=1)
    pre_top = np.take_along_axis(test_cand, np.argsort(-mean_test, axis=1, kind="stable")[:, :10], axis=1)

    item_ids = bound["item_ids"]
    positions = {item: i for i, item in enumerate(item_ids)}
    csv_path = OUT / "2024320196_final.csv"
    write_predictions(csv_path, signals["query_ids"], [[item_ids[i] for i in row] for row in new_top], item_ids)
    checked = validate_prediction_file(csv_path, signals["query_ids"], item_ids)
    with open(csv_path, newline="") as handle:
        rows = list(csv.reader(handle))
    assert len(rows) - 1 == 19858
    assert [r[0] for r in rows[1:]] == list(signals["query_ids"])
    assert all(len(set(r[1:])) == 10 for r in rows[1:])
    assert all(i in positions for r in rows[1:] for i in r[1:])

    # Compare overlap vs current M3+CSLS (0.75073) submission
    with open(M3_CSLS_CSV, newline="") as handle:
        old_rows = list(csv.reader(handle))[1:]
    old_top = np.asarray([[positions[i] for i in r[1:11]] for r in old_rows])
    top1_same = float((new_top[:, 0] == old_top[:, 0]).mean())
    top10_overlap = float(np.mean([len(set(a) & set(b)) for a, b in zip(new_top.tolist(), old_top.tolist())]))

    # Save scores.npz for audit & downstream diagnostics
    np.savez(OUT / "scores.npz", dev_scores=dev_scores, dev_ranks=dev_ranks, test_scores=per_fold_test,
             test_csls_scores=test_csls_scores, test_top10=new_top)

    summary = {
        "model": "M3 + P3-A (RoBERTa-large) + CSLS (A_add_triple, 14 features)",
        "submitted": False,
        "inputs": {"p3a_dev_sha256": p3a_dev_sha, "p3a_test_sha256": p3a_test_sha},
        "best_iterations": [int(m.best_iteration) for m in models],
        "dev_pre_csls_hits_at_10": int(pre_hits.sum()),
        "m3_dev_hits_at_10": int(m3_hits.sum()),
        "m3_csls_primary_nested_hits_at_10": int(m3_nested_p.sum()),
        "primary_nested_csls": {
            "hits_at_10": int(nested_p_hits.sum()),
            "recall_at_10": int(nested_p_hits.sum()) / n_dev,
            "diff_vs_m3_csls_primary": int(nested_p_hits.sum() - m3_nested_p.sum()),
            "boot_vs_m3_csls": boot_vs_m3_csls,
            "boot_vs_m3": boot_vs_m3,
            "selections": sel_p,
        },
        "auxiliary_nested_csls": {
            "hits_at_10": int(nested_a_hits.sum()),
            "recall_at_10": int(nested_a_hits.sum()) / n_dev,
            "selections": sel_a,
        },
        "final_all_folds_selection": {
            "method": final_method,
            "params": final_params,
            "full_dev_primary_hits_at_10": int(fold_hits_p[final_idx].sum()),
        },
        "hub_stats": {
            "test_pre_csls": hub_stats(mean_test, test_cand),
            "test_post_csls": hub_stats(test_csls_scores, test_cand),
        },
        "vs_m3_csls_csv": {
            "top1_agreement": round(top1_same, 4),
            "top10_mean_overlap": round(top10_overlap, 4),
            "top1_changed_queries": int((new_top[:, 0] != old_top[:, 0]).sum()),
        },
        "candidate_csv": {
            "path": str(csv_path.relative_to(ROOT)),
            "sha256": sha(csv_path),
            "rows": 19858,
            "validation": checked,
        },
        "elapsed_seconds": round(time.time() - started, 1),
    }
    write_json(OUT / "summary.json", summary)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
