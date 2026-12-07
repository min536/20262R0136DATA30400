"""P1 hubness / one-to-one reranking probe on M3 (U50 + BERT-large seed 7), CPU only, saved scores only.

Every train query has a distinct gold item, so DEV golds are distinct too. This probe asks whether pushing down items that
recur in many queries' top-10 (hubs) raises hits@10 when only the order inside the same 150 candidates changes.

    build     refit the 5 fold rankers from the saved DEV features (no new training data, same seeds), require the DEV ranks
              to equal add_large_s7 in dev_ranks.npz and the averaged test top-10 to reproduce test_predictions.csv (SHA),
              then cache DEV out-of-fold scores and the per-fold test scores (test x 150 for each fold ranker).
    evaluate  fixed methods and grids (CSLS hub penalty, dual softmax, confident-owner exclusion; 1:1 assignment top-1 as a
              diagnostic), 5-fold nested selection, paired bootstrap against M3 on the primary bank (DEV fold f + 19,858 test
              queries scored by ranker f) and the auxiliary bank (DEV 4,000 OOF only).

Outputs are counts, hashes and timings. No retraining beyond the deterministic refit, no GPU, no API, no submission.

    PYTHONPATH=src .venv-rerank/bin/python operations/hubness_rerank_probe.py build
    PYTHONPATH=src .venv-rerank/bin/python operations/hubness_rerank_probe.py evaluate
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

OUT = Path("runs/hubness_rerank_20261129")
PRIMARY = Path("runs/ce_large_ensemble_s7_20261125/add_large_s7")
M3 = Path("runs/u50_large_seed7_test_20261125")
RETRIEVED = Path("runs/kaggle_large_seed7_test_20261125_retrieved")
DIST = Path("dist/kaggle_large_seed7_test_20261125")
TEST_CSV_SHA = "1a4c8f98462f8eda1ecad161b32e09ac630894533a11477ff100b06ca27a759d"
RESAMPLES, BOOT_SEED = 10000, 42


def sha(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def write(path, data):
    Path(path).write_text(json.dumps(data, indent=2, ensure_ascii=False, sort_keys=True) + "\n")


# ----------------------------------------------------------------------------------------------------------------- build

def build(args):
    import u50_feature_eval as evaluation
    import u50_score_upgrade as base
    from ce_ensemble_check import triple
    from kaggle_large_test_session import array_sha, read
    from reviewmatch.ce_fusion import STACK_FEATURES, ordered_ranks, union_features
    from reviewmatch.lexical_rerank import predict

    started = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    plan = read(DIST / "plan.json")
    context = evaluation.load_u50("../project_release", "runs/bm25_baseline_20261028", "experiments/u50_feature_eval.json")
    large_dev, names = evaluation.read_features("runs/ce_large_ensemble_s7_20261125/add_large_s7.npz", context)
    dev_features = np.concatenate([context["features"], large_dev], axis=2)
    dev_scores, models = base.fit_folds(context["method"], dev_features, context["labels"], context["fold_of"], STACK_FEATURES + tuple(names))
    dev_ranks, _ = ordered_ranks(dev_scores, context["candidates"], context["gold"], 151)
    with np.load(PRIMARY / "dev_ranks.npz", allow_pickle=False) as original:
        dev_equal = bool(np.array_equal(dev_ranks, original["add_large_s7"]))
    if not dev_equal:
        raise ValueError("DEV ranks do not reproduce add_large_s7")

    bound = base.bind_inputs(context["plan"], context["dataset"])
    signals = base.load_split(bound, "test", context["dataset"].test)
    cand, ce, rr, dense, position = base.build_candidates(signals, context["plan"]["screen"])
    if array_sha(cand) != plan["test_binding"]["candidate_rows_sha256"]:
        raise ValueError("Test candidate order differs")
    pieces = [np.load(RETRIEVED / "scores" / f"g{g}" / "test" / "scores.npy", allow_pickle=False) for g in range(len(plan["parts"]))]
    large = np.concatenate(pieces, axis=1)
    features = np.concatenate([union_features(ce, rr, dense, position), np.stack(triple(large), axis=2).astype(np.float32)], axis=2)
    per_fold = np.stack([predict(model, features) for model in models])
    mean = per_fold.mean(axis=0)
    top = np.take_along_axis(cand, np.argsort(-mean, axis=1, kind="stable")[:, :10], axis=1)

    item_ids = bound["item_ids"]
    with open(M3 / "test_predictions.csv", newline="") as handle:
        rows = list(csv.reader(handle))[1:]
    positions = {item: i for i, item in enumerate(item_ids)}
    saved_top = np.asarray([[positions[i] for i in row[1:11]] for row in rows])
    saved_query_order = [row[0] for row in rows] == list(signals["query_ids"])
    top_equal = bool(np.array_equal(top, saved_top))
    csv_sha = sha(M3 / "test_predictions.csv")
    if not (top_equal and saved_query_order and csv_sha == TEST_CSV_SHA):
        raise ValueError("Test top-10 does not reproduce test_predictions.csv")

    np.savez(OUT / "scores.npz", dev_scores=dev_scores, dev_candidates=context["candidates"], dev_gold=context["gold"],
             fold_of=context["fold_of"], dev_ranks=dev_ranks, test_scores=per_fold.astype(np.float64), test_candidates=cand,
             n_items=np.int64(len(item_ids)))
    record = {"dev_ranks_equal_add_large_s7": dev_equal, "dev_hits_at_10": int((dev_ranks <= 10).sum()),
              "test_top10_equal_saved_csv": top_equal, "test_query_order_equal": saved_query_order, "test_csv_sha256": csv_sha,
              "test_queries": int(len(cand)), "dev_queries": int(len(dev_ranks)), "folds": int(len(models)),
              "best_iterations": [int(m.best_iteration) for m in models],
              "inputs_sha256": {str(PRIMARY / "dev_ranks.npz"): sha(PRIMARY / "dev_ranks.npz"),
                                "runs/ce_large_ensemble_s7_20261125/add_large_s7.npz": sha("runs/ce_large_ensemble_s7_20261125/add_large_s7.npz"),
                                str(M3 / "test_predictions.csv"): csv_sha,
                                **{f"{RETRIEVED}/scores/g{g}/test/scores.npy": sha(RETRIEVED / "scores" / f"g{g}" / "test" / "scores.npy")
                                   for g in range(len(plan["parts"]))}},
              "scores_npz_sha256": sha(OUT / "scores.npz"), "elapsed_seconds": round(time.time() - started, 1)}
    write(OUT / "baseline_check.json", record)
    print(json.dumps({k: v for k, v in record.items() if k != "inputs_sha256"}, indent=2))


# ------------------------------------------------------------------------------------------------------------- methods
# Fixed 2026-11-29 after looking only at score scales (no gold): scores are divided by the bank's score standard deviation
# (auxiliary bank: per DEV fold, since each fold has its own ranker), so lambda, T and mu are in sigma units.

PUSH = 1e6
GRID = ([("identity", {})]
        + [("csls", {"k": k, "lam": lam, "pad": pad}) for k in (1, 3, 10) for lam in (0.1, 0.2, 0.35, 0.5, 0.75) for pad in ("median", "p10")]
        + [("dual", {"T": T, "alpha": a}) for T in (0.25, 0.5, 1, 2, 4) for a in (0.25, 0.5, 1, 2, 4, 8)]
        + [("owner", {"crit": c, "tau": tau, "mu": mu}) for c in ("prob", "margin") for tau in (0.5, 0.7, 0.9) for mu in (0.5, 1, 2, "push")])


class Bank:
    """Queries x 150 scores (sigma units) with item groups over the whole bank."""

    def __init__(self, scores, candidates):
        self.s, self.c = scores, candidates
        self.n = len(scores)
        flat_s, flat_c = scores.ravel(), candidates.ravel()
        self.order = np.lexsort((-flat_s, flat_c))
        items = flat_c[self.order]
        self.starts = np.flatnonzero(np.r_[True, items[1:] != items[:-1]])
        self.counts = np.diff(np.r_[self.starts, len(items)])
        self.group_of_sorted = np.repeat(np.arange(len(self.starts)), self.counts)
        self.rank_in_group = np.arange(len(items)) - self.starts[self.group_of_sorted]
        self.sorted_s = flat_s[self.order]

    def unsort(self, values):
        out = np.empty_like(values)
        out[self.order] = values
        return out.reshape(self.s.shape)

    def csls(self, k, lam, pad):
        fill = float(np.median(self.s)) if pad == "median" else float(np.percentile(self.s, 10))
        cs = np.r_[0.0, np.cumsum(self.sorted_s)]
        st, cnt = self.starts[self.group_of_sorted], self.counts[self.group_of_sorted]
        first = lambda j: cs[st + j] - cs[st]  # noqa: E731
        inside = self.rank_in_group < k
        others = np.where(inside, first(np.minimum(k + 1, cnt)) - self.sorted_s, first(np.minimum(k, cnt)))
        used = np.minimum(k, cnt - 1)
        h = (others + fill * (k - used)) / k
        return self.s - lam * self.unsort(h)

    def dual(self, T, alpha):
        x = self.sorted_s / T
        m = np.maximum.reduceat(x, self.starts)
        lse = m + np.log(np.add.reduceat(np.exp(x - m[self.group_of_sorted]), self.starts))
        return (1 + alpha) * self.s / T - alpha * self.unsort(lse[self.group_of_sorted])

    def owner(self, crit, tau, mu):
        z = self.s - self.s.max(axis=1, keepdims=True)
        p = np.exp(z)
        p /= p.sum(axis=1, keepdims=True)
        flat_p, flat_c = p.ravel(), self.c.ravel()
        order = np.lexsort((-flat_p, flat_c))
        sp = flat_p[order]
        starts, counts = self.starts, self.counts  # same item groups, ordered by p inside
        top = sp[starts]
        second = np.where(counts > 1, sp[np.minimum(starts + 1, len(sp) - 1)], 0.0)
        value = top if crit == "prob" else top - second
        owned = value >= tau
        penalty_sorted = np.where(owned[np.repeat(np.arange(len(starts)), counts)], PUSH if mu == "push" else mu, 0.0)
        penalty_sorted[starts[owned]] = 0.0
        penalty = np.empty_like(penalty_sorted)
        penalty[order] = penalty_sorted
        return self.s - penalty.reshape(self.s.shape)

    def apply(self, method, params):
        return self.s if method == "identity" else getattr(self, method)(**params)


def gold_ranks(scores, candidates, gold):
    hit = candidates == gold[:, None]
    present = hit.any(axis=1)
    col = hit.argmax(axis=1)
    g = scores[np.arange(len(scores)), col][:, None]
    j = np.arange(scores.shape[1])[None, :]
    ranks = 1 + (scores > g).sum(axis=1) + ((scores == g) & (j < col[:, None])).sum(axis=1)
    return np.where(present, ranks, 151)


def hub_stats(scores, candidates):
    order = np.argsort(-scores, axis=1, kind="stable")
    top = np.take_along_axis(candidates, order[:, :10], axis=1)
    _, inverse, share = np.unique(top[:, 0], return_inverse=True, return_counts=True)
    _, top10_counts = np.unique(top, return_counts=True)
    return {"queries": int(len(top)), "distinct_top1": int(len(share)), "queries_sharing_top1": int((share[inverse] > 1).sum()),
            "max_top1_share": int(share.max()), "distinct_top10": int(len(top10_counts)), "max_top10_occurrence": int(top10_counts.max()),
            "items_in_5plus_top10": int((top10_counts >= 5).sum())}


def assignment_top1(scores, candidates):
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import min_weight_full_bipartite_matching
    items, col = np.unique(candidates, return_inverse=True)
    weights = (scores.max() - scores + 1.0).ravel()
    graph = csr_matrix((weights, (np.repeat(np.arange(len(scores)), scores.shape[1]), col.ravel())), shape=(len(scores), len(items)))
    rows, cols = min_weight_full_bipartite_matching(graph)
    out = np.empty(len(scores), dtype=candidates.dtype)
    out[rows] = items[cols]
    return out


def evaluate(args):
    from reviewmatch.lexical_trials import paired_bootstrap

    started = time.time()
    check = json.loads((OUT / "baseline_check.json").read_text())
    if sha(OUT / "scores.npz") != check["scores_npz_sha256"] or not (check["dev_ranks_equal_add_large_s7"] and check["test_top10_equal_saved_csv"]):
        raise ValueError("Cached scores changed or baseline not reproduced")
    z = np.load(OUT / "scores.npz", allow_pickle=False)
    dev_s, dev_c, gold, fold_of, m3_ranks = z["dev_scores"], z["dev_candidates"], z["dev_gold"], z["fold_of"], z["dev_ranks"]
    test_s, test_c = z["test_scores"], z["test_candidates"]
    folds = np.unique(fold_of)
    n_dev = len(gold)

    # primary banks: DEV fold f (OOF from ranker f) + all test queries scored by ranker f
    primary, aux_scaled = {}, np.empty_like(dev_s)
    for f in folds:
        rows = np.flatnonzero(fold_of == f)
        s = np.concatenate([dev_s[rows], test_s[f]])
        primary[f] = (rows, Bank(s / s.std(), np.concatenate([dev_c[rows], test_c])))
        aux_scaled[rows] = dev_s[rows] / dev_s[rows].std()
    aux = Bank(aux_scaled, dev_c)

    def ranks_primary(method, params):
        out = np.empty(n_dev, dtype=np.int64)
        for f, (rows, bank) in primary.items():
            out[rows] = gold_ranks(bank.apply(method, params)[: len(rows)], dev_c[rows], gold[rows])
        return out

    rank_p = np.stack([ranks_primary(m, p) for m, p in GRID])
    rank_a = np.stack([gold_ranks(aux.apply(m, p), dev_c, gold) for m, p in GRID])
    identity_equal = {"primary": bool(np.array_equal(rank_p[0], m3_ranks)), "auxiliary": bool(np.array_equal(rank_a[0], m3_ranks))}
    if not all(identity_equal.values()):
        raise ValueError("Identity transform does not reproduce M3 DEV ranks")
    hit_p, hit_a, m3_hit = rank_p <= 10, rank_a <= 10, m3_ranks <= 10
    fold_hits_p = np.stack([hit_p[:, fold_of == f].sum(axis=1) for f in folds], axis=1)  # grid x folds

    def nested(pool):
        chosen, out_p, out_a, out_rank_p = [], np.zeros(n_dev, bool), np.zeros(n_dev, bool), np.zeros(n_dev, np.int64)
        for f in folds:
            inner = fold_hits_p[pool][:, folds != f].sum(axis=1)
            best = pool[int(np.argmax(inner))]  # ties: earliest in the fixed grid
            mask = fold_of == f
            out_p[mask], out_a[mask], out_rank_p[mask] = hit_p[best, mask], hit_a[best, mask], rank_p[best, mask]
            chosen.append({"outer_fold": int(f), "method": GRID[best][0], "params": GRID[best][1],
                           "inner_hits": int(inner.max()), "inner_hits_m3": int(fold_hits_p[0][folds != f].sum()),
                           "outer_hits": int(hit_p[best, mask].sum()), "outer_hits_m3": int(m3_hit[mask].sum())})
        boot_p = paired_bootstrap(out_p, m3_hit, RESAMPLES, BOOT_SEED)
        boot_a = paired_bootstrap(out_a, m3_hit, RESAMPLES, BOOT_SEED)
        return {"selections": chosen,
                "primary": {"hits_at_10": int(out_p.sum()), "m3_hits_at_10": int(m3_hit.sum()), "difference": int(out_p.sum() - m3_hit.sum()), **boot_p},
                "auxiliary": {"hits_at_10": int(out_a.sum()), "m3_hits_at_10": int(m3_hit.sum()), "difference": int(out_a.sum() - m3_hit.sum()), **boot_a},
                "_ranks_primary": out_rank_p}

    index = {name: [i for i, (m, _) in enumerate(GRID) if m == name] for name in ("csls", "dual", "owner")}
    results = {name: nested(np.asarray(idx)) for name, idx in index.items()}
    results["overall"] = nested(np.arange(len(GRID)))

    def movement(new):
        return {"into_top10_from_11_20": int(((new <= 10) & (m3_ranks >= 11) & (m3_ranks <= 20)).sum()),
                "into_top10_from_21_150": int(((new <= 10) & (m3_ranks >= 21) & (m3_ranks <= 150)).sum()),
                "out_of_top10": int(((new > 10) & (m3_ranks <= 10)).sum()),
                "top1_new": int((new == 1).sum()), "top1_m3": int((m3_ranks == 1).sum())}

    for name in results:
        results[name]["rank_movement_primary"] = movement(results[name].pop("_ranks_primary"))
    best_by_method = {name: {"best_full_dev_primary_hits": int(fold_hits_p[idx].sum(axis=1).max()),
                             "best_full_dev_auxiliary_hits": int(hit_a[idx].sum(axis=1).max())} for name, idx in index.items()}

    # final parameters on all 5 DEV folds (primary), applied to the test-only bank (mean of the 5 rankers = submission scores)
    final = int(np.argmax(fold_hits_p.sum(axis=1)))
    mean_test = test_s.mean(axis=0)
    test_bank = Bank(mean_test / mean_test.std(), test_c)
    test_new = test_bank.apply(*GRID[final])
    hubs = {"test_m3": hub_stats(mean_test, test_c), "test_after_final": hub_stats(test_new, test_c),
            "dev_aux_m3": hub_stats(aux_scaled, dev_c)}
    if GRID[final][0] != "identity":
        hubs["dev_aux_after_final"] = hub_stats(aux.apply(*GRID[final]), dev_c)
    base_top = np.take_along_axis(test_c, np.argsort(-mean_test, axis=1, kind="stable")[:, :10], axis=1)
    new_top = np.take_along_axis(test_c, np.argsort(-test_new, axis=1, kind="stable")[:, :10], axis=1)
    test_change = {"top1_changed": int((base_top[:, 0] != new_top[:, 0]).sum()),
                   "top10_set_changed_queries": int(sum(set(a) != set(b) for a, b in zip(base_top.tolist(), new_top.tolist()))),
                   "top10_slots_new_items": int(sum(len(set(b) - set(a)) for a, b in zip(base_top.tolist(), new_top.tolist())))}

    # diagnostic: global 1:1 assignment top-1 (not used for adoption)
    diag = {"auxiliary_bank": {"top1_correct": int((assignment_top1(aux_scaled, dev_c) == gold).sum()), "m3_top1_correct": int((m3_ranks == 1).sum())}}
    primary_top1 = 0
    for f, (rows, bank) in primary.items():
        primary_top1 += int((assignment_top1(bank.s, bank.c)[: len(rows)] == gold[rows]).sum())
    diag["primary_bank"] = {"top1_correct": primary_top1, "m3_top1_correct": int((m3_ranks == 1).sum())}
    test_assign = assignment_top1(test_bank.s, test_c)
    diag["test_bank_top1_changed_vs_m3"] = int((test_assign != base_top[:, 0]).sum())

    o = results["overall"]
    adopted = bool(o["primary"]["ci95"][0] > 0 and o["auxiliary"]["difference"] > 0)
    record = {"baseline_check": check, "identity_reproduces_m3": identity_equal, "grid_size": {k: len(v) for k, v in index.items()},
              "grid": [{"method": m, "params": p} for m, p in GRID], "scale": "scores divided by bank std (aux: per DEV fold)",
              "results": results, "best_by_method_full_dev_not_nested": best_by_method,
              "final_selection_all_folds": {"method": GRID[final][0], "params": GRID[final][1], "primary_hits": int(fold_hits_p[final].sum()),
                                            "m3_hits": int(m3_hit.sum())},
              "test_change_vs_m3_if_applied": test_change, "hub_stats": hubs, "assignment_diagnostic": diag,
              "adoption_rule": "overall nested primary paired bootstrap 95% lower bound > 0 AND auxiliary point difference > 0",
              "adopted": adopted, "bootstrap": {"resamples": RESAMPLES, "seed": BOOT_SEED},
              "operation_sha256": sha(__file__), "scores_npz_sha256": check["scores_npz_sha256"],
              "elapsed_seconds": round(time.time() - started, 1),
              "scope": "CPU only, saved scores, no submission. Primary bank biased against DEV when a test gold equals a DEV gold."}
    write(OUT / "summary.json", record)
    if adopted:
        np.save(OUT / "test_top10_positions_candidate.npy", new_top)
    print(json.dumps({k: record[k] for k in ("adopted", "final_selection_all_folds", "test_change_vs_m3_if_applied")}, indent=1))
    for name, r in results.items():
        print(name, "primary", r["primary"]["hits_at_10"], r["primary"]["difference"], [round(x * n_dev, 1) for x in r["primary"]["ci95"]],
              "W/L", r["primary"]["wins"], r["primary"]["losses"], "| aux", r["auxiliary"]["difference"], r["rank_movement_primary"])


def candidate(args):
    """Brief observations (aggregates) and, only if adopted, the test CSV candidate at a new path with format checks."""
    import u50_feature_eval as evaluation
    import u50_score_upgrade as base
    from reviewmatch.predictions import validate_prediction_file, write_predictions

    summary = json.loads((OUT / "summary.json").read_text())
    z = np.load(OUT / "scores.npz", allow_pickle=False)
    m3_ranks, test_c, mean_test = z["dev_ranks"], z["test_candidates"], z["test_scores"].mean(axis=0)
    base_top = np.take_along_axis(test_c, np.argsort(-mean_test, axis=1, kind="stable")[:, :10], axis=1)
    edges = [(1, 1), (2, 10), (11, 11), (12, 15), (16, 20), (21, 50), (51, 150), (151, 151)]
    with np.load("runs/u50_eval_validation_20261110/baseline/u50_dev.npz", allow_pickle=False) as u50:
        u50_top1 = np.take_along_axis(u50["candidates"], np.argsort(-u50["scores"], axis=1, kind="stable")[:, :1], axis=1)[:, 0]
    _, inv, share = np.unique(u50_top1, return_inverse=True, return_counts=True)
    context = evaluation.load_u50("../project_release", "runs/bm25_baseline_20261028", "experiments/u50_feature_eval.json")
    bound = base.bind_inputs(context["plan"], context["dataset"])
    item_ids = bound["item_ids"]
    positions = {item: i for i, item in enumerate(item_ids)}
    train_gold = {positions[row["item_id"]] for row in json.loads(Path("../project_release/train_gold.json").read_text())}
    stats = summary["hub_stats"]["test_m3"]
    observations = {
        "test_m3_top1": {"distinct": stats["distinct_top1"], "queries": stats["queries"], "queries_sharing": stats["queries_sharing_top1"],
                         "max_share": stats["max_top1_share"], "min_wrong_if_test_golds_distinct": stats["queries"] - stats["distinct_top1"]},
        "dev_u50_top1": {"distinct": int(len(share)), "queries_sharing": int((share[inv] > 1).sum()), "max_share": int(share.max())},
        "m3_dev_gold_rank_buckets": {f"{a}-{b}" if a != b else str(a): int(((m3_ranks >= a) & (m3_ranks <= b)).sum()) for a, b in edges},
        "m3_dev_hits_at_10": int((m3_ranks <= 10).sum()),
        "train_gold_items_distinct": len(train_gold) == 20000 and True,
        "test_m3_top10_slots_train_gold_fraction": float(np.isin(base_top, list(train_gold)).mean()),
    }
    out = {"observations": observations}
    if summary["adopted"]:
        new_top = np.load(OUT / "test_top10_positions_candidate.npy")
        signals = base.load_split(bound, "test", context["dataset"].test)
        path = OUT / "test_predictions_csls_candidate.csv"
        write_predictions(path, signals["query_ids"], [[item_ids[i] for i in row] for row in new_top], item_ids)
        checked = validate_prediction_file(path, signals["query_ids"], item_ids)
        with open(path, newline="") as handle:
            rows = list(csv.reader(handle))
        out["candidate_csv"] = {"path": str(path), "sha256": sha(path), "validation": checked, "rows": len(rows) - 1,
                                "query_order_equal_m3": [r[0] for r in rows[1:]] == list(signals["query_ids"]),
                                "all_rows_10_unique": all(len(set(r[1:])) == 10 for r in rows[1:]),
                                "all_ids_in_catalog": all(i in positions for r in rows[1:] for i in r[1:]),
                                "top1_changed_vs_m3": int((new_top[:, 0] != base_top[:, 0]).sum()),
                                "top10_set_changed_queries": int(sum(set(a) != set(b) for a, b in zip(base_top.tolist(), new_top.tolist()))),
                                "test_top10_slots_train_gold_fraction_after": float(np.isin(new_top, list(train_gold)).mean()),
                                "submitted": False}
    summary.update(out)
    write(OUT / "summary.json", summary)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["build", "evaluate", "candidate"])
    args = parser.parse_args()
    if Path.cwd().resolve() != ROOT:
        parser.error("Run from the final_project root")
    {"build": build, "evaluate": evaluate, "candidate": candidate}[args.command](args)
