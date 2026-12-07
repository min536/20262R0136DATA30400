"""FP-10: candidate ceiling and stack variants on M3 (U50 + BERT-large seed 7) + CSLS. CPU only, saved scores only.

    fit       refit M3 from the saved DEV features (same folds, seeds, LightGBM settings), require its DEV ranks to equal
              add_large_s7 and its DEV/test scores to equal runs/hubness_rerank_20261129/scores.npz, then fit the four variants
              fixed before any result (2026-12-01) and cache DEV out-of-fold scores and per-fold test scores:
                s1  M3 features + within-query rank and z-score of every score feature (ce, rr, dense, large)
                s2  M3 features, mean score of five stack seeds (42..46: early-stopping split and bagging seed)
                s3  M3 features + CSLS hub statistics as features (leave-one-out top-3 mean of the M3 scores other bank queries
                    gave the item, and how many other bank queries have it in their M3 top 10). Bank = DEV fold f (OOF) + test
                    scored by M3 ranker f, the P1 primary bank.
                s4  M3 features, LightGBM objective rank_xendcg instead of lambdarank
    evaluate  step 0 (M3 2,853 and M3+CSLS nested 2,879 with the P1 grid), A ceiling tables, B: each variant + CSLS
              (identity + the P1 CSLS grid, P1 nested rule), double-nested variant selection, paired bootstrap 2,000 / seed 0.
    candidate only if the nested selection passes: test CSV of the selected variant with format checks. Not submitted.

Outputs are counts, hashes and timings only. No GPU, no API, no submission, no commit.

    PYTHONPATH=src .venv-rerank/bin/python operations/stack_ceiling_probe.py fit
    PYTHONPATH=src .venv-rerank/bin/python operations/stack_ceiling_probe.py evaluate
    PYTHONPATH=src .venv-rerank/bin/python operations/stack_ceiling_probe.py candidate
"""

import argparse
import copy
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

OUT = Path("runs/stack_ceiling_20261201")
CACHE = OUT / "cache"
P1 = Path("runs/hubness_rerank_20261129")
PRIMARY = Path("runs/ce_large_ensemble_s7_20261125/add_large_s7")
LARGE_NPZ = Path("runs/ce_large_ensemble_s7_20261125/add_large_s7.npz")
RETRIEVED = Path("runs/kaggle_large_seed7_test_20261125_retrieved")
DIST = Path("dist/kaggle_large_seed7_test_20261125")
STAGE1 = Path("runs/stage1_lexical_v3_20261104")
STAGE5 = Path("runs/stage5_rerank_v2s_20261105")
M3_TEST_CSV = Path("runs/u50_large_seed7_test_20261125/test_predictions.csv")
VARIANTS = ("m3", "s1", "s2", "s3", "s4")
S2_SEEDS = (42, 43, 44, 45, 46)
HUB_K, HUB_PAD = 3, "median"
RESAMPLES, BOOT_SEED = 2000, 0
P1_BASELINE = {"m3_hits": 2853, "m3_csls_nested_hits": 2879}


def sha(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def write(path, data):
    Path(path).write_text(json.dumps(data, indent=2, ensure_ascii=False, sort_keys=True) + "\n")


# ------------------------------------------------------------------------------------------------------------- features

def query_rank(values):
    """1-based descending rank inside each query over finite values (ties by column order); NaN stays NaN."""
    filled = np.where(np.isfinite(values), values, -np.inf)
    order = np.lexsort((np.broadcast_to(np.arange(values.shape[1]), values.shape), -filled), axis=1)
    ranks = np.empty(values.shape, dtype=np.float64)
    np.put_along_axis(ranks, order, np.arange(1, values.shape[1] + 1, dtype=np.float64)[None, :].repeat(len(values), 0), axis=1)
    return np.where(np.isfinite(values), ranks, np.nan)


def query_z(values):
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = np.nanmean(np.where(np.isfinite(values), values, np.nan), axis=1, keepdims=True)
        std = np.nanstd(np.where(np.isfinite(values), values, np.nan), axis=1, keepdims=True)
        z = (values - mean) / np.where(std > 0, std, 1.0)
    return np.where(np.isfinite(values), z, np.nan)


def s1_features(features, names):
    score_names = [n for n in names if n in ("ce_score", "rr_score", "dense_cosine") or n.endswith("_score")]
    extra, extra_names = [], []
    for name in score_names:
        column = features[:, :, names.index(name)].astype(np.float64)
        extra += [query_rank(column), query_z(column)]
        extra_names += [f"{name}_qrank", f"{name}_qz"]
    return np.concatenate([features, np.stack(extra, axis=2).astype(np.float32)], axis=2), names + extra_names


def hub_features(scores, candidates):
    """Leave-one-out CSLS hub statistics over one bank: (top-k mean of other queries' scores for the item, in bank sigma units,
    padded with the bank median as in P1) and (other queries whose top 10 contains the item)."""
    from hubness_rerank_probe import Bank
    bank = Bank(scores / scores.std(), candidates)
    h = bank.s - bank.csls(HUB_K, 1.0, HUB_PAD)
    top = np.take_along_axis(candidates, np.argsort(-scores, axis=1, kind="stable")[:, :10], axis=1)
    items, counts = np.unique(top, return_counts=True)
    occurrence = np.zeros(int(candidates.max()) + 1, dtype=np.int64)
    occurrence[items] = counts
    in_own_top = np.zeros(candidates.shape, dtype=bool)
    order = np.argsort(-scores, axis=1, kind="stable")[:, :10]
    np.put_along_axis(in_own_top, order, True, axis=1)
    count = occurrence[candidates] - in_own_top
    return np.stack([h, count.astype(np.float64)], axis=2).astype(np.float32)


# ------------------------------------------------------------------------------------------------------------------ fit

def load_inputs():
    import u50_feature_eval as evaluation
    import u50_score_upgrade as base
    from ce_ensemble_check import triple
    from kaggle_large_test_session import array_sha, read
    from reviewmatch.ce_fusion import STACK_FEATURES, union_features

    plan = read(DIST / "plan.json")
    context = evaluation.load_u50("../project_release", "runs/bm25_baseline_20261028", "experiments/u50_feature_eval.json")
    large_dev, large_names = evaluation.read_features(str(LARGE_NPZ), context)
    dev_features = np.concatenate([context["features"], large_dev], axis=2)
    bound = base.bind_inputs(context["plan"], context["dataset"])
    signals = base.load_split(bound, "test", context["dataset"].test)
    cand, ce, rr, dense, position = base.build_candidates(signals, context["plan"]["screen"])
    if array_sha(cand) != plan["test_binding"]["candidate_rows_sha256"]:
        raise ValueError("Test candidate order differs")
    large = np.concatenate([np.load(RETRIEVED / "scores" / f"g{g}" / "test" / "scores.npy", allow_pickle=False)
                            for g in range(len(plan["parts"]))], axis=1)
    test_features = np.concatenate([union_features(ce, rr, dense, position), np.stack(triple(large), axis=2).astype(np.float32)], axis=2)
    names = list(STACK_FEATURES) + list(large_names)
    return context, bound, signals, dev_features, test_features, cand, names


def fit_variant(base, context, method, dev_features, names, test_features_per_fold):
    from reviewmatch.lexical_rerank import predict
    dev_scores, models = base.fit_folds(method, dev_features, context["labels"], context["fold_of"], tuple(names))
    test = np.stack([predict(model, tf) for model, tf in zip(models, test_features_per_fold)])
    return dev_scores, test, [int(m.best_iteration) for m in models]


def fit(args):
    import u50_score_upgrade as base
    from reviewmatch.ce_fusion import ordered_ranks

    started = time.time()
    CACHE.mkdir(parents=True, exist_ok=True)
    context, bound, signals, dev_features, test_features, test_c, names = load_inputs()
    method = context["method"]
    record = {"names_m3": names, "best_iterations": {}, "elapsed_seconds": {}}

    t = time.time()
    m3_dev, m3_test, it = fit_variant(base, context, method, dev_features, names, [test_features] * 5)
    m3_ranks, _ = ordered_ranks(m3_dev, context["candidates"], context["gold"], 151)
    with np.load(PRIMARY / "dev_ranks.npz", allow_pickle=False) as original:
        dev_equal = bool(np.array_equal(m3_ranks, original["add_large_s7"]))
    with np.load(P1 / "scores.npz", allow_pickle=False) as p1:
        cache_equal = {"dev_scores": bool(np.array_equal(p1["dev_scores"], m3_dev)), "test_scores": bool(np.array_equal(p1["test_scores"], m3_test)),
                       "test_candidates": bool(np.array_equal(p1["test_candidates"], test_c)), "fold_of": bool(np.array_equal(p1["fold_of"], context["fold_of"]))}
    if not (dev_equal and all(cache_equal.values())):
        raise ValueError(f"M3 not reproduced: dev_equal={dev_equal} cache_equal={cache_equal}")
    record["m3_reproduction"] = {"dev_ranks_equal_add_large_s7": dev_equal, "equal_to_p1_scores_npz": cache_equal,
                                 "dev_hits_at_10": int((m3_ranks <= 10).sum())}
    record["best_iterations"]["m3"], record["elapsed_seconds"]["m3"] = it, round(time.time() - t, 1)
    np.savez(CACHE / "base.npz", dev_candidates=context["candidates"], dev_gold=context["gold"], fold_of=context["fold_of"],
             test_candidates=test_c, m3_dev_ranks=m3_ranks, large_score=dev_features[:, :, names.index("large_s7_score")].astype(np.float64))

    # s1: within-query rank and z of every score feature
    t = time.time()
    s1_dev, s1_names = s1_features(dev_features, names)
    s1_test, _ = s1_features(test_features, names)
    dev, test, it = fit_variant(base, context, method, s1_dev, s1_names, [s1_test] * 5)
    np.savez(CACHE / "s1.npz", dev_scores=dev, test_scores=test)
    record["names_s1_added"] = s1_names[len(names):]
    record["best_iterations"]["s1"], record["elapsed_seconds"]["s1"] = it, round(time.time() - t, 1)
    del s1_dev, s1_test

    # s2: five stack seeds, mean score
    t = time.time()
    devs, tests, its = [], [], []
    for seed in S2_SEEDS:
        m = copy.deepcopy(method)
        m["ranker"]["seed"] = seed
        if seed == 42:
            dev, test, it = m3_dev, m3_test, record["best_iterations"]["m3"]
        else:
            dev, test, it = fit_variant(base, context, m, dev_features, names, [test_features] * 5)
        devs.append(dev), tests.append(test), its.append(it)
    np.savez(CACHE / "s2.npz", dev_scores=np.mean(devs, axis=0), test_scores=np.mean(tests, axis=0))
    record["best_iterations"]["s2"], record["elapsed_seconds"]["s2"] = its, round(time.time() - t, 1)
    del devs, tests

    # s3: hub statistics from the M3 scores of each fold's primary bank (DEV fold f OOF + test by ranker f), leave-one-out
    t = time.time()
    fold_of, dev_c = context["fold_of"], context["candidates"]
    hub_dev = np.empty(dev_c.shape + (2,), dtype=np.float32)
    hub_test = []
    for f in np.unique(fold_of):
        rows = np.flatnonzero(fold_of == f)
        hub = hub_features(np.concatenate([m3_dev[rows], m3_test[f]]), np.concatenate([dev_c[rows], test_c]))
        hub_dev[rows] = hub[: len(rows)]
        hub_test.append(hub[len(rows):])
    s3_names = names + ["hub_top3_loo", "hub_top10_count_loo"]
    dev, test, it = fit_variant(base, context, method, np.concatenate([dev_features, hub_dev], axis=2), s3_names,
                                [np.concatenate([test_features, h], axis=2) for h in hub_test])
    mean_test = m3_test.mean(axis=0)
    hub_test_only = hub_features(mean_test, test_c)  # for a final test CSV: test-only bank, mean of the 5 M3 rankers (P1 rule)
    np.savez(CACHE / "s3.npz", dev_scores=dev, test_scores=test, hub_test_only=hub_test_only)
    record["best_iterations"]["s3"], record["elapsed_seconds"]["s3"] = it, round(time.time() - t, 1)
    record["s3_hub_feature_summary"] = {"dev_top3_mean": float(hub_dev[:, :, 0].mean()), "dev_count_mean": float(hub_dev[:, :, 1].mean()),
                                        "dev_count_max": int(hub_dev[:, :, 1].max())}

    # s4: rank_xendcg
    t = time.time()
    m = copy.deepcopy(method)
    m["ranker"]["objective"] = "rank_xendcg"
    dev, test, it = fit_variant(base, context, m, dev_features, names, [test_features] * 5)
    np.savez(CACHE / "s4.npz", dev_scores=dev, test_scores=test)
    record["best_iterations"]["s4"], record["elapsed_seconds"]["s4"] = it, round(time.time() - t, 1)

    record["cache_sha256"] = {p.name: sha(p) for p in sorted(CACHE.glob("*.npz"))}
    record["inputs_sha256"] = {str(LARGE_NPZ): sha(LARGE_NPZ), str(PRIMARY / "dev_ranks.npz"): sha(PRIMARY / "dev_ranks.npz"),
                               str(P1 / "scores.npz"): sha(P1 / "scores.npz")}
    record["total_seconds"] = round(time.time() - started, 1)
    write(OUT / "fit.json", record)
    print(json.dumps({k: record[k] for k in ("m3_reproduction", "best_iterations", "elapsed_seconds")}, indent=1))


# ------------------------------------------------------------------------------------------------------------- evaluate

EDGES = [(1, 1), (2, 10), (11, 20), (21, 50), (51, 150), (151, None)]


def buckets(ranks):
    out = {}
    for a, b in EDGES:
        key = "outside" if b is None else (str(a) if a == b else f"{a}-{b}")
        out[key] = int(((ranks >= a) & (ranks <= (b or 10**9))).sum())
    out["hits_at_10"] = int((ranks <= 10).sum())
    out["ranks_11_150"] = int(((ranks >= 11) & (ranks <= 150)).sum())
    return out


def variant_grid():
    from hubness_rerank_probe import GRID
    return [g for g in GRID if g[0] in ("identity", "csls")]


def per_fold_rank_matrix(dev_s, test_s, dev_c, test_c, gold, fold_of, grid):
    from hubness_rerank_probe import Bank, gold_ranks
    ranks = np.empty((len(grid), len(gold)), dtype=np.int64)
    for f in np.unique(fold_of):
        rows = np.flatnonzero(fold_of == f)
        s = np.concatenate([dev_s[rows], test_s[f]])
        bank = Bank(s / s.std(), np.concatenate([dev_c[rows], test_c]))
        for i, (m, p) in enumerate(grid):
            ranks[i, rows] = gold_ranks(bank.apply(m, p)[: len(rows)], dev_c[rows], gold[rows])
    return ranks


def nested_pick(fold_hits, folds, outer, exclude=()):
    """Index of the grid entry with the most hits on folds other than `outer` and `exclude`; ties: earliest."""
    keep = np.asarray([f != outer and f not in exclude for f in folds])
    return int(np.argmax(fold_hits[:, keep].sum(axis=1)))


def evaluate(args):
    from hubness_rerank_probe import GRID
    from reviewmatch.ce_fusion import ordered_ranks
    from reviewmatch.lexical_trials import paired_bootstrap

    started = time.time()
    fit_record = json.loads((OUT / "fit.json").read_text())
    for name, digest in fit_record["cache_sha256"].items():
        if sha(CACHE / name) != digest:
            raise ValueError(f"Cache {name} changed since fit")
    b = np.load(CACHE / "base.npz", allow_pickle=False)
    dev_c, gold, fold_of, test_c, m3_ranks = b["dev_candidates"], b["dev_gold"], b["fold_of"], b["test_candidates"], b["m3_dev_ranks"]
    folds = np.unique(fold_of)
    n = len(gold)
    p1 = np.load(P1 / "scores.npz", allow_pickle=False)
    scores = {"m3": (p1["dev_scores"], p1["test_scores"])}
    for v in VARIANTS[1:]:
        z = np.load(CACHE / f"{v}.npz", allow_pickle=False)
        scores[v] = (z["dev_scores"], z["test_scores"])

    # step 0: M3 2,853 and M3+CSLS nested 2,879 with the P1 grid and rule (overall pool)
    t = time.time()
    p1_ranks = per_fold_rank_matrix(*scores["m3"], dev_c, test_c, gold, fold_of, GRID)
    p1_fold_hits = np.stack([(p1_ranks[:, fold_of == f] <= 10).sum(axis=1) for f in folds], axis=1)
    base_rank = np.empty(n, dtype=np.int64)
    p1_choice = []
    for f in folds:
        best = nested_pick(p1_fold_hits, folds, f)
        base_rank[fold_of == f] = p1_ranks[best, fold_of == f]
        p1_choice.append({"outer_fold": int(f), **{"method": GRID[best][0], "params": GRID[best][1]}})
    base_hit = base_rank <= 10
    step0 = {"m3_dev_hits_at_10": int((m3_ranks <= 10).sum()), "identity_equals_m3": bool(np.array_equal(p1_ranks[0], m3_ranks)),
             "m3_csls_nested_hits_at_10": int(base_hit.sum()), "selections": p1_choice,
             "expected": P1_BASELINE, "seconds": round(time.time() - t, 1)}
    step0["reproduced"] = bool(step0["m3_dev_hits_at_10"] == P1_BASELINE["m3_hits"] and step0["identity_equals_m3"]
                               and step0["m3_csls_nested_hits_at_10"] == P1_BASELINE["m3_csls_nested_hits"])
    if not step0["reproduced"]:
        write(OUT / "summary.json", {"step0": step0, "stopped": "step 0 not reproduced"})
        raise SystemExit(f"Step 0 not reproduced: {step0}")
    del p1_ranks

    # A: ceiling
    large_ranks, _ = ordered_ranks(b["large_score"], dev_c, gold, 151)
    with np.load(STAGE1 / "dev_ranks.npz", allow_pickle=False) as s1:
        bm25f = s1["S1_selected"]
    bm25f_150 = np.where(bm25f <= 150, bm25f, 151)
    s5 = np.load(STAGE5 / "candidate_scores.npz", allow_pickle=False)
    stage1_c = np.load(STAGE1 / "candidates_top200_validation.npy", allow_pickle=False)
    s5_order = np.argsort(-s5["validation_scores"], axis=1, kind="stable")
    s5_sorted = np.take_along_axis(s5["validation_candidates"], s5_order, axis=1)
    hit_s5 = s5_sorted == gold[:, None]
    s5_rank = np.where(hit_s5.any(axis=1), hit_s5.argmax(axis=1) + 1, 10**6)
    in_m3_150 = (dev_c == gold[:, None]).any(axis=1)
    in_m3_100 = (dev_c[:, :100] == gold[:, None]).any(axis=1)
    in_stage1_200 = (stage1_c == gold[:, None]).any(axis=1)
    ceiling = {
        "rank_buckets_150": {"m3_csls_nested": buckets(base_rank), "m3": buckets(m3_ranks), "ce_large_s7_alone": buckets(large_ranks),
                             "bm25f_stage1": buckets(bm25f_150)},
        "candidate_count_ceiling": {
            "bm25f_stage1_top": {str(k): int((bm25f <= k).sum()) for k in (100, 150, 200)},
            "stage5_rerank_top": {str(k): int((s5_rank <= k).sum()) for k in (100, 150, 200)},
            "m3_candidates": {"100 (stage-5+dense top-100)": int(in_m3_100.sum()), "150 (+50 bi-encoder extras)": int(in_m3_150.sum())},
            "union_m3_150_and_stage1_200": int((in_m3_150 | in_stage1_200).sum()),
            "stage1_200_not_in_m3_150": int((in_stage1_200 & ~in_m3_150).sum()),
            "queries": int(n)},
    }
    rb = ceiling["rank_buckets_150"]["m3_csls_nested"]
    ceiling["decision_line"] = {"m3_csls_ranks_11_150": rb["ranks_11_150"], "m3_csls_outside_150": rb["outside"],
                                "outside_but_in_stage1_200": int((~in_m3_150 & in_stage1_200).sum())}

    # B: variants + CSLS (identity + P1 CSLS grid), P1 nested rule per variant
    grid = variant_grid()
    per_variant, fold_hits, rank_mats = {}, {}, {}
    for v in VARIANTS:
        t = time.time()
        ranks = per_fold_rank_matrix(*scores[v], dev_c, test_c, gold, fold_of, grid)
        rank_mats[v] = ranks
        fh = np.stack([(ranks[:, fold_of == f] <= 10).sum(axis=1) for f in folds], axis=1)
        fold_hits[v] = fh
        out_rank = np.empty(n, dtype=np.int64)
        picks = []
        for f in folds:
            best = nested_pick(fh, folds, f)
            out_rank[fold_of == f] = ranks[best, fold_of == f]
            picks.append({"outer_fold": int(f), "method": grid[best][0], "params": grid[best][1]})
        hit = out_rank <= 10
        boot = paired_bootstrap(hit, base_hit, RESAMPLES, BOOT_SEED)
        per_variant[v] = {"stack_only_hits_at_10": int((ranks[0] <= 10).sum()), "with_csls_nested_hits_at_10": int(hit.sum()),
                          "difference_vs_m3_csls": int(hit.sum() - base_hit.sum()),
                          "ci95_queries": [round(x * n, 1) for x in boot["ci95"]], "wins": boot["wins"], "losses": boot["losses"],
                          "csls_selections": picks, "rank_buckets": buckets(out_rank), "seconds": round(time.time() - t, 1)}

    # double-nested selection among {M3+CSLS, s1..s4 + CSLS}: inner score of a variant for outer f = sum over inner g != f of
    # hits on g with CSLS parameters picked on folds not in {f, g}; the picked variant is evaluated on f with parameters picked on
    # folds != f.
    sel_rank, sel_log = np.empty(n, dtype=np.int64), []
    for f in folds:
        inner = {}
        for v in VARIANTS:
            total = 0
            for g in folds:
                if g == f:
                    continue
                best = nested_pick(fold_hits[v], folds, g, exclude=(f,))
                total += int(fold_hits[v][best, list(folds).index(g)])
            inner[v] = total
        chosen = max(VARIANTS, key=lambda v: (inner[v], -VARIANTS.index(v)))  # ties: M3 first
        best = nested_pick(fold_hits[chosen], folds, f)
        sel_rank[fold_of == f] = rank_mats[chosen][best, fold_of == f]
        sel_log.append({"outer_fold": int(f), "inner_hits": inner, "chosen": chosen, "csls": {"method": grid[best][0], "params": grid[best][1]},
                        "outer_hits": int((sel_rank[fold_of == f] <= 10).sum()), "outer_hits_m3_csls": int(base_hit[fold_of == f].sum())})
    sel_hit = sel_rank <= 10
    boot = paired_bootstrap(sel_hit, base_hit, RESAMPLES, BOOT_SEED)
    selection = {"hits_at_10": int(sel_hit.sum()), "m3_csls_hits_at_10": int(base_hit.sum()), "difference": int(sel_hit.sum() - base_hit.sum()),
                 "ci95_queries": [round(x * n, 1) for x in boot["ci95"]], "wins": boot["wins"], "losses": boot["losses"], "folds": sel_log,
                 "rule": "pass if the 95% lower bound of (selected - M3+CSLS) > 0"}
    selection["passed"] = bool(boot["ci95"][0] > 0)

    # variant chosen on all 5 folds (used only if passed): inner = per-variant nested-over-all-folds hits
    full = {v: per_variant[v]["with_csls_nested_hits_at_10"] for v in VARIANTS}
    final_variant = max(VARIANTS, key=lambda v: (full[v], -VARIANTS.index(v)))
    final_idx = int(np.argmax(fold_hits[final_variant].sum(axis=1)))
    selection["final_if_passed"] = {"variant": final_variant, "csls": {"method": grid[final_idx][0], "params": grid[final_idx][1]}}

    record = {"step0": step0, "ceiling": ceiling, "variants": per_variant, "nested_selection": selection,
              "variant_grid": [{"method": m, "params": p} for m, p in grid],
              "bootstrap": {"resamples": RESAMPLES, "seed": BOOT_SEED}, "fit": fit_record,
              "operation_sha256": sha(__file__), "elapsed_seconds_evaluate": round(time.time() - started, 1),
              "scope": "CPU only, saved scores, no GPU/API/submission/commit. Stack OOF reused across nested levels as in P1."}
    write(OUT / "summary.json", record)
    print(json.dumps({"step0": {k: step0[k] for k in ("m3_dev_hits_at_10", "m3_csls_nested_hits_at_10", "reproduced")},
                      "decision_line": ceiling["decision_line"], "candidate_count_ceiling": ceiling["candidate_count_ceiling"]}, indent=1))
    for v, r in per_variant.items():
        print(v, "stack", r["stack_only_hits_at_10"], "+csls", r["with_csls_nested_hits_at_10"], r["difference_vs_m3_csls"], r["ci95_queries"],
              "W/L", r["wins"], r["losses"])
    print("selection", {k: selection[k] for k in ("hits_at_10", "difference", "ci95_queries", "wins", "losses", "passed")},
          [x["chosen"] for x in sel_log])


# ------------------------------------------------------------------------------------------------------------ candidate

def candidate(args):
    import u50_feature_eval as evaluation
    import u50_score_upgrade as base
    from hubness_rerank_probe import Bank
    from reviewmatch.predictions import validate_prediction_file, write_predictions

    summary = json.loads((OUT / "summary.json").read_text())
    if not summary["nested_selection"]["passed"]:
        print("Nested selection did not pass: no test CSV.")
        return
    final = summary["nested_selection"]["final_if_passed"]
    v = final["variant"]
    test_s = np.load(P1 / "scores.npz")["test_scores"] if v == "m3" else np.load(CACHE / f"{v}.npz")["test_scores"]
    if v == "s3":
        raise NotImplementedError("s3 on the test-only bank needs a refit on hub_test_only features; not built")
    test_c = np.load(CACHE / "base.npz")["test_candidates"]
    mean_test = test_s.mean(axis=0)
    bank = Bank(mean_test / mean_test.std(), test_c)
    new = bank.apply(final["csls"]["method"], final["csls"]["params"])
    top = np.take_along_axis(test_c, np.argsort(-new, axis=1, kind="stable")[:, :10], axis=1)
    context = evaluation.load_u50("../project_release", "runs/bm25_baseline_20261028", "experiments/u50_feature_eval.json")
    bound = base.bind_inputs(context["plan"], context["dataset"])
    item_ids = bound["item_ids"]
    signals = base.load_split(bound, "test", context["dataset"].test)
    path = OUT / f"test_predictions_{v}_csls_candidate.csv"
    write_predictions(path, signals["query_ids"], [[item_ids[i] for i in row] for row in top], item_ids)
    checked = validate_prediction_file(path, signals["query_ids"], item_ids)
    positions = set(item_ids)
    with open(path, newline="") as handle:
        rows = list(csv.reader(handle))
    summary["candidate_csv"] = {"path": str(path), "sha256": sha(path), "validation": checked, "rows": len(rows) - 1, "columns": len(rows[0]),
                                "query_order_equal": [r[0] for r in rows[1:]] == list(signals["query_ids"]),
                                "all_rows_10_unique": all(len(set(r[1:])) == 10 for r in rows[1:]),
                                "all_ids_in_catalog": all(i in positions for r in rows[1:] for i in r[1:]), "submitted": False}
    write(OUT / "summary.json", summary)
    print(json.dumps(summary["candidate_csv"], indent=1))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["fit", "evaluate", "candidate"])
    args = parser.parse_args()
    if Path.cwd().resolve() != ROOT:
        parser.error("Run from the final_project root")
    {"fit": fit, "evaluate": evaluate, "candidate": candidate}[args.command](args)
