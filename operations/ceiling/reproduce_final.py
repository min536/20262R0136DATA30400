"""Rebuild the best Kaggle submission (public 0.87994, SHA-256 1aef91f4...) from archived ranker scores. Does not submit.

This is the direct path with the selected settings fixed. The search that selected them is in the other
modules of this folder (protocol.md and the *_plan.md files describe each stage).

Pipeline (CPU, a few minutes):
  1. Equal-weight mix of ranker C (23 features, DeBERTa first window on all 200 candidates' extra 50) and
     ranker E (26 features, with ELECTRA-large), both LambdaMART scores on the same 200 candidates.
  2. Neighbor evidence: for each candidate, the 3/8/24 most similar *other* training products (title+features
     TF-IDF, the candidate's own hash group excluded) lend their reviews; review-text similarity, three review-time
     statistics, rating gap and text x time are standardized per query.
  3. A conditional logit (L2 0.1, base score plus the 18 neighbor features) fitted on the labeled DEV queries.
  4. CSLS hub penalty (k=20, strength 0.2, reference = the mixed ranker score) and a soft competition penalty
     from other queries (beta 1.5, weight 2.5). No labels are used.
  5. Document-slot reorder: candidates that have training reviews are reordered among the positions they already
     hold, using their own reviews (text 0.1, date 0.75, rating 0.1). Other candidates keep their positions.

Run from the project root:
  .venv-rerank/bin/python operations/ceiling/reproduce_final.py --out runs/NEW_FOLDER
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

import families
import final_grid
import inputs as io
import slot_data
import slots
import time_bank as tb
from bridge import feature
from export import emit
from neighbors import data
from scoring import DEFAULT, Competitors, Labels, Rule, top

MIX_WEIGHTS = {"C": 0.5, "E": 0.5}
FIELDS = families.GROUPS["rich"]
L2_COST = 0.1
HUB_SOURCE = "base"
RULE = Rule(k=20, strength=0.2, beta=1.5, weight=2.5)
SLOT_PARAMETERS = (0.1, 0.75, 0.1)  # text, date, rating
RECORDED_LOGIT = Path(__file__).resolve().parent / "recorded_logit_C_E50_rich.json"
EXPECTED = {
    "dev_baseline_hits": 3240,
    "dev_hits": 3333,
    "parent_sha256": "f375e37085b0b64233ca4f93a34a72aa5ff9369f1741e0064244bf457336418d",
    "final_sha256": "1aef91f463d24dbb775050b0e78927073bc07c5364f2a8a86132dab2908e5040",
}


def say(tag: str, obj: object) -> None:
    print("FINAL", tag, json.dumps(obj, ensure_ascii=False), flush=True)


def ranker_scores(path: Path, mode: str) -> np.ndarray:
    with np.load(path, allow_pickle=False) as z:
        if mode == "dev":
            return z["dev_scores"].astype(float)
        fold_models = z["test_scores"]
        io.check(fold_models.shape == (5, 19858, 200), f"bad test score tensor in {path.name}")
        return fold_models.mean(0, dtype=np.float64)


def mixed(sources: dict, mode: str) -> np.ndarray:
    """Same arithmetic as scoring.combine: each ranker is scaled by weight / its standard deviation."""
    value = None
    for key, weight in MIX_WEIGHTS.items():
        a = ranker_scores(sources[key], mode)
        io.check(np.isfinite(a).all() and a.std() > 0, f"degenerate scores: {key}")
        piece = a * (weight / a.std())
        value = piece if value is None else value + piece
    return value / value.std()


def neighbor_features(mode: str, c: np.ndarray, qids: list) -> dict:
    """Standardized neighbor evidence, the same computation as time_bank.build followed by families.bank."""
    cat, groups, bank, train, queries = data(mode, qids)
    stars = tb.ratings(mode, qids, bank)
    raw = {f"{name}{k}": np.full(c.shape, np.nan, np.float32) for name in tb.FIELDS for k in tb.K}
    used = np.unique(c)
    for group in range(5):
        eligible = np.flatnonzero(groups[bank] != group)
        source = bank[eligible]
        targets = used[groups[used] == group]
        near, weights = tb.lookup24(cat, source, targets)
        io.check((groups[source[near[targets]]] != group).all(), "held-out hash group among neighbors")
        io.check(not np.isin(source, targets).any(), "a candidate is its own neighbor")
        tb.accumulate(c, group, groups, near, weights, eligible, train, queries, stars, raw)
        print("neighbors", mode, "group", group, "pool", len(eligible), flush=True)
    io.check(all(np.isfinite(a).all() for a in raw.values()), "missing neighbor features")
    z = {name: feature(value) for name, value in raw.items()}
    for k in tb.K:
        z[f"match{k}"] = np.clip(z[f"text{k}"] * z[f"time{k}"], -3.0, 3.0)
    return z


def postprocess(original: np.ndarray, fused: np.ndarray, c: np.ndarray) -> np.ndarray:
    return final_grid.transform(HUB_SOURCE, RULE, Competitors(fused, c), Competitors(original, c))


def main(out: Path, sources: dict, use_recorded: bool = False) -> None:
    io.seed_all()
    for path in sources.values():
        io.check(path.is_file(), f"missing archived ranker scores: {path}")
    out.mkdir(parents=True, exist_ok=False)

    # ---- DEV: fit the logit, reproduce the recorded hit counts ----
    c_dev, gold, folds, qids_dev = io.binding("dev")
    labels = Labels(c_dev, gold)
    where = np.where(labels.present, labels.which, 200)
    baseline = labels.ranks(Competitors(ranker_scores(sources["C"], "dev") / ranker_scores(sources["C"], "dev").std(),
                                        c_dev).apply(DEFAULT))
    io.check(int((baseline <= 10).sum()) == EXPECTED["dev_baseline_hits"], "baseline DEV hits differ")
    raw_dev = mixed(sources, "dev")
    z_dev = neighbor_features("dev", c_dev, qids_dev)
    x_dev = np.stack([raw_dev] + [z_dev[field] for field in FIELDS], axis=2)
    model = {"fields": FIELDS, "full": families.fit(x_dev, where, L2_COST).tolist(),
             "folds": {str(f): families.fit(x_dev[folds != f], where[folds != f], L2_COST).tolist() for f in np.unique(folds)}}
    recorded = io.load(RECORDED_LOGIT)
    io.check(recorded["fields"] == FIELDS, "recorded coefficients use other fields")
    drift = max(float(np.abs(np.asarray(model["full"]) - np.asarray(recorded["full"])).max()),
                *(float(np.abs(np.asarray(model["folds"][f]) - np.asarray(recorded["folds"][f])).max()) for f in model["folds"]))
    say("LOGIT", {"max_abs_difference_from_recorded_coefficients": drift, "using_recorded": use_recorded})
    if use_recorded:  # exact replay on machines whose optimizer output differs in the last digits
        model = {"fields": FIELDS, "full": recorded["full"], "folds": recorded["folds"]}
    fused_dev = families.weighted(raw_dev, z_dev, model, "dev", folds)  # each query scored by the model that did not see it
    dev_values = postprocess(raw_dev, fused_dev, c_dev)
    dev_ranks = labels.ranks(dev_values)
    dev_hits = int((dev_ranks <= 10).sum())
    say("DEV", {"baseline_hits": EXPECTED["dev_baseline_hits"], "hits": dev_hits})
    io.check(dev_hits == EXPECTED["dev_hits"], "DEV hits differ from the recorded run")

    # On the product-disjoint DEV no gold product has training reviews, so the slot reorder must leave gold ranks unchanged.
    catalog = io.load(io.RELEASE / "catalog.json")
    q, d, doc = slot_data.pairs("real", catalog, qids_dev)
    real = slot_data.evidence(c_dev, q, d, doc)
    scaled = dev_values / dev_values.std()
    order = slots.Permutation(scaled, real["mask"]).order(slots.addition(real, *SLOT_PARAMETERS))
    io.check(np.array_equal(slots.ranks(order, labels), dev_ranks), "slot reorder changed gold ranks on DEV")
    del x_dev, z_dev, fused_dev, real

    # ---- test ----
    c_test, catalog_ids, qids_test = io.binding("test")
    raw_test = mixed(sources, "test")
    z_test = neighbor_features("test", c_test, qids_test)
    fused_test = families.weighted(raw_test, z_test, model, "test")
    values = postprocess(raw_test, fused_test, c_test)
    io.check(np.isfinite(values).all(), "non-finite test scores")
    parent_sha = emit(out / "before_slot_reorder", qids_test, catalog_ids, top(values, c_test))
    say("PARENT_CSV", {"sha256": parent_sha, "matches_recorded": parent_sha == EXPECTED["parent_sha256"]})

    q, d, doc = slot_data.pairs("test", catalog, qids_test)
    evidence = slot_data.evidence(c_test, q, d, doc)
    job = slots.Permutation(values / values.std(), evidence["mask"])
    order = job.order(slots.addition(evidence, *SLOT_PARAMETERS))
    job.check(order)
    final_sha = emit(out / "final", qids_test, catalog_ids, np.take_along_axis(c_test, order[:, :10], axis=1))
    say("FINAL_CSV", {"path": str(out / "final" / io.NAME), "sha256": final_sha,
                      "matches_recorded": final_sha == EXPECTED["final_sha256"]})
    # Scores before the slot step, read by operations/slot_evidence/reproduce_logit_all.py.
    np.savez_compressed(out / "pre_slot_scores.npz", dev=dev_values, test=values)
    io.save(out / "reproduce_summary.json", {
        "dev_hits": dev_hits, "dev_baseline_hits": EXPECTED["dev_baseline_hits"],
        "parent_sha256": parent_sha, "final_sha256": final_sha, "expected": EXPECTED,
        "settings": {"mix": MIX_WEIGHTS, "fields": FIELDS, "l2": L2_COST, "hub_source": HUB_SOURCE, "rule": RULE._asdict(),
                     "slot_parameters": SLOT_PARAMETERS},
        "logit_full": dict(zip(["base", *FIELDS], model["full"])),
        "ranker_scores": {key: {"path": str(path), "sha256": io.sha(path)} for key, path in sources.items()},
        "submitted_by_script": False})
    io.check(parent_sha == EXPECTED["parent_sha256"] and final_sha == EXPECTED["final_sha256"],
             "CSV differs from the recorded submission (see reproduce_summary.json)")
    print("FINALDONE", flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    cli.add_argument("--out", type=Path, required=True, help="new output folder")
    cli.add_argument("--ranker-c", type=Path, default=io.SOURCE["C"], help="npz with dev_scores and test_scores of ranker C")
    cli.add_argument("--ranker-e", type=Path, default=io.SOURCE["E"], help="npz with dev_scores and test_scores of ranker E")
    cli.add_argument("--use-recorded-logit", action="store_true",
                     help="score with the coefficients recorded on 2026-12-18 instead of the refitted ones")
    args = cli.parse_args()
    main(args.out.resolve(), {"C": args.ranker_c, "E": args.ranker_e}, args.use_recorded_logit)
