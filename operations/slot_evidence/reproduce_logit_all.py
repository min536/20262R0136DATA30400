"""Rebuild the best Kaggle submission (public 0.89132, SHA-256 d9fac9e7...) from the earlier stage. Does not submit.

This replaces the last step of operations/ceiling/reproduce_final.py (the document-slot reorder with three
fixed weights) by a fitted one. Everything before it is unchanged and is read from that script's output.

The step:
  1. A candidate "has documents" when it is the product of a training bundle. Only those candidates move, and
     only among the top-10 positions that such candidates already hold; every other position is kept.
  2. Evidence between the query's reviews and the candidate's own training reviews: 3 text similarities
     (TF-IDF fitted on training reviews), 10 review-time statistics, rating gap, verified-purchase gap and
     helpful-vote gap. Each is standardized over all 20,000 training documents and also given as -log rank.
  3. A conditional logit (L2 0.01; base score plus the 32 evidence columns) is fitted on a simulation built
     from the labeled, product-disjoint DEV queries: the query keeps reviews 1-3 of its bundle and reviews 4-5
     stand in as the gold product's document. Test labels are never used.
  4. The fitted model scores the test candidates (query = 5 reviews, document = 5 training reviews).

Run from the project root (about 12 minutes on CPU):
  .venv-rerank/bin/python operations/slot_evidence/reproduce_logit_all.py --final-run RUN/final_run --out RUN/logit_all
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import evidence as ev  # noqa: E402
from evidence import FEATURES, io  # noqa: E402
import models as md  # noqa: E402

from export import emit  # noqa: E402
from scoring import top  # noqa: E402

QUERY_REVIEWS, DOCUMENT_REVIEWS = (0, 1, 2), (3, 4)  # DEV simulation split of a five-review bundle
ALL_REVIEWS = (0, 1, 2, 3, 4)
RECORDED = HERE / "recorded_logit_all.json"
EXPECTED = {
    "dev_hits_before": 3333,
    "simulation_hits_fixed_weights": 3560,
    "simulation_hits": 3639,
    "parent_sha256": "f375e37085b0b64233ca4f93a34a72aa5ff9369f1741e0064244bf457336418d",
    "previous_final_sha256": "1aef91f463d24dbb775050b0e78927073bc07c5364f2a8a86132dab2908e5040",
    "final_sha256": "d9fac9e7538bd6796593da1492cf40c7f44e255848cdaeeb75b2f11c76baf877",
}
T0 = time.monotonic()


def say(tag: str, obj: object) -> None:
    print(f"SLOT [{time.monotonic() - T0:6.0f}s]", tag, json.dumps(obj, ensure_ascii=False), flush=True)


def progress(*args: object) -> None:
    print("SLOT", *args, flush=True)


def simulation(pool: list, doc_of_item, item_of_doc, base: np.ndarray, use_recorded: bool) -> tuple:
    """Fit on DEV; returns the coefficients and the cross-fitted simulation hit count."""
    c, gold, folds, qids = io.binding("dev")
    hits_before = int((top(base, c) == gold[:, None]).any(1).sum())
    io.check(hits_before == EXPECTED["dev_hits_before"], "DEV hits before the slot step differ")
    by_q = {rec["query_id"]: rec for rec in pool}
    queries = [by_q[q] for q in qids]
    gold_doc = doc_of_item[gold]
    io.check((gold_doc >= 0).all(), "simulation needs a document for every gold product")
    feat = ev.build(ev.Side(queries, QUERY_REVIEWS), ev.Side(pool, DOCUMENT_REVIEWS),
                    doc_of_item, item_of_doc, c, base, log=progress)
    same = feat["comp_doc"] == gold_doc[:, None]
    y = np.where(same.any(1), same.argmax(1), -1)
    _, inside, _ = md.base_columns(feat, base)
    y = np.where((y >= 0) & inside[np.arange(len(y)), np.maximum(y, 0)], y, -1)

    fixed = (md.refill(base, c, feat, md.codex_scores(feat, base), inside) == gold[:, None]).any(1)
    io.check(int(fixed.sum()) == EXPECTED["simulation_hits_fixed_weights"], "fixed-weight simulation differs")
    x = md.matrix(feat, base, FEATURES)
    score = np.full(inside.shape, -np.inf)
    for fold in np.unique(folds):  # each query is scored by a model that did not see it
        held = folds == fold
        score[held] = x[held] @ md.fit_logit(x[~held], inside[~held], y[~held])
    hits = int((md.refill(base, c, feat, score, inside) == gold[:, None]).any(1).sum())
    beta = md.fit_logit(x, inside, y)
    recorded = np.asarray(io.load(RECORDED)["coefficients"])
    drift = float(np.abs(beta - recorded).max())
    say("DEV", {"hits_before": hits_before, "simulation_fixed_weights": int(fixed.sum()), "simulation_hits": hits,
                "fitted_on_queries": int((y >= 0).sum()),
                "max_abs_difference_from_recorded_coefficients": drift, "using_recorded": use_recorded})
    io.check(hits == EXPECTED["simulation_hits"], "simulation hits differ from the recorded run")
    return (recorded if use_recorded else beta), hits


def main(final_run: Path, out: Path, use_recorded: bool) -> None:
    io.seed_all()
    out.mkdir(parents=True, exist_ok=False)
    with np.load(final_run / "pre_slot_scores.npz", allow_pickle=False) as z:
        dev, test = z["dev"].astype(np.float64), z["test"].astype(np.float64)
    pool = io.load(io.RELEASE / "train_gold.json")
    catalog = io.load(io.RELEASE / "catalog.json")
    doc_of_item, item_of_doc = ev.documents_index(pool, catalog)
    beta, hits = simulation(pool, doc_of_item, item_of_doc, dev / dev.std(), use_recorded)

    c, ids, qids = io.binding("test")
    before = top(test, c)
    io.check(np.array_equal(io.read_csv(final_run / "before_slot_reorder" / io.NAME, ids, qids), before),
             "scores do not match the CSV written before the slot step")
    base = test / test.std()
    records = io.load(io.RELEASE / "test_queries.json")
    io.check([r["query_id"] for r in records] == qids, "test order")
    feat = ev.build(ev.Side(records, ALL_REVIEWS), ev.Side(pool, ALL_REVIEWS),
                    doc_of_item, item_of_doc, c, base, log=progress)
    _, inside, _ = md.base_columns(feat, base)
    pred = md.refill(base, c, feat, md.matrix(feat, base, FEATURES) @ beta, inside)
    active = np.take_along_axis(feat["mask"], feat["old"], axis=1)[:, :10]
    io.check(np.array_equal(pred[~active], before[~active]), "a position without training reviews moved")
    io.check(np.array_equal(doc_of_item[pred] >= 0, active), "document positions changed")
    sha = emit(out / "final", qids, ids, pred)
    say("FINAL_CSV", {"path": str(out / "final" / io.NAME), "sha256": sha,
                      "matches_recorded": sha == EXPECTED["final_sha256"]})
    names = ["base", "outside"] + [f"z:{n}" for n in FEATURES] + [f"lr:{n}" for n in FEATURES]
    io.save(out / "reproduce_summary.json", {
        "simulation_hits": hits, "final_sha256": sha, "expected": EXPECTED,
        "settings": {"l2": md.PENALTY, "evidence": list(FEATURES), "query_reviews": QUERY_REVIEWS,
                     "document_reviews": DOCUMENT_REVIEWS, "used_recorded_coefficients": use_recorded},
        "coefficients": dict(zip(names, beta.tolist())),
        "queries_with_a_movable_position": int(active.any(1).sum()),
        "submitted_by_script": False})
    io.check(sha == EXPECTED["final_sha256"], "CSV differs from the recorded submission (see reproduce_summary.json)")
    print("SLOTDONE", flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    cli.add_argument("--final-run", type=Path, required=True,
                     help="output folder of operations/ceiling/reproduce_final.py")
    cli.add_argument("--out", type=Path, required=True, help="new output folder")
    cli.add_argument("--use-recorded-logit", action="store_true",
                     help="score with the coefficients recorded on 2026-12-18 instead of the refitted ones")
    args = cli.parse_args()
    main(args.final_run.resolve(), args.out.resolve(), args.use_recorded_logit)
