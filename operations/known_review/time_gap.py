"""Evaluate one nearest-review time feature against the fixed eight-column reranker."""
import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np

from verify_replay import verify


def timestamps(groups, scale):
    return np.array([[r["timestamp"] for r in row] for row in groups], dtype=np.float64) / scale


def closeness(query_times, item_times):
    # Inputs are in seconds. Output axes are query, candidate.
    distances = np.abs(query_times[:, None, :, None] - item_times[:, :, None, :])
    median_gap = np.median(distances.min(axis=-1), axis=-1)
    return -np.log(0.1 + median_gap / (365.25 * 86400))


def raw_feature(query_times, candidates, item_rows, known_times):
    column = np.zeros(candidates.shape, dtype=np.float64)
    for start in range(0, len(candidates), 128):
        chunk = slice(start, start + 128)
        indices = item_rows[candidates[chunk]]
        column[chunk] = np.where(indices >= 0, closeness(query_times[chunk], known_times[indices]), 0)
    return column


def make_item_rows(n_items, item_ids):
    rows = np.full(n_items, -1, dtype=int)
    rows[item_ids] = np.arange(len(item_ids))
    return rows


def dev_split(m, seed):
    if seed == 42:
        return m.splitA, m.splitB, m.tr2, m.K, m.X, m.known
    rng = np.random.default_rng(seed)
    a, b = [], []
    for row in m.dev:
        perm = rng.permutation(5)
        a.append([row["reviews"][i] for i in perm[:3]])
        b.append([row["reviews"][i] for i in perm[3:]])
    known_gold = rng.random(m.nq) < 0.45
    tr = [[row["reviews"][i] for i in rng.permutation(5)[:2]] for row in m.training]

    def matrices(groups):
        return m.vec.transform([m.join(reviews) for reviews in groups]).tocsr(), np.asarray([m.summ(x) for x in groups])

    xa, qa = matrices(a)
    xb, qb = matrices(b)
    xt, qt = matrices(tr)
    docs = {it: (xt, qt, r) for r, it in enumerate(m.tr_item)}
    docs.update({int(m.gold[q]): (xb, qb, q) for q in np.flatnonzero(known_gold)})
    known, rr, tg, rg = m.evidence(xa, qa, m.dev_c, docs)
    return a, b, tr, known_gold, m.design(m.base, known, rr, tg, rg), known


def csls(scores, candidates):
    from hubness_rerank_probe import Bank
    return Bank(scores / scores.std(), candidates).csls(10, 0.35, "median")


def compare(hit, reference):
    delta = hit.astype(int) - reference.astype(int)
    rng = np.random.default_rng(42)
    samples = np.concatenate([delta[rng.integers(0, len(delta), (100, len(delta)))].sum(1) for _ in range(100)])
    return {"hits": int(hit.sum()), "delta": int(delta.sum()), "W": int((delta > 0).sum()),
            "L": int((delta < 0).sum()), "ci95": np.percentile(samples, [2.5, 97.5]).tolist()}


def top_one(column, mask, chosen):
    picked = column[np.arange(len(column)), chosen]
    return mask[np.arange(len(column)), chosen] & (picked >= np.where(mask, column, -np.inf).max(1))


def fidelity(m, raw, known, k):
    bins = np.clip(np.searchsorted(m.edges, np.diff(np.sort(m.dev_s, axis=1)[:, -2:], axis=1).ravel(),
                                   side="right") - 1, 0, 9)
    sel = k & m.inpool & (bins >= 8)
    s1 = top_one(raw, known, m.gj)[sel]
    rng = np.random.default_rng(2026)
    rows = list(m.training) + list(m.dev)
    two = [[r["reviews"][i] for i in rng.permutation(5)[:2]] for r in rows]
    group = np.flatnonzero(m.gT)
    three = [[m.dataset.test[q]["reviews"][i] for i in rng.permutation(5)[:3]] for q in group]
    idx = make_item_rows(len(m.pos), [m.pos[r["item_id"]] for r in rows])
    cands = m.test_c[group]
    test_raw = raw_feature(timestamps(three, m.SCALE), cands, idx, timestamps(two, m.SCALE))
    test = top_one(test_raw, idx[cands] >= 0, m.tj[group])
    return {name: {"rank1": int(v.sum()), "n": len(v), "ratio": float(v.mean())}
            for name, v in (("S1_known_conf", s1), ("test_T_3v2", test))}


def evaluate_seed(m, seed, replay):
    a, b, tr, k, x, known = dev_split(m, seed)
    qtime = timestamps(a, m.SCALE)
    kidx = np.flatnonzero(k)
    kt = timestamps(tr + [b[q] for q in kidx], m.SCALE)
    idx = make_item_rows(len(m.pos), m.tr_item + m.gold[kidx].tolist())
    if not np.array_equal(idx[m.dev_c] >= 0, known):
        raise ValueError("Known mask mismatch")
    raw = raw_feature(qtime, m.dev_c, idx, kt)
    if seed == 42:
        reference = m.sc_full
        with np.load(replay / "c50_arrays.npz") as saved:
            if not np.array_equal(reference, saved["sc_dev"]):
                raise ValueError("Reference scores differ from verified replay")
    else:
        reference, _ = m.nested(x)
    before = m.hits(reference)
    after = m.hits(csls(reference, m.dev_c))
    summary = {"seed": seed, "reference": [int(before.sum()), int(after.sum())], "fidelity": fidelity(m, raw, known, k)}

    def trial(column):
        extended = np.dstack((x, m.zin(column, known)))
        scores, _ = m.nested(extended)
        return {"pre": compare(m.hits(scores), before), "post": compare(m.hits(csls(scores, m.dev_c)), after)}

    summary["new_time"] = trial(raw)
    perm = np.random.default_rng(7).permutation(len(kt))
    summary["permuted"] = trial(raw_feature(qtime, m.dev_c, idx, kt[perm]))
    for noise_seed in (12345, 777, 123):
        noise = np.random.default_rng(noise_seed).standard_normal(known.shape).astype(np.float32)
        summary[f"noise_{noise_seed}"] = trial(noise)
    return summary, np.dstack((x, m.zin(raw, known)))


def test_candidate(m, replay, run, design):
    from reviewmatch.predictions import validate_prediction_file, write_predictions
    rows = list(m.training) + list(m.dev)
    idx = make_item_rows(len(m.pos), [m.pos[r["item_id"]] for r in rows])
    if not np.array_equal(idx[m.test_c] >= 0, m.tk):
        raise ValueError("Test known mask mismatch")
    raw = raw_feature(timestamps([r["reviews"] for r in m.dataset.test], m.SCALE), m.test_c, idx,
                      timestamps([r["reviews"] for r in rows], m.SCALE))
    weights = m.fit(design, np.ones(m.nq, bool))
    with np.load(replay / "c50_arrays.npz") as archive:
        weights[1] += archive["w_adj"][1] - archive["w_all"][1]
    scores = np.dstack((m.Xt, m.zin(raw, m.tk))) @ weights
    top = np.argsort(-csls(scores, m.test_c), axis=1, kind="stable")[:, :10]
    ids = [r["item_id"] for r in m.dataset.catalog]
    qids = [r["query_id"] for r in m.dataset.test]
    path = run / "2024320196_final.csv"
    write_predictions(path, qids, [[ids[i] for i in row] for row in np.take_along_axis(m.test_c, top, axis=1)], ids)
    if not validate_prediction_file(path, qids, ids)["valid"]:
        raise ValueError("Prediction CSV validation failed")
    return {"file": path.name, "sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "rows": len(qids)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("replay", type=Path)
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    verify(args.replay)
    # Fresh destination protects baseline arrays from c49's import-time output.
    args.run.mkdir(exist_ok=True)
    if any(p.name != "protocol.json" for p in args.run.iterdir()):
        raise FileExistsError("Use a fresh time-feature output directory")
    (args.run / "c40_arrays.npz").symlink_to(os.path.relpath(args.replay / "c40_arrays.npz", args.run))
    os.environ["KNOWN_REVIEW_RUN"] = str(args.run.resolve())
    import c49_known_logit as m

    result, design = evaluate_seed(m, 42, args.replay)
    lows = [result["new_time"][stage]["ci95"][0] for stage in ("pre", "post")]
    summary = {"primary": result, "passed": all(v > 0 for v in lows)}
    print("PRIMARY", json.dumps(summary), flush=True)
    if any(abs(v) <= 10 for v in lows):
        summary["secondary"], _ = evaluate_seed(m, 43, args.replay)
    if summary["passed"]:
        summary["candidate"] = test_candidate(m, args.replay, args.run, design)
    (args.run / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()
