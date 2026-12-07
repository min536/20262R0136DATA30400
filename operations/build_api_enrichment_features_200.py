"""Build the 3 API enrichment features (enrich_bm25, enrich_novel_idf, enrich_novel_share) over the 200-candidate DEV and Test pools.

CPU only, 0 API calls. Reuses exact math from operations/api_enrichment.py (build_features) with
precomputed per-product token dicts for fast Test (19,858 x 200) scoring, and verifies exact candidate
alignment with build_base8_200 (the current 200-candidate DEV/Test stack).
"""

import argparse
from collections import Counter
import gc
import math
from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "operations"))
sys.path.insert(0, str(ROOT / "src"))

import api_enrichment as api  # noqa: E402
from build_p3_final_submission import build_base8_200  # noqa: E402
from eval_p4_ranker_precheck import A2_EXTRA_DIR  # noqa: E402
from reviewmatch.artifacts import read_json, write_json  # noqa: E402
from reviewmatch.data import sha256_file  # noqa: E402
from reviewmatch.text import combine_metadata, combine_reviews, tokenize  # noqa: E402
import u50_feature_eval as evaluation  # noqa: E402
import u50_score_upgrade as base  # noqa: E402


def precompute_enrichment_index(catalog, items, feature_settings):
    """Precompute label-free, query-free per-item enrichment BM25 & novel IDF tables from catalog + items.jsonl."""
    k1 = float(feature_settings["bm25"]["k1"])
    b = float(feature_settings["bm25"]["b"])
    position = {item["item_id"]: i for i, item in enumerate(catalog)}
    enrich, novel = {}, {}
    for record in items:
        i = position[record["item_id"]]
        tokens = Counter(token for term in record["terms"] for token in term.split())
        own = set(tokenize(combine_metadata(catalog[i])))
        enrich[i] = tokens
        novel[i] = frozenset(token for token in tokens if token not in own)
    frequency = Counter(token for tokens in enrich.values() for token in tokens)
    n_records = len(enrich)
    idf = {token: math.log1p((n_records - df + 0.5) / (df + 0.5)) for token, df in frequency.items()}
    average = (sum(sum(tokens.values()) for tokens in enrich.values()) / n_records) if n_records else 1.0
    average = average or 1.0

    # Per-item precomputed maps: (bm25_contrib_by_token, novel_idf_by_token, novel_count)
    item_tables = {}
    for i, tokens in enrich.items():
        length = sum(tokens.values())
        denom_base = k1 * (1.0 - b + b * length / average)
        bm25_map = {t: idf[t] * tf * (k1 + 1.0) / (tf + denom_base) for t, tf in tokens.items()}
        nov_map = {t: idf[t] for t in novel[i]}
        item_tables[i] = (bm25_map, nov_map, len(novel[i]))
    return item_tables, {"n_records": n_records, "vocab_size": len(idf), "avg_enrich_tokens": round(average, 4)}


def build_features_fast(queries, candidates, item_tables):
    """Exact equivalent of api_enrichment.build_features (float32, NaN when product has no record)."""
    features = np.full((*candidates.shape, 3), np.nan, dtype=np.float32)
    for q, row in enumerate(queries):
        review = set(tokenize(combine_reviews(row)))
        cand_row = candidates[q].tolist()
        for c, i in enumerate(cand_row):
            table = item_tables.get(i)
            if table is None:
                continue
            bm25_map, nov_map, n_nov = table
            if not bm25_map:
                features[q, c, 0] = 0.0
                features[q, c, 1] = 0.0
                features[q, c, 2] = 0.0
                continue
            bm25_sum = 0.0
            for t, w in bm25_map.items():
                if t in review:
                    bm25_sum += w
            nov_idf_sum = 0.0
            nov_hits = 0
            if n_nov:
                for t, w in nov_map.items():
                    if t in review:
                        nov_idf_sum += w
                        nov_hits += 1
            features[q, c, 0] = bm25_sum
            features[q, c, 1] = nov_idf_sum
            features[q, c, 2] = (nov_hits / n_nov) if n_nov else 0.0
    return features


def run_self_test(plan):
    """Verify fast implementation matches api_enrichment.build_features exactly and aligns with real DEV 200 candidates."""
    t0 = time.time()
    context = evaluation.load_u50("../project_release", "runs/bm25_baseline_20261028", "experiments/u50_feature_eval.json")
    dataset = context["dataset"]
    dev = context["dev"]
    bound = base.bind_inputs(context["plan"], dataset)
    bound["plan_screen"] = context["plan"]["screen"]
    dev_signals = base.load_split(bound, "dev", dev)
    dev_extra50 = np.load(A2_EXTRA_DIR / "dev_extra50_rows.npy", allow_pickle=False)
    dev_c, _ = build_base8_200(dev_signals, bound, "dev", dev_extra50)
    assert dev_c.shape == (4000, 200)

    # Synthetic enrichment records on 100 items appearing in first 20 DEV queries (0 API calls)
    sample_items = sorted({int(x) for x in dev_c[:20].ravel().tolist()})[:100]
    synth_records = [
        {"item_id": dataset.catalog[idx]["item_id"], "terms": ["kitchen mug", "gift cup", "coffee"] if k % 2 == 0 else []}
        for k, idx in enumerate(sample_items)
    ]
    ref = api.build_features(dev[:20], dataset.catalog, dev_c[:20], synth_records, plan["features"])
    tables, stats = precompute_enrichment_index(dataset.catalog, synth_records, plan["features"])
    fast = build_features_fast(dev[:20], dev_c[:20], tables)
    assert ref.shape == fast.shape == (20, 200, 3)
    np.testing.assert_allclose(np.nan_to_num(ref, nan=-999.0), np.nan_to_num(fast, nan=-999.0), rtol=1e-6, atol=1e-6)
    assert np.array_equal(np.isnan(ref), np.isnan(fast))
    assert not np.isinf(fast).any()
    print(
        f"SELF-TEST PASS ({time.time() - t0:.1f}s): exact match vs api_enrichment.build_features on 20x200 real DEV candidates "
        f"(non-NaN share={float((~np.isnan(fast[:, :, 0])).mean()):.4f}, stats={stats})",
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--plan", type=Path, default=Path("experiments/api_enrichment.json"))
    parser.add_argument("--items", type=Path, help="Collected items.jsonl from api_enrichment.py collect")
    parser.add_argument("--output", type=Path, help="Output directory for dev/test 200-candidate feature .npz files")
    parser.add_argument("--dev-only", action="store_true", help="Build DEV (4000, 200, 3) only (before DEV gate passes)")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--self-test", action="store_true", help="Run synthetic verification with 0 API calls")
    args = parser.parse_args()

    plan = read_json(args.plan)
    if args.self_test:
        run_self_test(plan)
        return
    if args.items is None or args.output is None:
        parser.error("--items and --output are required unless --self-test is passed")

    t0 = time.time()
    items = api.read_jsonl(args.items)
    items_sha = sha256_file(args.items)
    plan_sha = sha256_file(args.plan)
    names = np.asarray(plan["features"]["names"])

    context = evaluation.load_u50("../project_release", "runs/bm25_baseline_20261028", "experiments/u50_feature_eval.json")
    dataset = context["dataset"]
    dev = context["dev"]
    test = dataset.test
    bound = base.bind_inputs(context["plan"], dataset)
    bound["plan_screen"] = context["plan"]["screen"]
    dev_signals = base.load_split(bound, "dev", dev)
    dev_qids = np.asarray(dev_signals["query_ids"])
    dev_extra50 = np.load(A2_EXTRA_DIR / "dev_extra50_rows.npy", allow_pickle=False)
    dev_c, _ = build_base8_200(dev_signals, bound, "dev", dev_extra50)
    del dev_signals

    item_tables, idx_stats = precompute_enrichment_index(dataset.catalog, items, plan["features"])
    dev_feat = build_features_fast(dev, dev_c, item_tables)
    assert dev_feat.shape == (4000, 200, 3) and not np.isinf(dev_feat).any()

    if args.output.exists() and not args.overwrite:
        raise FileExistsError(f"{args.output} exists; pass --overwrite")
    args.output.mkdir(parents=True, exist_ok=True)
    dev_path = args.output / "dev_features_4000x200x3.npz"
    np.savez(dev_path, query_ids=dev_qids, candidates=dev_c.astype(np.int32), features=dev_feat, names=names)
    summary = {
        "api_calls_made_by_this_command": 0,
        "plan": str(args.plan),
        "plan_sha256": plan_sha,
        "items_jsonl": str(args.items),
        "items_jsonl_sha256": items_sha,
        "script_sha256": sha256_file(__file__),
        "index_stats": idx_stats,
        "names": names.tolist(),
        "dev": {
            "path": str(dev_path),
            "sha256": sha256_file(dev_path),
            "shape": list(dev_feat.shape),
            "missing_share": round(float(np.isnan(dev_feat[:, :, 0]).mean()), 6),
        },
        "test": None,
    }
    del dev_feat, dev_c
    gc.collect()

    if not args.dev_only:
        test_signals = base.load_split(bound, "test", test)
        test_qids = np.asarray(test_signals["query_ids"])
        test_prebuilt = base.build_candidates(test_signals, bound["plan_screen"])
        test_extra50 = np.load(A2_EXTRA_DIR / "test_extra50_rows.npy", allow_pickle=False)
        test_c, _ = build_base8_200(test_signals, bound, "test", test_extra50, prebuilt=test_prebuilt)
        del test_signals, test_prebuilt
        test_feat = build_features_fast(test, test_c, item_tables)
        assert test_feat.shape == (19858, 200, 3) and not np.isinf(test_feat).any()
        test_path = args.output / "test_features_19858x200x3.npz"
        np.savez(test_path, query_ids=test_qids, candidates=test_c.astype(np.int32), features=test_feat, names=names)
        summary["test"] = {
            "path": str(test_path),
            "sha256": sha256_file(test_path),
            "shape": list(test_feat.shape),
            "missing_share": round(float(np.isnan(test_feat[:, :, 0]).mean()), 6),
        }

    summary["elapsed_seconds"] = round(time.time() - t0, 1)
    write_json(args.output / "summary.json", summary)
    print(f"Built API 200-cand features in {args.output} ({summary['elapsed_seconds']}s): dev missing={summary['dev']['missing_share']}", flush=True)


if __name__ == "__main__":
    main()
