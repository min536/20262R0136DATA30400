"""Build non-overlapping 12-request API pilot (6 x 200 + 6 x 100 = 1,800 unique products; 0 API calls).

All 12 requests are constructed from catalog.json + experiments/api_enrichment.json via api_enrichment.make_request
and verified with api_enrichment.verify_requests so every collected item is directly reusable via --done in full build.
"""

import argparse
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "operations"))
sys.path.insert(0, str(ROOT / "src"))

import api_enrichment as api  # noqa: E402
from reviewmatch.artifacts import PROJECT_ROOT, read_json, write_json  # noqa: E402
from reviewmatch.data import sha256_file  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--plan", type=Path, default=Path("experiments/api_enrichment.json"))
    parser.add_argument("--catalog", type=Path, default=Path("../project_release/catalog.json"))
    parser.add_argument("--baseline", type=Path, default=Path("runs/bm25_baseline_20261028"))
    parser.add_argument("--output", type=Path, default=Path("runs/api_enrichment_prep_20261206/pilot_12"))
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    plan = read_json(args.plan)
    if plan["sending"].get("enabled") is True:
        raise SystemExit("Expected sending.enabled=false during CPU prep")
    catalog, cat_sha = api.load_catalog(args.catalog, args.baseline)

    settings = plan["product"]
    ordered = sorted(catalog, key=lambda item: item["item_id"])
    ordered = [ordered[i] for i in np.random.default_rng(settings["order_seed"]).permutation(len(ordered))]

    req_200 = [api.make_request(ordered[s : s + 200], plan) for s in range(0, 1200, 200)]
    req_100 = [api.make_request(ordered[s : s + 100], plan) for s in range(1200, 1800, 100)]
    pilot_all = req_200 + req_100

    # Assert exact counts, zero overlap, and 100% verify_requests pass
    ids_200 = [iid for r in req_200 for iid in r["item_ids"]]
    ids_100 = [iid for r in req_100 for iid in r["item_ids"]]
    assert len(req_200) == 6 and len(ids_200) == 1200 and len(set(ids_200)) == 1200
    assert len(req_100) == 6 and len(ids_100) == 600 and len(set(ids_100)) == 600
    assert len(set(ids_200) & set(ids_100)) == 0, "Pilot 200-batch and 100-batch overlap!"
    assert api.verify_requests(pilot_all, catalog, plan) == 12

    # Verify exact --done reuse math: remaining products = 50,000 - 1,800 = 48,200
    done_sim = {
        (item_id, sha, r["version"])
        for r in pilot_all
        for item_id, sha in zip(r["item_ids"], r["item_sha256"])
    }
    rem_200 = api.build_requests(catalog, plan, done=done_sim, batch_size=200)
    rem_100 = api.build_requests(catalog, plan, done=done_sim, batch_size=100)
    assert sum(len(r["item_ids"]) for r in rem_200) == 48200 and len(rem_200) == 241
    assert sum(len(r["item_ids"]) for r in rem_100) == 48200 and len(rem_100) == 482

    if args.output.exists() and not args.overwrite:
        raise FileExistsError(f"{args.output} exists; pass --overwrite")
    args.output.mkdir(parents=True, exist_ok=True)
    api.write_jsonl(args.output / "pilot_200.jsonl", req_200)
    api.write_jsonl(args.output / "pilot_100.jsonl", req_100)
    api.write_jsonl(args.output / "requests.jsonl", pilot_all)

    chars_200 = [len(api.canonical(r["body"]["messages"])) for r in req_200]
    chars_100 = [len(api.canonical(r["body"]["messages"])) for r in req_100]
    counts = api.Ledger(PROJECT_ROOT / plan["ledger"], plan).counts()
    summary = {
        "api_calls_made_by_this_command": 0,
        "sending_enabled": plan["sending"].get("enabled") is True,
        "catalog_sha256": cat_sha,
        "plan_sha256": sha256_file(args.plan),
        "script_sha256": sha256_file(__file__),
        "pilot_structure": {
            "total_requests": 12,
            "total_unique_products": 1800,
            "overlap_between_200_and_100": 0,
            "batch_200": {"requests": 6, "products": 1200, "chars_mean": round(float(np.mean(chars_200)), 1), "chars_max": int(max(chars_200))},
            "batch_100": {"requests": 6, "products": 600, "chars_mean": round(float(np.mean(chars_100)), 1), "chars_max": int(max(chars_100))},
        },
        "reuse_after_pilot": {
            "remaining_products": 48200,
            "remaining_requests_if_batch_200": len(rem_200),
            "total_calls_without_recovery_if_batch_200": 12 + len(rem_200),
            "remaining_requests_if_batch_100": len(rem_100),
            "total_calls_without_recovery_if_batch_100": 12 + len(rem_100),
        },
        "batch_size_selection_rule_preregistered": {
            "choose_200_if": "All 6 batch-200 calls have finish_reason=='stop', timeout/http_error==0, missing_rate <= 2.0%, max completion_tokens <= 12000 (75% of 16000 cap), and sample factuality error <= 5%",
            "else_choose_100_if": "All 6 batch-100 calls satisfy the same gates (total calls <= 532 incl. <= 20 recovery)",
            "else": "Pause and diagnose prompt/max_terms before full run",
        },
        "files_sha256": {
            "requests.jsonl": sha256_file(args.output / "requests.jsonl"),
            "pilot_200.jsonl": sha256_file(args.output / "pilot_200.jsonl"),
            "pilot_100.jsonl": sha256_file(args.output / "pilot_100.jsonl"),
        },
        "ledger": counts,
    }
    write_json(args.output / "summary.json", summary)
    print(
        f"Built non-overlapping pilot12 in {args.output} (0 API calls, verified 12/12):\n"
        f"  6 x 200 (1,200) + 6 x 100 (600) = 1,800 unique products (overlap=0)\n"
        f"  requests.jsonl SHA: {summary['files_sha256']['requests.jsonl']}\n"
        f"  Reuse remaining: 48,200 products -> 241 calls (b=200, total 253) or 482 calls (b=100, total 494)",
        flush=True,
    )


if __name__ == "__main__":
    main()
