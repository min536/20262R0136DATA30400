"""Alignment checker and post-recovery merger for GPT-4o mini catalog enrichment (0 API calls).

    check           Inspect completed calls for index drift (block regions + isolated own==0 + missing),
                    write keep_items.jsonl, recovery_targets.json, and summary.json.
    merge-recovery  Run the same block-region alignment check on recovery calls, accept clean and isolated
                    own==0 recovery records, reject recovery block-region/absent items (never falling back
                    to original main-run records), and write final merged items.jsonl + remaining targets.
    self-test       Synthetic catalog and fake ledger unit tests for both check and merge-recovery (no network).

Algorithm matches c33c_region_check.py (Claude §44):
  - Token set per catalog item: tokenize(item_text(item, plan["product"]))
  - IDF over all catalog items: log(len(catalog) / df)
  - Score of position n's terms T against item m in same request: sum_{w in T & W_m} idf(w); ties break to n.
  - Position status:
      absent       n not parsed from response
      undecidable  best == 0
      aligned      m* == n or best - own < 3.0
      shifted      otherwise, offset d = m* - n
  - Run: consecutive shifted positions with equal offset d; undecidable/absent do not break a run, aligned breaks it.
  - Block: run with hits >= 3.
  - Region (per call with >= 1 block): [min(block.start), max(block.end)], extended to N if end >= N - 10.
"""

import argparse
from collections import Counter
import json
import math
from pathlib import Path
import sys
import tempfile

import numpy as np

OPS_DIR = Path(__file__).resolve().parent
if str(OPS_DIR) not in sys.path:
    sys.path.insert(0, str(OPS_DIR))
import api_enrichment as AE  # noqa: E402
from reviewmatch.artifacts import PROJECT_ROOT, read_json, write_json  # noqa: E402
from reviewmatch.data import sha256_file  # noqa: E402
from reviewmatch.text import tokenize  # noqa: E402

MARGIN = 3.0
MIN_RUN = 3
TAIL_EXTEND = 10


def build_vocab_idf(catalog, settings):
    """Token sets and IDF table computed strictly from catalog item_text lines."""
    word_sets = {item["item_id"]: frozenset(tokenize(AE.item_text(item, settings))) for item in catalog}
    df = Counter(w for ws in word_sets.values() for w in ws)
    n_catalog = len(word_sets)
    idf = {w: math.log(n_catalog / c) for w, c in df.items()}
    return word_sets, idf


def classify_positions(ids, terms, word_sets, idf, margin=MARGIN):
    """Classify each 1-based position in a request as absent/undecidable/aligned/shifted."""
    rows = {}
    for n in range(1, len(ids) + 1):
        if n not in terms:
            rows[n] = ("absent", None, 0.0, 0.0)
            continue
        tw = {w for term in terms[n] for w in term.split()}
        own = sum(idf.get(w, 0.0) for w in tw & word_sets[ids[n - 1]])
        scores = [sum(idf.get(w, 0.0) for w in tw & word_sets[item_id]) for item_id in ids]
        best = max(scores)
        m = max(range(len(ids)), key=lambda k: (scores[k], k == n - 1)) + 1
        status = "undecidable" if best == 0 else ("aligned" if m == n or best - own < margin else "shifted")
        rows[n] = (status, m - n if status == "shifted" else None, own, best)
    return rows


def find_runs(rows, count):
    """Group consecutive same-offset shifted positions; undecidable/absent keep a run open, aligned closes it."""
    runs, cur = [], None
    for n in range(1, count + 1):
        status, offset = rows[n][0], rows[n][1]
        if status == "shifted":
            if cur and cur["d"] == offset and cur["open"]:
                cur["end"] = n
                cur["hits"] += 1
            else:
                cur = {"start": n, "end": n, "d": offset, "hits": 1, "open": True}
                runs.append(cur)
        elif status == "aligned" and cur:
            cur["open"] = False
    return runs


def analyze_call(ids, terms, word_sets, idf, margin=MARGIN, min_run=MIN_RUN, tail_extend=TAIL_EXTEND):
    """Analyze one parsed response and return rows, blocks, region bounds/positions, and isolated own==0 items."""
    count = len(ids)
    rows = classify_positions(ids, terms, word_sets, idf, margin=margin)
    runs = find_runs(rows, count)
    blocks = [run for run in runs if run["hits"] >= min_run]
    in_block = {n for block in blocks for n in range(block["start"], block["end"] + 1)}

    region_bounds = None
    region_positions = set()
    if blocks:
        lo = min(block["start"] for block in blocks)
        hi = max(block["end"] for block in blocks)
        if hi >= count - tail_extend:
            hi = count
        region_bounds = [lo, hi]
        region_positions = {n for n in range(lo, hi + 1) if rows[n][0] != "absent"}

    isolated_zero_own_positions = set()
    for run in runs:
        if run["hits"] < min_run:
            for n in range(run["start"], run["end"] + 1):
                if rows[n][0] == "shifted" and rows[n][2] == 0.0:
                    isolated_zero_own_positions.add(n)

    return {
        "rows": rows,
        "runs": runs,
        "blocks": blocks,
        "in_block": in_block,
        "region_bounds": region_bounds,
        "region_positions": region_positions,
        "isolated_zero_own_positions": isolated_zero_own_positions,
    }


def ok_calls_for_requests(requests, records, stages):
    """Return chronological (call_number, request, completed_record) for completed ok calls matching requests & stages."""
    by_rid = {req["request_id"]: req for req in requests}
    reserved = {rec["call"]: rec for rec in records if rec["event"] == "reserved"}
    completed = {rec["call"]: rec for rec in records if rec["event"] == "completed"}
    stage_set = set(stages)
    matched = []
    for call in sorted(reserved):
        res = reserved[call]
        if res["stage"] not in stage_set:
            continue
        req = by_rid.get(res["request_id"])
        comp = completed.get(call)
        if req is None or comp is None or comp.get("outcome") != "ok":
            continue
        matched.append((call, req, comp))
    return matched


def run_check_core(requests, records, catalog, plan, items_rows, stages):
    """Run initial alignment check matching c33c_region_check.py; returns (keep_rows, targets, flagged, summary)."""
    settings = plan["product"]
    word_sets, idf = build_vocab_idf(catalog, settings)
    matched = ok_calls_for_requests(requests, records, stages)

    block_set, region_set, iso_zero_own = set(), set(), set()
    block_own, block_target = [], []
    per_region = {}
    calls_checked = 0

    for call, req, comp in matched:
        calls_checked += 1
        ids = req["item_ids"]
        terms, _, _ = AE.parse_response(comp["response_text"], len(ids), settings)
        info = analyze_call(ids, terms, word_sets, idf)
        rows = info["rows"]
        in_block = info["in_block"]
        reg_pos = info["region_positions"]

        if info["region_bounds"] is not None:
            region_set.update(ids[n - 1] for n in reg_pos)
            per_region[str(call)] = {
                "batch_size": len(ids),
                "region": info["region_bounds"],
                "items": len(reg_pos),
                "in_blocks": sum(1 for n in in_block if rows[n][0] != "absent"),
                "aligned_inside_not_block": sum(1 for n in reg_pos if n not in in_block and rows[n][0] == "aligned"),
            }
        block_set.update(ids[n - 1] for n in in_block if rows[n][0] != "absent")
        for n in in_block:
            if rows[n][0] == "shifted":
                block_own.append(rows[n][2])
                block_target.append(rows[n][3])
        iso_zero_own.update(ids[n - 1] for n in info["isolated_zero_own_positions"])

    requested_ids = {iid for req in requests for iid in req["item_ids"]}
    collected_ids = {row["item_id"] for row in items_rows}
    missing = sorted(requested_ids - collected_ids)
    flagged = sorted(region_set | iso_zero_own)
    flagged_set = set(flagged)
    targets = sorted(flagged_set | set(missing))
    keep_rows = [row for row in items_rows if row["item_id"] not in flagged_set]

    if len(keep_rows) + len(targets) != len(requested_ids):
        raise ValueError(f"Partition mismatch: keep {len(keep_rows)} + targets {len(targets)} != requested {len(requested_ids)}")
    if {row["item_id"] for row in keep_rows} & set(targets):
        raise ValueError("Keep rows and recovery targets overlap")

    summary = {
        "api_calls_made_by_this_command": 0,
        "stages_checked": list(stages),
        "calls_checked": calls_checked,
        "drifted_calls": len(per_region),
        "clean_calls": calls_checked - len(per_region),
        "parameters": {"margin": MARGIN, "min_run": MIN_RUN, "tail_extend": TAIL_EXTEND},
        "counts": {
            "requested_products": len(requested_ids),
            "collected_before_alignment": len(items_rows),
            "keep_products": len(keep_rows),
            "block_items": len(block_set),
            "region_items": len(region_set),
            "isolated_zero_own_total": len(iso_zero_own),
            "isolated_zero_own_outside_region": len(iso_zero_own - region_set),
            "flagged_excluding_missing": len(flagged),
            "missing_from_collect": len(missing),
            "recovery_targets_including_missing": len(targets),
        },
        "block_evidence": {
            "shifted_positions_in_blocks": len(block_own),
            "median_own_idf": round(float(np.median(block_own)), 2) if block_own else None,
            "median_target_idf": round(float(np.median(block_target)), 2) if block_target else None,
            "share_own_zero": round(float(np.mean(np.asarray(block_own) == 0)), 3) if block_own else None,
        },
        "list_sha256": {
            "flagged_excluding_missing": AE.sha256_text(AE.canonical(flagged)),
            "recovery_targets_including_missing": AE.sha256_text(AE.canonical(targets)),
            "missing_from_collect": AE.sha256_text(AE.canonical(missing)),
        },
        "drifted_regions_by_call": per_region,
    }
    return keep_rows, targets, flagged, summary


def merge_recovery_core(keep_rows, target_ids, recovery_requests, records, catalog, plan, stage="recovery", next_batch_size=50):
    """Validate recovery calls via block-region alignment and merge with keep_rows.

    Rules (Claude §44 #5):
      - Run the same block-region alignment check on recovery calls.
      - Reject ONLY items inside block regions (and absent items); accept isolated own==0 items outside block regions.
      - For target_ids, use ONLY passing recovery records. NEVER fall back to original main-run records.
      - Keep all keep_rows untouched.
    """
    settings = plan["product"]
    word_sets, idf = build_vocab_idf(catalog, settings)
    target_set = set(target_ids)
    keep_ids = {row["item_id"] for row in keep_rows}
    if keep_ids & target_set:
        raise ValueError("keep_rows and target_ids overlap")

    matched = ok_calls_for_requests(recovery_requests, records, [stage])
    recovered = {}
    per_region = {}
    rejected_region_count = 0
    accepted_iso_zero_own_count = 0
    absent_count = 0
    problems = Counter()
    usage_tot = Counter()

    for call, req, comp in matched:
        ids = req["item_ids"]
        terms, problem, used = AE.parse_response(comp["response_text"], len(ids), settings)
        usage_tot.update({k: used[k] for k in ("prompt_tokens", "completion_tokens") if isinstance(used.get(k), int)})
        if problem:
            problems[problem] += 1
            continue
        info = analyze_call(ids, terms, word_sets, idf)
        reg_pos = info["region_positions"]
        iso_pos = info["isolated_zero_own_positions"] - reg_pos
        if info["region_bounds"] is not None:
            per_region[str(call)] = {
                "batch_size": len(ids),
                "region": info["region_bounds"],
                "rejected_items": len(reg_pos),
                "in_blocks": sum(1 for n in info["in_block"] if info["rows"][n][0] != "absent"),
            }
        for n, item_id in enumerate(ids, 1):
            if n not in terms:
                absent_count += 1
                continue
            if n in reg_pos:
                rejected_region_count += 1
                continue
            if n in iso_pos:
                accepted_iso_zero_own_count += 1
            if item_id in target_set:
                recovered[item_id] = {
                    "item_id": item_id,
                    "version": req["version"],
                    "text_sha256": req["item_sha256"][n - 1],
                    "terms": terms[n],
                    "call": call,
                }

    remaining_missing = sorted(target_set - set(recovered))
    final_rows = list(keep_rows) + [recovered[iid] for iid in sorted(recovered)]
    term_lens = np.asarray([len(row["terms"]) for row in final_rows])

    summary = {
        "api_calls_made_by_this_command": 0,
        "stage": stage,
        "recovery_calls_checked": len(matched),
        "recovery_drifted_calls": len(per_region),
        "recovery_response_problems": dict(problems),
        "recovery_usage_tokens": dict(usage_tot),
        "counts": {
            "keep_products": len(keep_rows),
            "target_products": len(target_set),
            "recovery_region_rejected_positions": rejected_region_count,
            "recovery_isolated_zero_own_accepted_positions": accepted_iso_zero_own_count,
            "recovery_absent_positions": absent_count,
            "recovered_accepted_products": len(recovered),
            "remaining_missing_products": len(remaining_missing),
            "final_collected_products": len(final_rows),
            "final_empty_term_products": int((term_lens == 0).sum()) if len(term_lens) else 0,
        },
        "final_mean_terms": float(term_lens.mean()) if len(term_lens) else None,
        "next_recovery_plan": {
            "needed": len(remaining_missing) > 0,
            "batch_size": next_batch_size,
            "calls_needed": math.ceil(len(remaining_missing) / next_batch_size) if remaining_missing else 0,
        },
        "list_sha256": {
            "target_products": AE.sha256_text(AE.canonical(sorted(target_set))),
            "remaining_missing_products": AE.sha256_text(AE.canonical(remaining_missing)),
        },
        "recovery_drifted_regions_by_call": per_region,
    }
    return final_rows, remaining_missing, summary


def cmd_check(args):
    plan = read_json(args.plan)
    catalog, catalog_sha = AE.load_catalog(args.catalog, args.baseline)
    requests = [req for path in args.requests for req in AE.read_jsonl(path)]
    ledger = AE.Ledger(PROJECT_ROOT / plan["ledger"], plan)
    items_rows = AE.read_jsonl(args.items)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=False)

    keep_rows, targets, flagged, summary = run_check_core(requests, ledger.records(), catalog, plan, items_rows, args.stages)
    keep_path = output / "keep_items.jsonl"
    targets_path = output / "recovery_targets.json"
    summary_path = output / "summary.json"

    AE.write_jsonl(keep_path, keep_rows)
    targets_path.write_text(AE.canonical(targets), encoding="utf-8")

    summary["catalog_sha256"] = catalog_sha
    summary["plan_sha256"] = sha256_file(args.plan)
    summary["operation_sha256"] = sha256_file(__file__)
    summary["source_items_sha256"] = sha256_file(args.items)
    summary["output_sha256"] = {
        "keep_items.jsonl": sha256_file(keep_path),
        "recovery_targets.json": sha256_file(targets_path),
    }
    write_json(summary_path, summary)
    print(json.dumps(summary, indent=2), flush=True)


def cmd_merge_recovery(args):
    plan = read_json(args.plan)
    catalog, catalog_sha = AE.load_catalog(args.catalog, args.baseline)
    keep_rows = AE.read_jsonl(args.keep)
    target_ids = read_json(args.targets)
    recovery_requests = [req for path in args.recovery_requests for req in AE.read_jsonl(path)]
    ledger = AE.Ledger(PROJECT_ROOT / plan["ledger"], plan)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=False)

    final_rows, remaining_missing, summary = merge_recovery_core(
        keep_rows, target_ids, recovery_requests, ledger.records(), catalog, plan,
        stage=args.stage, next_batch_size=args.next_batch_size,
    )
    items_path = output / "items.jsonl"
    missing_path = output / "remaining_missing_item_ids.json"
    summary_path = output / "summary.json"

    AE.write_jsonl(items_path, final_rows)
    missing_path.write_text(AE.canonical(remaining_missing), encoding="utf-8")

    summary["catalog_sha256"] = catalog_sha
    summary["plan_sha256"] = sha256_file(args.plan)
    summary["operation_sha256"] = sha256_file(__file__)
    summary["keep_items_sha256"] = sha256_file(args.keep)
    summary["targets_sha256"] = sha256_file(args.targets)
    summary["output_sha256"] = {
        "items.jsonl": sha256_file(items_path),
        "remaining_missing_item_ids.json": sha256_file(missing_path),
    }
    write_json(summary_path, summary)
    print(json.dumps(summary, indent=2), flush=True)


def self_test():
    """Unit-test both check and merge-recovery on synthetic data (0 network, 0 project data)."""
    plan = {
        "model": "gpt-4o-mini-2024-07-18",
        "endpoint": "https://example.invalid",
        "parameters": {"temperature": 0},
        "timeout_seconds": 1,
        "hard_cap": 10,
        "stages": {"products": 5, "recovery": 5},
        "sending": {"enabled": True},
        "product": {
            "version": "t-v2",
            "batch_size": 25,
            "order_seed": 7,
            "title_chars": 80,
            "store_chars": 20,
            "features_chars": 80,
            "max_terms": 5,
            "max_term_words": 3,
            "instruction": "List up to {max_terms} terms of {max_term_words} words.",
        },
    }
    # 50 items with distinct rare tokens so IDF = log(50) ~ 3.91 > MARGIN (3.0)
    catalog = [
        {"item_id": f"X{i:02d}", "title": f"alpha{i:02d} beta{i:02d} widget", "store": "Acme", "features": f"gamma{i:02d}", "description": None}
        for i in range(50)
    ]
    reqs = AE.build_requests(catalog, plan, batch_size=25)
    assert len(reqs) == 2

    def make_resp(rows):
        return json.dumps({
            "choices": [{"finish_reason": "stop", "message": {"content": json.dumps({"items": rows}), "refusal": None}}],
            "usage": {"prompt_tokens": 100, "completion_tokens": 50},
        })

    def tok_for(iid):
        idx = int(iid[1:])
        return [f"alpha{idx:02d}", f"beta{idx:02d}"]

    # Request 0 (25 items):
    #   n=1..14 aligned, EXCEPT n=5 isolated mismatch with own=0 (points to n=1)
    #   n=15..18 shifted by +1 (4-item block, hi=18 >= 25-10=15 -> region extends to 25!)
    #   n=19..24 aligned inside extended region [15, 25]
    #   n=25 absent (missing)
    ids0 = reqs[0]["item_ids"]
    rows0 = []
    for n in range(1, 25):
        if n == 5:
            rows0.append({"n": n, "terms": tok_for(ids0[0])})  # isolated own==0
        elif 15 <= n <= 18:
            rows0.append({"n": n, "terms": tok_for(ids0[n])})  # shifted +1 (m=n+1)
        else:
            rows0.append({"n": n, "terms": tok_for(ids0[n - 1])})
    # Request 1 (25 items): completely clean
    ids1 = reqs[1]["item_ids"]
    rows1 = [{"n": n, "terms": tok_for(ids1[n - 1])} for n in range(1, 26)]

    with tempfile.TemporaryDirectory() as folder:
        ledger = AE.Ledger(Path(folder) / "calls.jsonl", plan)
        resps = [make_resp(rows0), make_resp(rows1)]
        idx_r = [0]

        def fake_main(*_):
            out = ("ok", 200, resps[idx_r[0]])
            idx_r[0] += 1
            return out

        assert AE.send(reqs, catalog, plan, ledger, "products", 2, fake_main) == ["ok", "ok"]
        items0, missing0, probs0, _ = AE.collect(reqs, ledger.records(), plan)
        assert len(items0) == 49 and missing0 == [ids0[24]] and probs0 == {}

        keep_rows, targets, flagged, summary = run_check_core(reqs, ledger.records(), catalog, plan, items0, ["products"])
        # Expected flagged (excluding missing): n=5 (isolated own=0) + n=15..24 (region [15,25] excluding absent 25) = 11
        expected_flagged = sorted([ids0[4]] + ids0[14:24])
        expected_targets = sorted(expected_flagged + [ids0[24]])  # 12 targets
        assert flagged == expected_flagged, (len(flagged), len(expected_flagged))
        assert targets == expected_targets, (len(targets), len(expected_targets))
        assert len(keep_rows) == 38 and summary["drifted_calls"] == 1
        assert summary["drifted_regions_by_call"]["1"]["region"] == [15, 25]

        # Now build recovery request for the 12 targets and test merge-recovery rules!
        done = {(row["item_id"], row["text_sha256"], row["version"]) for row in keep_rows}
        rec_reqs = AE.build_requests(catalog, plan, done=done, batch_size=20)
        assert len(rec_reqs) == 1 and sorted(rec_reqs[0]["item_ids"]) == expected_targets
        rids = rec_reqs[0]["item_ids"]  # 12 items
        # Simulate recovery response on the 12 items:
        #   n=1: isolated own==0 (points to n=2) -> MUST BE ACCEPTED (not in block region!)
        #   n=2..7: clean aligned -> MUST BE ACCEPTED
        #   n=8..10: shifted +1 block (hits=3, hi=10 >= 12-10=2 -> region [8, 12]!) -> MUST BE REJECTED (no fallback!)
        #   n=11: aligned inside extended region [8, 12] -> MUST BE REJECTED
        #   n=12: absent -> MUST REMAIN MISSING (no fallback!)
        rec_rows = []
        for n in range(1, 12):
            if n == 1:
                rec_rows.append({"n": n, "terms": tok_for(rids[1])})  # isolated own==0 outside region
            elif 8 <= n <= 10:
                rec_rows.append({"n": n, "terms": tok_for(rids[n])})  # shifted +1 block
            else:
                rec_rows.append({"n": n, "terms": tok_for(rids[n - 1])})
        assert AE.send(rec_reqs, catalog, plan, ledger, "recovery", 1, lambda *_: ("ok", 200, make_resp(rec_rows))) == ["ok"]

        final_rows, rem_missing, msum = merge_recovery_core(keep_rows, expected_targets, rec_reqs, ledger.records(), catalog, plan)
        assert msum["counts"]["recovery_isolated_zero_own_accepted_positions"] == 1
        assert msum["counts"]["recovery_region_rejected_positions"] == 4  # n=8,9,10,11
        assert msum["counts"]["recovery_absent_positions"] == 1  # n=12
        assert msum["counts"]["recovered_accepted_products"] == 7  # n=1..7
        assert rem_missing == sorted(rids[7:12])  # n=8..12 NOT fallen back to main run!
        assert len(final_rows) == 38 + 7 == 45
        final_by_id = {row["item_id"]: row for row in final_rows}
        # Confirm every recovered item uses recovery call=3 (not main call=1) and rejected items are absent
        for iid in rids[:7]:
            assert final_by_id[iid]["call"] == 3
        for iid in rids[7:12]:
            assert iid not in final_by_id
        assert msum["next_recovery_plan"] == {"needed": True, "batch_size": 50, "calls_needed": 1}

    print("check_api_alignment self-test passed (no network, no project data)", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("self-test")

    chk = sub.add_parser("check")
    chk.add_argument("--plan", required=True)
    chk.add_argument("--catalog", required=True)
    chk.add_argument("--baseline", required=True)
    chk.add_argument("--requests", nargs="+", required=True)
    chk.add_argument("--items", required=True)
    chk.add_argument("--stages", nargs="+", default=["pilot_v2", "products"])
    chk.add_argument("--output", required=True)

    mrg = sub.add_parser("merge-recovery")
    mrg.add_argument("--plan", required=True)
    mrg.add_argument("--catalog", required=True)
    mrg.add_argument("--baseline", required=True)
    mrg.add_argument("--keep", required=True)
    mrg.add_argument("--targets", required=True)
    mrg.add_argument("--recovery-requests", nargs="+", required=True)
    mrg.add_argument("--stage", default="recovery")
    mrg.add_argument("--next-batch-size", type=int, default=50)
    mrg.add_argument("--output", required=True)

    args = parser.parse_args()
    if args.command == "self-test":
        return self_test()
    if args.command == "check":
        return cmd_check(args)
    return cmd_merge_recovery(args)


if __name__ == "__main__":
    sys.exit(main())
