"""Aggregate-only reporter & batch-size decision checker for API pilot 12 calls (docs/P4_DIRECTION_CLAUDE_20261204.md §30, §32).

Outputs ONLY aggregates (never prints raw prompts, product IDs, or API keys):
  - Separate metrics for batch_200 (6 calls, 1,200 products) and batch_100 (6 calls, 600 products):
      requests_sent, http_ok, timeouts_or_errors, finish_reason_counts, format_failures,
      products_requested, products_collected, products_missing, missing_rate_pct,
      prompt_tokens, completion_tokens, max_completion_tokens_per_call, mean_terms_per_product.
  - Ledger status total calls (= 12 + any retries) and hard_cap / remaining budget.
  - Pre-registered §30 ④ batch-size decision:
      missing_rate_200 <= 2.0% AND timeouts_200 == 0 AND errors_200 == 0 -> choose batch_size=200
      else -> choose batch_size=100 (if 100-batch passes, else diagnose).
"""

import argparse
from collections import Counter
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "operations"))
sys.path.insert(0, str(ROOT / "src"))

import api_enrichment as api  # noqa: E402
from reviewmatch.artifacts import PROJECT_ROOT, read_json, write_json  # noqa: E402
from reviewmatch.data import sha256_file  # noqa: E402


def summarize_group(label, requests, records, plan):
    settings = plan["product"]
    by_id = {r["request_id"]: r for r in requests}
    reserved = {rec["call"]: rec for rec in records if rec["event"] == "reserved"}

    http_outcomes = Counter()
    finish_reasons = Counter()
    format_problems = Counter()
    prompt_toks = []
    comp_toks = []
    sent_calls = 0

    for rec in records:
        if rec["event"] != "completed":
            continue
        res = reserved.get(rec["call"])
        if not res or res["request_id"] not in by_id:
            continue
        req = by_id[res["request_id"]]
        sent_calls += 1
        http_outcomes[rec["outcome"]] += 1
        if rec["outcome"] != "ok":
            continue
        try:
            body = json.loads(rec["response_text"])
            choice = body["choices"][0]
            fr = choice.get("finish_reason")
            finish_reasons[str(fr)] += 1
            usage = body.get("usage") or {}
            if isinstance(usage.get("prompt_tokens"), int):
                prompt_toks.append(usage["prompt_tokens"])
            if isinstance(usage.get("completion_tokens"), int):
                comp_toks.append(usage["completion_tokens"])
        except Exception:
            finish_reasons["parse_error"] += 1
        _, prob, _ = api.parse_response(rec["response_text"], len(req["item_ids"]), settings)
        if prob:
            format_problems[prob] += 1

    items, missing, problems, usage = api.collect(requests, records, plan)
    n_req_prods = sum(len(r["item_ids"]) for r in requests)
    n_col = len(items)
    n_miss = len(missing)
    miss_rate = (n_miss / n_req_prods) if n_req_prods else 1.0
    n_empty_terms = sum(1 for it in items if len(it["terms"]) == 0)
    mean_terms = (sum(len(it["terms"]) for it in items) / n_col) if n_col else 0.0
    timeouts_or_errors = int(sum(v for k, v in http_outcomes.items() if k != "ok"))
    format_fail_count = int(sum(format_problems.values()))

    return {
        "group": label,
        "planned_requests": len(requests),
        "completed_calls_matched": sent_calls,
        "http_outcomes": dict(http_outcomes),
        "timeouts_or_errors": timeouts_or_errors,
        "finish_reasons": dict(finish_reasons),
        "format_validation_failures": format_fail_count,
        "format_problems": dict(format_problems),
        "products_requested": n_req_prods,
        "products_collected": n_col,
        "products_missing": n_miss,
        "missing_rate": round(miss_rate, 6),
        "missing_rate_pct": round(miss_rate * 100.0, 3),
        "products_with_zero_terms": n_empty_terms,
        "mean_terms_per_collected_product": round(mean_terms, 3),
        "prompt_tokens_total": int(sum(prompt_toks)),
        "completion_tokens_total": int(sum(comp_toks)),
        "completion_tokens_max_call": int(max(comp_toks)) if comp_toks else 0,
        "completion_tokens_mean_call": round(sum(comp_toks) / len(comp_toks), 1) if comp_toks else 0.0,
        "passes_s30_rule_le2pct_and_0_timeout": bool(
            sent_calls >= len(requests) and miss_rate <= 0.02 and timeouts_or_errors == 0 and format_fail_count == 0
        ),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--plan", type=Path, default=Path("experiments/api_enrichment.json"))
    parser.add_argument("--pilot-dir", type=Path, default=Path("runs/api_enrichment_prep_20261206/pilot_12"))
    parser.add_argument("--output", type=Path, default=Path("runs/api_enrichment_pilot12_20261206"))
    args = parser.parse_args()

    plan = read_json(args.plan)
    ledger = api.Ledger(PROJECT_ROOT / plan["ledger"], plan)
    records = ledger.records()
    counts = ledger.counts()

    req_200 = api.read_jsonl(args.pilot_dir / "pilot_200.jsonl")
    req_100 = api.read_jsonl(args.pilot_dir / "pilot_100.jsonl")
    req_all = api.read_jsonl(args.pilot_dir / "requests.jsonl")

    g200 = summarize_group("batch_200", req_200, records, plan)
    g100 = summarize_group("batch_100", req_100, records, plan)
    items_all, missing_all, problems_all, usage_all = api.collect(req_all, records, plan)

    if g200["passes_s30_rule_le2pct_and_0_timeout"]:
        decision = "batch_size_200"
    elif g100["passes_s30_rule_le2pct_and_0_timeout"]:
        decision = "batch_size_100"
    else:
        decision = "diagnose_before_full_run"

    args.output.mkdir(parents=True, exist_ok=True)
    api.write_jsonl(args.output / "items.jsonl", items_all)
    write_json(args.output / "missing_item_ids.json", missing_all)

    price = plan["pricing_usd_per_million_tokens"]
    p_tok = int(usage_all.get("prompt_tokens", 0))
    c_tok = int(usage_all.get("completion_tokens", 0))
    actual_usd = round(p_tok * price["input"] / 1e6 + c_tok * price["output"] / 1e6, 4)

    summary = {
        "model": plan["model"],
        "sending_enabled_now": plan["sending"].get("enabled") is True,
        "ledger_status": {
            "total_calls": counts["total"],
            "by_stage": counts["by_stage"],
            "hard_cap": plan["hard_cap"],
            "remaining_calls": plan["hard_cap"] - counts["total"],
        },
        "batch_200": g200,
        "batch_100": g100,
        "combined": {
            "products_requested": len(items_all) + len(missing_all),
            "products_collected": len(items_all),
            "products_missing": len(missing_all),
            "missing_rate_pct": round(len(missing_all) / max(1, len(items_all) + len(missing_all)) * 100.0, 3),
            "prompt_tokens_total": p_tok,
            "completion_tokens_total": c_tok,
            "estimated_usd_from_usage": actual_usd,
            "response_problems": problems_all,
            "items_jsonl_sha256": sha256_file(args.output / "items.jsonl"),
        },
        "s30_decision_rule": "missing_rate_200 <= 2.0% AND timeouts/errors_200 == 0 AND format_failures_200 == 0 -> batch_size=200, else batch_size=100",
        "selected_batch_size": decision,
    }
    write_json(args.output / "pilot_summary.json", summary)
    print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
