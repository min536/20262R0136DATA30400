"""GPT-4o mini synthetic reviews: everything around the API call, prepared with 0 calls.

    build      catalog.json + the frozen split -> requests.jsonl plus counts and estimates. No network.
    verify     rebuilds every request from the catalog and the plan and requires byte equality (nothing else is in a prompt).
    send       the only command that transmits. Refuses unless the plan has sending.enabled = true, --approve N is given and
               OPENAI_API_KEY is set. One HTTP request per call, no automatic retry, reserved in the shared ledger first.
    collect    ledger responses -> items.jsonl (reviews per product), missing products, usage, and the pilot checks of the plan
               (format, missing, review count, output tokens, duplicates, title-word coverage). Counts only; the
               unsupported-attribute check is read by a person and is not computed here.
    self-test  synthetic data, fake transport, temporary ledger; the real network function is disabled while it runs.

A prompt holds catalog fields of the listed products and the plan's instruction, nothing else. The frozen split decides only
WHICH products are listed (those that are not the gold product of a training-split query); review text never enters a request.
Calls will share the ledger and the 980-call cap of operations/api_enrichment.py.

  PYTHONPATH=src .venv-rerank/bin/python operations/api_synthetic_reviews.py build --plan experiments/api_synthetic_reviews.json \
      --catalog ../project_release/catalog.json --data-dir ../project_release --baseline runs/bm25_baseline_20261028 --output <new folder>
"""

import argparse
from collections import Counter
import json
from pathlib import Path
import sys
import tempfile
import urllib.request

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from api_enrichment import Ledger, canonical, clip, http_transport, load_catalog, read_jsonl, sha256_text, write_jsonl  # noqa: E402

from reviewmatch.artifacts import PROJECT_ROOT, read_json, write_json  # noqa: E402
from reviewmatch.data import sha256_file  # noqa: E402
from reviewmatch.preparation import load_frozen  # noqa: E402
from reviewmatch.text import tokenize  # noqa: E402

SCHEMA = {"type": "object", "additionalProperties": False, "required": ["items"], "properties": {"items": {"type": "array", "items": {
    "type": "object", "additionalProperties": False, "required": ["n", "reviews"],
    "properties": {"n": {"type": "integer"}, "reviews": {"type": "array", "items": {"type": "string"}}}}}}}


def item_text(item, settings):
    """The one line a product contributes to a prompt. Catalog fields only."""
    parts = [clip(item.get("title"), settings["title_chars"])]
    for label, field in (("brand: ", "store"), ("", "features"), ("", "description")):
        text = clip(item.get(field), settings[field + "_chars"])
        if text:
            parts.append(label + text)
    return " | ".join(parts)


def make_request(items, plan):
    settings = plan["product"]
    texts = [item_text(item, settings) for item in items]
    instruction = settings["instruction"].format(reviews=settings["reviews"], max_words=settings["max_words"])
    body = {"model": plan["model"], **plan["parameters"],
            "messages": [{"role": "system", "content": instruction},
                         {"role": "user", "content": "\n".join(f"{n}. {text}" for n, text in enumerate(texts, 1))}],
            "response_format": {"type": "json_schema", "json_schema": {"name": "product_reviews", "strict": True, "schema": SCHEMA}}}
    return {"request_id": sha256_text(canonical(body)), "version": settings["version"], "item_ids": [item["item_id"] for item in items],
            "item_sha256": [sha256_text(text) for text in texts], "body": body}


def build_requests(catalog, targets, plan):
    """Deterministic batches over the target products (sorted, then shuffled once with the plan seed)."""
    ordered = sorted((item for item in catalog if item["item_id"] in targets), key=lambda item: item["item_id"])
    ordered = [ordered[i] for i in np.random.default_rng(plan["target"]["order_seed"]).permutation(len(ordered))]
    size = plan["product"]["batch_size"]
    return [make_request(ordered[start:start + size], plan) for start in range(0, len(ordered), size)]


def verify_requests(requests, catalog, plan, targets=None):
    by_id = {item["item_id"]: item for item in catalog}
    listed = [item_id for request in requests for item_id in request["item_ids"]]
    if len(set(listed)) != len(listed) or any(item_id not in by_id for item_id in listed):
        raise ValueError("A request lists an unknown or repeated product")
    if targets is not None and set(listed) != set(targets):
        raise ValueError("The requests do not cover exactly the target products")
    for request in requests:
        if canonical(make_request([by_id[item_id] for item_id in request["item_ids"]], plan)) != canonical(request):
            raise ValueError(f"Request {request['request_id'][:12]} is not reproducible from the catalog and the plan")
    return len(requests)


def send(requests, catalog, plan, ledger, stage, approve, transport):
    """Send at most `approve` requests that the ledger has never seen. Stops at the first request that does not succeed."""
    if plan["sending"].get("enabled") is not True:
        raise SystemExit("Sending is disabled in the plan (sending.enabled). Nothing was sent.")
    if not isinstance(approve, int) or approve < 1:
        raise SystemExit("--approve N (the number of calls the user approved for this run) is required. Nothing was sent.")
    if not plan["model"].startswith("gpt-4o-mini"):
        raise SystemExit("Only GPT-4o mini is allowed. Nothing was sent.")
    seen = ledger.request_ids()
    batch = [request for request in requests if request["request_id"] not in seen][:approve]
    verify_requests(batch, catalog, plan)
    outcomes = []
    for request in batch:
        call = ledger.reserve(stage, request)
        outcome, status, text = transport(plan["endpoint"], canonical(request["body"]).encode("utf-8"), plan["timeout_seconds"])
        ledger.complete(call, outcome, status, text)
        outcomes.append(outcome)
        if outcome != "ok":
            break
    return outcomes


def parse_response(text, count, settings):
    """(reviews by item number, numbers with a wrong review count, problem, usage). An unfinished response is discarded as a whole."""
    try:
        response = json.loads(text)
        choice = response["choices"][0]
        usage = response.get("usage") or {}
        if choice["message"].get("refusal"):
            return {}, set(), "refusal", usage
        if choice.get("finish_reason") != "stop":
            return {}, set(), "not_finished", usage
        rows = json.loads(choice["message"]["content"])["items"]
    except (ValueError, KeyError, IndexError, TypeError):
        return {}, set(), "unreadable", {}
    numbers = Counter(row.get("n") for row in rows if isinstance(row, dict))
    reviews, wrong = {}, set()
    for row in rows:
        n = row.get("n") if isinstance(row, dict) else None
        if not isinstance(n, int) or isinstance(n, bool) or not 1 <= n <= count or numbers[n] != 1:
            continue
        texts = [" ".join(text.split()) for text in row.get("reviews", []) if isinstance(text, str) and text.strip()] if isinstance(row.get("reviews"), list) else []
        if len(texts) != settings["reviews"]:
            wrong.add(n)
            continue
        reviews[n] = texts
    return reviews, wrong, None, usage


def collect(requests, records, plan, catalog):
    """Items with exactly the planned number of reviews, the products without one, and the plan's pilot checks as counts."""
    settings, checks = plan["product"], plan["pilot_checks"]
    by_id = {request["request_id"]: request for request in requests}
    titles = {item["item_id"]: set(tokenize(item.get("title") or "")) for item in catalog}
    reserved = {record["call"]: record for record in records if record["event"] == "reserved"}
    items, problems, usage, wrong_count, output_tokens, answered = {}, Counter(), Counter(), set(), [], 0
    for record in records:
        request = by_id.get(reserved[record["call"]]["request_id"]) if record["event"] == "completed" else None
        if request is None:
            continue
        answered += 1
        if record["outcome"] != "ok":
            problems[record["outcome"]] += 1
            continue
        reviews, wrong, problem, used = parse_response(record["response_text"], len(request["item_ids"]), settings)
        usage.update({key: used[key] for key in ("prompt_tokens", "completion_tokens") if isinstance(used.get(key), int)})
        if isinstance(used.get("completion_tokens"), int):
            output_tokens.append(used["completion_tokens"])
        if problem:
            problems[problem] += 1
        wrong_count.update(request["item_ids"][n - 1] for n in wrong)
        for n, texts in reviews.items():
            item_id = request["item_ids"][n - 1]
            items[item_id] = {"item_id": item_id, "version": request["version"], "text_sha256": request["item_sha256"][n - 1], "reviews": texts, "call": record["call"]}
    requested = [item_id for request in requests if request["request_id"] in {reserved[r["call"]]["request_id"] for r in records if r["event"] == "completed"}
                 for item_id in request["item_ids"]]
    missing = sorted(set(requested) - set(items))
    texts = [text.lower() for item in items.values() for text in item["reviews"]]
    inside = sum(len(item["reviews"]) - len({text.lower() for text in item["reviews"]}) for item in items.values())
    across = sum(count - 1 for count in Counter(texts).values() if count > 1) - inside
    coverage = [len(titles[item_id] & {token for text in item["reviews"] for token in tokenize(text)}) / len(titles[item_id])
                for item_id, item in items.items() if titles[item_id]]
    words = [len(text.split()) for text in texts]
    share = lambda part, whole: round(part / whole, 4) if whole else None
    measured = {"responses": answered, "response_problems": dict(problems), "products_requested": len(requested), "products_collected": len(items),
                "missing_products_share": share(len(missing), len(requested)), "products_without_exact_review_count_share": share(len(wrong_count), len(requested)),
                "output_tokens_per_request_max": max(output_tokens) if output_tokens else None,
                "duplicate_reviews_share": share(inside + across, len(texts)), "duplicates_inside_a_product": inside, "duplicates_across_products": across,
                "title_word_coverage_mean": round(sum(coverage) / len(coverage), 4) if coverage else None,
                "reviews_over_word_cap_share": share(sum(count > settings["max_words"] for count in words), len(words)),
                "words_per_review_mean": round(sum(words) / len(words), 2) if words else None}
    passed = {"format": answered > 0 and not problems,
              "missing": measured["missing_products_share"] is not None and measured["missing_products_share"] <= checks["missing_products_share_at_most"],
              "review_count": measured["products_without_exact_review_count_share"] is not None
                              and measured["products_without_exact_review_count_share"] <= checks["products_without_exactly_5_reviews_share_at_most"],
              "length": measured["output_tokens_per_request_max"] is not None and measured["output_tokens_per_request_max"] <= checks["output_tokens_per_request_at_most"],
              "duplicates": measured["duplicate_reviews_share"] is not None and measured["duplicate_reviews_share"] <= checks["duplicate_reviews_share_at_most"]}
    return list(items.values()), missing, {"measured": measured, "passed": passed, "not_computed_here": ["unsupported attributes (read by a person)", "budget (recount from the ledger)"],
                                           "usage_tokens": dict(usage)}


def self_test():
    def blocked(*_, **__):
        raise AssertionError("self-test reached the network")
    real_urlopen, urllib.request.urlopen = urllib.request.urlopen, blocked
    try:
        plan = {"model": "gpt-4o-mini-2024-07-18", "endpoint": "https://example.invalid", "parameters": {"temperature": 0.7}, "timeout_seconds": 1, "hard_cap": 3,
                "stages": {"reviews_pilot": 2, "reviews_rest": 5}, "sending": {"enabled": False}, "target": {"order_seed": 1},
                "product": {"version": "t", "batch_size": 3, "title_chars": 40, "store_chars": 10, "features_chars": 20, "description_chars": 20, "reviews": 2, "max_words": 4,
                            "instruction": "Write {reviews} reviews of at most {max_words} words."},
                "pilot_checks": {"missing_products_share_at_most": 0.02, "products_without_exactly_5_reviews_share_at_most": 0.02, "output_tokens_per_request_at_most": 100,
                                 "duplicate_reviews_share_at_most": 0.05}}
        catalog = [{"item_id": f"P{i}", "title": f"Steel <b>widget</b> {i}", "store": "Acme", "features": "red frame " * 5, "description": None} for i in range(7)]
        targets = {item["item_id"] for item in catalog} - {"P6"}
        requests = build_requests(catalog, targets, plan)
        assert [len(r["item_ids"]) for r in requests] == [3, 3] and verify_requests(requests, catalog, plan, targets) == 2
        assert "<b>" not in requests[0]["body"]["messages"][1]["content"] and canonical(build_requests(catalog, targets, plan)) == canonical(requests)
        tampered = json.loads(canonical(requests[0]))
        tampered["body"]["messages"][1]["content"] += "\n4. words that are not in the catalog"
        for bad, wanted in ((tampered, None), (requests[0], targets)):
            try:
                verify_requests([bad], catalog, plan, wanted)
                raise AssertionError("a changed or partial request set passed verification")
            except ValueError:
                pass

        def reply(body, finish="stop"):
            count = len(json.loads(body)["messages"][1]["content"].splitlines())
            rows = [{"n": 1, "reviews": ["Sturdy widget for the shed", "works  fine"]}, {"n": 2, "reviews": ["only one"]}, {"n": 3, "reviews": ["Same text", "same text"]},
                    {"n": 99, "reviews": ["out", "of range"]}][:count + 1]
            return json.dumps({"choices": [{"finish_reason": finish, "message": {"content": json.dumps({"items": rows}), "refusal": None}}],
                               "usage": {"prompt_tokens": 10, "completion_tokens": 40}})
        sent = []

        def fake(endpoint, payload, timeout):
            sent.append(payload)
            return "ok", 200, reply(payload, "stop" if len(sent) == 1 else "length")

        with tempfile.TemporaryDirectory() as folder:
            ledger = Ledger(Path(folder) / "calls.jsonl", plan)
            for blocked_plan, approve in ((plan, 2), ({**plan, "sending": {"enabled": True}}, None), ({**plan, "sending": {"enabled": True}, "model": "gpt-4o"}, 2)):
                try:
                    send(requests, catalog, blocked_plan, ledger, "reviews_pilot", approve, fake)
                    raise AssertionError("a blocked send went through")
                except SystemExit:
                    pass
            assert not sent and ledger.counts()["total"] == 0
            enabled = {**plan, "sending": {"enabled": True}}
            ledger = Ledger(Path(folder) / "calls.jsonl", enabled)
            assert send(requests, catalog, enabled, ledger, "reviews_pilot", 1, fake) == ["ok"]
            items, missing, report = collect(requests, ledger.records(), enabled, catalog)
            first = requests[0]["item_ids"]
            assert {item["item_id"] for item in items} == {first[0], first[2]} and missing == [first[1]]  # only the answered request counts as requested
            assert items[0]["reviews"] == ["Sturdy widget for the shed", "works fine"] and "Authorization" not in canonical(ledger.records())
            measured = report["measured"]
            assert measured["products_requested"] == 3 and measured["duplicates_inside_a_product"] == 1 and measured["duplicate_reviews_share"] == 0.25
            assert measured["output_tokens_per_request_max"] == 40 and measured["reviews_over_word_cap_share"] == 0.25 and measured["title_word_coverage_mean"] > 0
            assert report["passed"] == {"format": True, "missing": False, "review_count": False, "length": True, "duplicates": False}
            assert send(requests, catalog, enabled, ledger, "reviews_pilot", 5, fake) == ["ok"]  # HTTP ok, but the response ends at the output limit
            _, _, report = collect(requests, ledger.records(), enabled, catalog)
            assert report["measured"]["response_problems"] == {"not_finished": 1} and report["passed"]["format"] is False and ledger.counts()["total"] == 2
            assert send(requests, catalog, enabled, ledger, "reviews_pilot", 1, fake) == [] and len(sent) == 2  # every request is already in the ledger
    finally:
        urllib.request.urlopen = real_urlopen
    print("self-test passed (no network, no project data)", flush=True)


def target_ids(data_dir, baseline):
    _, _, train, _ = load_frozen(data_dir, baseline)
    return {row["item_id"] for row in train}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("self-test")
    for name in ("build", "verify", "send", "collect"):
        command = commands.add_parser(name)
        command.add_argument("--plan", required=True)
        command.add_argument("--catalog", required=True)
        command.add_argument("--data-dir", required=True)
        command.add_argument("--baseline", required=True)
        if name != "build":
            command.add_argument("--requests", required=True)
        if name in ("build", "collect"):
            command.add_argument("--output", required=True)
        if name == "send":
            command.add_argument("--stage", required=True)
            command.add_argument("--approve", type=int, help="Number of calls the user approved for this run")
    args = parser.parse_args()
    if args.command == "self-test":
        self_test()
        return
    plan = read_json(args.plan)
    catalog, digest = load_catalog(args.catalog, args.baseline)
    train_gold = target_ids(args.data_dir, args.baseline)
    targets = {item["item_id"] for item in catalog} - train_gold
    if args.command == "verify":
        print(f"{verify_requests(read_jsonl(args.requests), catalog, plan, targets)} requests reproduce from the catalog and the plan", flush=True)
        return
    if args.command == "send":
        ledger = Ledger(PROJECT_ROOT / plan["ledger"], plan)
        outcomes = send(read_jsonl(args.requests), catalog, plan, ledger, args.stage, args.approve, http_transport)
        print(f"sent {len(outcomes)} requests: {dict(Counter(outcomes))}. Ledger {ledger.counts()['total']}/{plan['hard_cap']}.", flush=True)
        return
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=False)
    if args.command == "collect":
        ledger = Ledger(PROJECT_ROOT / plan["ledger"], plan)
        items, missing, report = collect(read_jsonl(args.requests), ledger.records(), plan, catalog)
        write_jsonl(output / "items.jsonl", items)
        write_json(output / "missing_item_ids.json", missing)
        summary = {**report, "ledger": ledger.counts(), "items_jsonl_sha256": sha256_file(output / "items.jsonl"), "plan_sha256": sha256_file(args.plan)}
        write_json(output / "summary.json", summary)
        print(json.dumps(summary, indent=2), flush=True)
        return
    requests = build_requests(catalog, targets, plan)
    verify_requests(requests, catalog, plan, targets)
    write_jsonl(output / "requests.jsonl", requests)
    settings, price = plan["product"], plan["pricing_usd_per_million_tokens"]
    chars = np.asarray([len(canonical(request["body"]["messages"])) for request in requests])
    sizes = np.asarray([len(request["item_ids"]) for request in requests])
    per_product = 20 + settings["reviews"] * (settings["max_words"] * 1.35 + 4)
    input_tokens, output_tokens = int(chars.sum() / 4), int(sizes.sum() * per_product)
    counts = Ledger(PROJECT_ROOT / plan["ledger"], plan).counts()
    budget = sum(plan["stages"].values())
    summary = {"api_calls_made_by_this_command": 0, "catalog_sha256": digest, "plan_sha256": sha256_file(args.plan), "operation_sha256": sha256_file(__file__),
               "split_sha256": sha256_file(Path(args.baseline) / "split.json"), "requests_jsonl_sha256": sha256_file(output / "requests.jsonl"),
               "catalog_products": len(catalog), "training_gold_products": len(train_gold), "target_products": int(sizes.sum()),
               "requests": len(requests), "batch_size": settings["batch_size"],
               "message_chars_per_request": {"mean": float(chars.mean()), "max": int(chars.max())},
               "estimate_not_measured": {"basis": "4 characters per input token; 20 + reviews x (1.35 x max_words + 4) output tokens per product at the word cap. The pilot's usage replaces this.",
                                         "input_tokens": input_tokens, "output_tokens_at_cap": output_tokens,
                                         "largest_request_output_tokens_at_cap": int(sizes.max() * per_product),
                                         "max_completion_tokens": plan["parameters"]["max_completion_tokens"],
                                         "usd": round(input_tokens * price["input"] / 1e6 + output_tokens * price["output"] / 1e6, 3)},
               "call_budget": {"stages": plan["stages"], "stage_total": budget, "reserved_for_search_terms": plan["reserved_for_search_terms"],
                               "ledger_now": counts["total"], "hard_cap": plan["hard_cap"],
                               "left_under_cap_after_both_plans": plan["hard_cap"] - counts["total"] - budget - plan["reserved_for_search_terms"]},
               "sending_enabled": plan["sending"].get("enabled") is True}
    write_json(output / "summary.json", summary)
    print({key: summary[key] for key in ("target_products", "requests", "estimate_not_measured", "call_budget", "sending_enabled")}, flush=True)


if __name__ == "__main__":
    main()
