"""GPT-4o mini synthetic reviews, v2: mixed review length, salvage of cut responses, staged calls. Prepared with 0 calls.

    build      catalog.json + the frozen split -> requests.jsonl of one stage (pilot, stage1, stage2) plus counts, the DEV
               coverage of stage 1 and the call estimate. stage1/stage2 need --batch-size, set by the plan's batch rule from
               the pilot (the `batch-rule` command). No network.
    recover    missing products of collected responses -> full recovery requests (seed order). No network.
    verify     rebuilds every request from the catalog and the plan and requires byte equality; a stage must also be exactly
               its seed-order slice in its batch size.
    send       the only command that transmits. Refuses unless sending.enabled = true, --approve N is given, the calls fit the
               M5 room (hard cap minus the M4 reservation) and OPENAI_API_KEY is set. One HTTP request per call, no retry.
    collect    ledger responses -> items.jsonl, missing products, the plan's pilot checks as counts, position quality.
               A response cut at the output limit keeps every product item it finished; the cut item and the products it
               never reached are missing and go to recovery.
    batch-rule collect summary of the pilot -> the batch size of the main generation under the plan's rule.
    self-test  synthetic data, fake transport, temporary ledger; the real network function is disabled while it runs.

The v1 plan, script and dry run (api_synthetic_reviews.py, experiments/api_synthetic_reviews.json) stay unchanged. A prompt holds
catalog fields of the listed products and the plan's instruction, nothing else. Calls share the ledger of api_enrichment.py.

  PYTHONPATH=src .venv-rerank/bin/python operations/api_synthetic_reviews_v2.py build --stage pilot --plan experiments/api_synthetic_reviews_v2.json \
      --catalog ../project_release/catalog.json --data-dir ../project_release --baseline runs/bm25_baseline_20261028 --output <new folder>
"""

import argparse
from collections import Counter
import json
import math
from pathlib import Path
import sys
import tempfile
import urllib.request

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from api_enrichment import Ledger, canonical, http_transport, load_catalog, read_jsonl, sha256_text, write_jsonl  # noqa: E402
from api_synthetic_reviews import SCHEMA, item_text  # noqa: E402

from reviewmatch.artifacts import PROJECT_ROOT, read_json, write_json  # noqa: E402
from reviewmatch.data import sha256_file  # noqa: E402
from reviewmatch.preparation import load_frozen  # noqa: E402
from reviewmatch.text import tokenize  # noqa: E402

STAGES = ("pilot", "stage1", "stage2", "recovery")


def ledger_stage(stage):
    return "reviews_v2_" + stage


def instruction(settings):
    return settings["instruction"].format(reviews=settings["reviews"], min_words=settings["min_words"], max_words=settings["max_words"],
                                          mean_words=settings["mean_words"])


def make_request(items, plan, stage):
    settings = plan["product"]
    texts = [item_text(item, settings) for item in items]
    body = {"model": plan["model"], **plan["parameters"],
            "messages": [{"role": "system", "content": instruction(settings)},
                         {"role": "user", "content": "\n".join(f"{n}. {text}" for n, text in enumerate(texts, 1))}],
            "response_format": {"type": "json_schema", "json_schema": {"name": "product_reviews", "strict": True, "schema": SCHEMA}}}
    return {"request_id": sha256_text(canonical(body)), "version": settings["version"], "stage": stage, "item_ids": [item["item_id"] for item in items],
            "item_sha256": [sha256_text(text) for text in texts], "body": body}


def ordered_targets(catalog, targets, plan):
    """Target products sorted by ID, then shuffled once with the plan seed (the same order as v1)."""
    ordered = sorted((item for item in catalog if item["item_id"] in targets), key=lambda item: item["item_id"])
    return [ordered[i] for i in np.random.default_rng(plan["target"]["order_seed"]).permutation(len(ordered))]


def stage_range(plan, stage, total):
    pilot = plan["product"]["pilot_batch_size"] * plan["stages"][ledger_stage("pilot")]
    first = plan["target"]["stage1_products"]
    return {"pilot": (0, pilot), "stage1": (pilot, first), "stage2": (first, total)}[stage]


def build_stage(ordered, plan, stage, batch_size=None):
    if stage == "pilot":
        batch_size = plan["product"]["pilot_batch_size"]
    if not isinstance(batch_size, int) or batch_size < 1:
        raise ValueError(f"{stage} needs the batch size from the plan's batch rule (--batch-size)")
    start, end = stage_range(plan, stage, len(ordered))
    part = ordered[start:end]
    return [make_request(part[i:i + batch_size], plan, stage) for i in range(0, len(part), batch_size)]


def build_recovery(missing_ids, ordered, plan, batch_size):
    """Missing products in seed order, packed into full requests of the main batch size."""
    wanted = set(missing_ids)
    part = [item for item in ordered if item["item_id"] in wanted]
    if len(part) != len(wanted):
        raise ValueError("A missing product is not a target product")
    return [make_request(part[i:i + batch_size], plan, "recovery") for i in range(0, len(part), batch_size)]


def verify_requests(requests, catalog, plan, targets=None):
    """Every request reproduces from catalog + plan; a pilot/stage1/stage2 set must also be exactly its slice in seed order."""
    by_id = {item["item_id"]: item for item in catalog}
    listed = [item_id for request in requests for item_id in request["item_ids"]]
    if len(set(listed)) != len(listed) or any(item_id not in by_id for item_id in listed):
        raise ValueError("A request lists an unknown or repeated product")
    if targets is not None and not set(listed) <= set(targets):
        raise ValueError("A request lists a product outside the targets")
    for request in requests:
        if request.get("stage") not in STAGES:
            raise ValueError("Unknown stage in a request")
        if canonical(make_request([by_id[item_id] for item_id in request["item_ids"]], plan, request["stage"])) != canonical(request):
            raise ValueError(f"Request {request['request_id'][:12]} is not reproducible from the catalog and the plan")
    stages = {request["stage"] for request in requests}
    if targets is not None and len(stages) == 1 and stages != {"recovery"}:
        stage = stages.pop()
        again = build_stage(ordered_targets(catalog, targets, plan), plan, stage, len(requests[0]["item_ids"]))
        if canonical(again) != canonical(requests):
            raise ValueError(f"The {stage} requests are not exactly the seed-order slice of that stage")
    return len(requests)


def m5_used(records):
    return sum(1 for record in records if record["event"] == "reserved" and record["stage"].startswith("reviews"))


def send(requests, catalog, plan, ledger, approve, transport):
    """Send at most `approve` requests that the ledger has never seen. Stops at the first request that does not succeed."""
    if plan["sending"].get("enabled") is not True:
        raise SystemExit("Sending is disabled in the plan (sending.enabled). Nothing was sent.")
    if not isinstance(approve, int) or approve < 1:
        raise SystemExit("--approve N (the number of calls the user approved for this run) is required. Nothing was sent.")
    if not plan["model"].startswith("gpt-4o-mini"):
        raise SystemExit("Only GPT-4o mini is allowed. Nothing was sent.")
    stages = {request["stage"] for request in requests}
    if len(stages) != 1:
        raise SystemExit("One stage per send. Nothing was sent.")
    stage = ledger_stage(stages.pop())
    seen = ledger.request_ids()
    batch = [request for request in requests if request["request_id"] not in seen][:approve]
    room = plan["hard_cap"] - plan["reserved_for_search_terms"] - m5_used(ledger.records())
    if len(batch) > room:
        raise SystemExit(f"{len(batch)} calls exceed the M5 room of {room} (hard cap minus the M4 reservation). Nothing was sent.")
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


def salvage_rows(content):
    """Product items a cut JSON response finished, in order. The item being written when the output stopped is dropped."""
    decoder, rows = json.JSONDecoder(), []
    start = content.find("[", content.find('"items"'))
    if start < 0:
        return rows
    i = start + 1
    while True:
        while i < len(content) and content[i] in " \t\r\n,":
            i += 1
        if i >= len(content) or content[i] != "{":
            return rows
        try:
            row, i = decoder.raw_decode(content, i)
        except ValueError:
            return rows
        rows.append(row)


def parse_response(text, count, settings):
    """(reviews by item number, numbers with a wrong review count, problem, usage, cut). A cut response keeps its finished items."""
    try:
        response = json.loads(text)
        choice = response["choices"][0]
        usage = response.get("usage") or {}
        if choice["message"].get("refusal"):
            return {}, set(), "refusal", usage, False
        cut = choice.get("finish_reason") == "length"
        if choice.get("finish_reason") not in ("stop", "length"):
            return {}, set(), "not_finished", usage, False
        content = choice["message"]["content"]
        rows = salvage_rows(content) if cut else json.loads(content)["items"]
    except (ValueError, KeyError, IndexError, TypeError, AttributeError):
        return {}, set(), "unreadable", {}, False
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
    return reviews, wrong, None, usage, cut


def duplicate_share(groups):
    """Share of reviews that repeat another review (same lower-cased text) inside the given product groups."""
    texts = [text.lower() for group in groups for text in group]
    repeats = sum(count - 1 for count in Counter(texts).values() if count > 1)
    return round(repeats / len(texts), 4) if texts else None


def collect(requests, records, plan, catalog):
    settings, checks = plan["product"], plan["pilot_checks"]
    by_id = {request["request_id"]: request for request in requests}
    titles = {item["item_id"]: set(tokenize(item.get("title") or "")) for item in catalog}
    reserved = {record["call"]: record for record in records if record["event"] == "reserved"}
    items, problems, usage, wrong_count, answered, cut_responses, salvaged = {}, Counter(), Counter(), set(), 0, 0, 0
    per_product_tokens, output_tokens, thirds, requested = [], [], {"front": [], "back": []}, []
    for record in records:
        request = by_id.get(reserved[record["call"]]["request_id"]) if record["event"] == "completed" else None
        if request is None:
            continue
        answered += 1
        requested.extend(request["item_ids"])
        if record["outcome"] != "ok":
            problems[record["outcome"]] += 1
            continue
        count = len(request["item_ids"])
        reviews, wrong, problem, used, cut = parse_response(record["response_text"], count, settings)
        usage.update({key: used[key] for key in ("prompt_tokens", "completion_tokens") if isinstance(used.get(key), int)})
        if isinstance(used.get("completion_tokens"), int):
            output_tokens.append(used["completion_tokens"])
            if not cut and not problem:
                per_product_tokens.append(used["completion_tokens"] / count)
        if problem:
            problems[problem] += 1
        if cut:
            cut_responses += 1
            salvaged += len(reviews)
        wrong_count.update(request["item_ids"][n - 1] for n in wrong)
        for n, texts in reviews.items():
            item_id = request["item_ids"][n - 1]
            items[item_id] = {"item_id": item_id, "version": request["version"], "text_sha256": request["item_sha256"][n - 1], "reviews": texts, "call": record["call"]}
            if n <= count / 3:
                thirds["front"].append(texts)
            elif n > 2 * count / 3:
                thirds["back"].append(texts)
    missing = sorted(set(requested) - set(items))
    texts = [text for item in items.values() for text in item["reviews"]]
    lowered = [text.lower() for text in texts]
    inside = sum(len(item["reviews"]) - len({text.lower() for text in item["reviews"]}) for item in items.values())
    across = sum(count - 1 for count in Counter(lowered).values() if count > 1) - inside
    coverage = [len(titles[item_id] & {token for text in item["reviews"] for token in tokenize(text)}) / len(titles[item_id])
                for item_id, item in items.items() if titles[item_id]]
    words = [len(text.split()) for text in texts]
    share = lambda part, whole: round(part / whole, 4) if whole else None
    mean = lambda values: round(sum(values) / len(values), 2) if values else None
    position = {name: {"products": len(groups), "words_per_review_mean": mean([len(t.split()) for g in groups for t in g]), "duplicate_reviews_share": duplicate_share(groups)}
                for name, groups in thirds.items()}
    measured = {"responses": answered, "response_problems": dict(problems), "cut_responses": cut_responses, "products_salvaged_from_cut_responses": salvaged,
                "products_requested": len(requested), "products_collected": len(items),
                "missing_products_share": share(len(missing), len(requested)), "products_without_exact_review_count_share": share(len(wrong_count), len(requested)),
                "output_tokens_per_request_max": max(output_tokens) if output_tokens else None,
                "output_tokens_per_product_by_finished_response": [round(value, 1) for value in per_product_tokens],
                "duplicate_reviews_share": share(inside + across, len(texts)), "duplicates_inside_a_product": inside, "duplicates_across_products": across,
                "title_word_coverage_mean": round(sum(coverage) / len(coverage), 4) if coverage else None,
                "words_per_review_mean": mean(words),
                "reviews_under_min_words_share": share(sum(count < settings["min_words"] for count in words), len(words)),
                "reviews_over_max_words_share": share(sum(count > settings["max_words"] for count in words), len(words)),
                "position_quality": position}
    passed = {"format": answered > 0 and not problems,
              "no_cut_response": answered > 0 and cut_responses == 0,
              "missing": measured["missing_products_share"] is not None and measured["missing_products_share"] <= checks["missing_products_share_at_most"],
              "review_count": measured["products_without_exact_review_count_share"] is not None
                              and measured["products_without_exact_review_count_share"] <= checks["products_without_exactly_5_reviews_share_at_most"],
              "duplicates": measured["duplicate_reviews_share"] is not None and measured["duplicate_reviews_share"] <= checks["duplicate_reviews_share_at_most"]}
    return list(items.values()), missing, {"measured": measured, "passed": passed,
                                           "not_computed_here": ["visible-token length distribution (synthetic_review_length_reference.py synthetic)",
                                                                 "Stage 1 BM25F gold rank 1 share (build_synthetic_ce_inputs.py)",
                                                                 "unsupported attributes (60 products read by the user)", "budget (recount from the ledger)"],
                                           "usage_tokens": dict(usage)}


def batch_rule(per_product_tokens, plan):
    """Main batch size = floor(fraction x max_completion_tokens / the highest per-product output of the pilot's finished responses)."""
    rule = plan["batch_rule"]
    if not per_product_tokens:
        raise ValueError("No finished pilot response to measure")
    high = max(per_product_tokens)
    size = min(rule["max_batch_size"], math.floor(rule["fraction_of_max_completion_tokens"] * plan["parameters"]["max_completion_tokens"] / high))
    return {"per_product_output_tokens_high": round(high, 1), "batch_size": max(1, size)}


def call_estimate(plan, batch_size, recovery_share):
    """Calls per stage for a main batch size; recovery is the expected missing share of all targets, packed full."""
    product, target = plan["product"], plan["target"]
    pilot_calls = plan["stages"][ledger_stage("pilot")]
    pilot_products = product["pilot_batch_size"] * pilot_calls
    stage1 = math.ceil((target["stage1_products"] - pilot_products) / batch_size)
    stage2 = math.ceil((target["products"] - target["stage1_products"]) / batch_size)
    recovery = math.ceil(recovery_share * target["products"] / batch_size)
    m4 = plan["reserved_for_search_terms"]
    to_stage1 = pilot_calls + stage1
    full = to_stage1 + stage2 + recovery
    return {"batch_size": batch_size, "pilot": pilot_calls, "stage1": stage1, "stage2": stage2, "recovery": recovery,
            "through_stage1": to_stage1, "full_m5": full, "full_m5_plus_m4": full + m4, "fits_hard_cap_with_full_m4": full + m4 <= plan["hard_cap"],
            "stop_at_stage1_then_m4": to_stage1 + m4, "m4_room_if_stopped_at_stage1": plan["hard_cap"] - to_stage1}


def self_test():
    def blocked(*_, **__):
        raise AssertionError("self-test reached the network")
    real_urlopen, urllib.request.urlopen = urllib.request.urlopen, blocked
    try:
        plan = {"model": "gpt-4o-mini-2024-07-18", "endpoint": "https://example.invalid", "parameters": {"temperature": 0.7, "max_completion_tokens": 100},
                "timeout_seconds": 1, "hard_cap": 6, "reserved_for_search_terms": 2,
                "stages": {"reviews_v2_pilot": 2, "reviews_v2_stage1": 3, "reviews_v2_stage2": 3, "reviews_v2_recovery": 2}, "sending": {"enabled": False},
                "target": {"order_seed": 1, "stage1_products": 8, "products": 12},
                "product": {"version": "t", "pilot_batch_size": 3, "title_chars": 40, "store_chars": 10, "features_chars": 20, "description_chars": 20, "reviews": 2,
                            "min_words": 2, "max_words": 4, "mean_words": 3, "instruction": "Write {reviews} reviews of {min_words}-{max_words} words, about {mean_words}."},
                "batch_rule": {"fraction_of_max_completion_tokens": 0.9, "max_batch_size": 50},
                "pilot_checks": {"missing_products_share_at_most": 0.02, "products_without_exactly_5_reviews_share_at_most": 0.02, "duplicate_reviews_share_at_most": 0.05}}
        catalog = [{"item_id": f"P{i:02d}", "title": f"Steel <b>widget</b> {i}", "store": "Acme", "features": "red frame " * 5, "description": None} for i in range(13)]
        targets = {item["item_id"] for item in catalog} - {"P12"}
        ordered = ordered_targets(catalog, targets, plan)
        pilot = build_stage(ordered, plan, "pilot")
        assert [len(r["item_ids"]) for r in pilot] == [3, 3] and verify_requests(pilot, catalog, plan, targets) == 2
        assert [r["item_ids"] for r in pilot] == [[i["item_id"] for i in ordered[0:3]], [i["item_id"] for i in ordered[3:6]]]  # head of the seed order
        assert "<b>" not in pilot[0]["body"]["messages"][1]["content"] and "2-4 words, about 3" in pilot[0]["body"]["messages"][0]["content"]
        stage1 = build_stage(ordered, plan, "stage1", 4)
        assert [len(r["item_ids"]) for r in stage1] == [2] and stage1[0]["item_ids"] == [i["item_id"] for i in ordered[6:8]]
        assert [len(r["item_ids"]) for r in build_stage(ordered, plan, "stage2", 3)] == [3, 1]
        tampered = json.loads(canonical(pilot[0]))
        tampered["body"]["messages"][1]["content"] += "\n4. words that are not in the catalog"
        for bad in ([tampered], pilot[1:], [pilot[1], pilot[0]], [{**pilot[0], "stage": "stage1"}]):
            try:
                verify_requests(bad, catalog, plan, targets)
                raise AssertionError("a changed, partial or reordered pilot passed verification")
            except ValueError:
                pass

        full = json.dumps({"items": [{"n": 1, "reviews": ["Sturdy widget for the shed", "works  fine"]}, {"n": 2, "reviews": ["only one"]},
                                     {"n": 3, "reviews": ["Same text", "same text"]}]})
        cut_text = json.dumps({"items": [{"n": 1, "reviews": ["Good {fit} for \"camp\" use", "ok, fine"]}, {"n": 2, "reviews": ["Nice, ] light", "solid"]},
                                         {"n": 3, "reviews": ["unfinished", "x"]}]})
        cut_text = cut_text[:cut_text.index('"unfinished"') + 5]  # stops inside the third item, as a length cut does
        assert [row["n"] for row in salvage_rows(cut_text)] == [1, 2] and salvage_rows('{"items": [') == [] and salvage_rows("") == []

        def reply(content, finish, tokens):
            return json.dumps({"choices": [{"finish_reason": finish, "message": {"content": content, "refusal": None}}],
                               "usage": {"prompt_tokens": 10, "completion_tokens": tokens}})
        sent = []

        def fake(endpoint, payload, timeout):
            sent.append(payload)
            return "ok", 200, reply(full, "stop", 30) if len(sent) == 1 else reply(cut_text, "length", 100)

        with tempfile.TemporaryDirectory() as folder:
            ledger = Ledger(Path(folder) / "calls.jsonl", plan)
            enabled = {**plan, "sending": {"enabled": True}}
            for blocked_plan, approve, batch in ((plan, 2, pilot), (enabled, None, pilot), ({**enabled, "model": "gpt-4o"}, 2, pilot),
                                                 (enabled, 2, pilot + stage1), (enabled, 5, pilot + pilot)):
                try:
                    send(batch, catalog, blocked_plan, Ledger(Path(folder) / "calls.jsonl", blocked_plan), approve, fake)
                    raise AssertionError("a blocked send went through")
                except (SystemExit, ValueError):
                    pass
            assert not sent and ledger.counts()["total"] == 0
            ledger = Ledger(Path(folder) / "calls.jsonl", enabled)
            assert send(pilot, catalog, enabled, ledger, 2, fake) == ["ok", "ok"] and ledger.counts()["by_stage"] == {"reviews_v2_pilot": 2}
            items, missing, report = collect(pilot, ledger.records(), enabled, catalog)
            first, second = pilot[0]["item_ids"], pilot[1]["item_ids"]
            assert {item["item_id"] for item in items} == {first[0], first[2], second[0], second[1]}  # the cut response keeps items 1 and 2
            assert missing == sorted([first[1], second[2]]) and "Authorization" not in canonical(ledger.records())
            measured = report["measured"]
            assert measured["cut_responses"] == 1 and measured["products_salvaged_from_cut_responses"] == 2 and measured["products_requested"] == 6
            assert measured["output_tokens_per_product_by_finished_response"] == [10.0] and measured["output_tokens_per_request_max"] == 100
            assert measured["duplicates_inside_a_product"] == 1 and measured["position_quality"]["front"]["products"] == 2
            assert report["passed"]["format"] is True and report["passed"]["no_cut_response"] is False and report["passed"]["missing"] is False
            assert batch_rule(measured["output_tokens_per_product_by_finished_response"], enabled) == {"per_product_output_tokens_high": 10.0, "batch_size": 9}
            recovery = build_recovery(missing, ordered, enabled, 9)
            assert len(recovery) == 1 and set(recovery[0]["item_ids"]) == set(missing) and verify_requests(recovery, catalog, enabled, targets) == 1
            assert [i for i in recovery[0]["item_ids"]] == [i["item_id"] for i in ordered if i["item_id"] in set(missing)]  # seed order inside the batch
            assert len(build_recovery([i["item_id"] for i in ordered], ordered, enabled, 5)) == 3  # full batches of 5, 5, 2
            assert send(pilot, catalog, enabled, ledger, 5, fake) == [] and len(sent) == 2  # every pilot request is already in the ledger
            try:
                send(build_stage(ordered, enabled, "stage2", 1), catalog, enabled, ledger, 4, fake)  # 2 used + 4 > 6 - 2
                raise AssertionError("a send past the M5 room went through")
            except SystemExit:
                pass
            assert ledger.counts()["total"] == 2
        estimate = call_estimate({**plan, "target": {**plan["target"], "products": 12}}, 3, 0.1)
        assert estimate["pilot"] == 2 and estimate["stage1"] == 1 and estimate["stage2"] == 2 and estimate["recovery"] == 1 and estimate["full_m5"] == 6
    finally:
        urllib.request.urlopen = real_urlopen
    print("self-test passed (no network, no project data)", flush=True)


def frozen(data_dir, baseline):
    dataset, split, train, validation = load_frozen(data_dir, baseline)
    return {row["item_id"] for row in train}, [row["item_id"] for row in validation]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("self-test")
    command = commands.add_parser("batch-rule")
    command.add_argument("--plan", required=True)
    command.add_argument("--summary", required=True)
    for name in ("build", "recover", "verify", "send", "collect"):
        command = commands.add_parser(name)
        command.add_argument("--plan", required=True)
        command.add_argument("--catalog", required=True)
        command.add_argument("--data-dir", required=True)
        command.add_argument("--baseline", required=True)
        if name == "build":
            command.add_argument("--stage", choices=STAGES[:3], required=True)
            command.add_argument("--batch-size", type=int)
        if name == "recover":
            command.add_argument("--missing", required=True, help="missing_item_ids.json of collect")
            command.add_argument("--batch-size", type=int, required=True)
        if name in ("verify", "send", "collect"):
            command.add_argument("--requests", required=True)
        if name in ("build", "recover", "collect"):
            command.add_argument("--output", required=True)
        if name == "send":
            command.add_argument("--approve", type=int, help="Number of calls the user approved for this run")
    args = parser.parse_args()
    if args.command == "self-test":
        self_test()
        return
    plan = read_json(args.plan)
    if args.command == "batch-rule":
        print(json.dumps(batch_rule(read_json(args.summary)["measured"]["output_tokens_per_product_by_finished_response"], plan)), flush=True)
        return
    catalog, digest = load_catalog(args.catalog, args.baseline)
    train_gold, dev_gold = frozen(args.data_dir, args.baseline)
    targets = {item["item_id"] for item in catalog} - train_gold
    if args.command == "verify":
        print(f"{verify_requests(read_jsonl(args.requests), catalog, plan, targets)} requests reproduce from the catalog and the plan", flush=True)
        return
    if args.command == "send":
        ledger = Ledger(PROJECT_ROOT / plan["ledger"], plan)
        outcomes = send(read_jsonl(args.requests), catalog, plan, ledger, args.approve, http_transport)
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
        print(json.dumps({key: summary[key] for key in ("passed", "ledger")}, indent=2), flush=True)
        return
    ordered = ordered_targets(catalog, targets, plan)
    if args.command == "recover":
        requests = build_recovery(read_json(args.missing), ordered, plan, args.batch_size)
    else:
        requests = build_stage(ordered, plan, args.stage, args.batch_size)
    verify_requests(requests, catalog, plan, targets)
    write_jsonl(output / "requests.jsonl", requests)
    settings, target = plan["product"], plan["target"]
    if len(ordered) != target["products"]:
        raise ValueError("The plan's target count differs from the catalog and split")
    sizes = np.asarray([len(request["item_ids"]) for request in requests])
    chars = np.asarray([len(canonical(request["body"]["messages"])) for request in requests])
    at = lambda words: 20 + settings["reviews"] * (1.35 * words + 4)
    first_third = {item["item_id"] for item in ordered[:target["stage1_products"]]}
    pilot_ids = {item_id for request in (requests if args.command == "build" and args.stage == "pilot" else []) for item_id in request["item_ids"]}
    counts = Ledger(PROJECT_ROOT / plan["ledger"], plan).counts()
    mean_tokens = at(settings["mean_words"])
    summary = {"api_calls_made_by_this_command": 0, "command": args.command, "stage": requests[0]["stage"] if requests else None,
               "catalog_sha256": digest, "plan_sha256": sha256_file(args.plan), "operation_sha256": sha256_file(__file__),
               "split_sha256": sha256_file(Path(args.baseline) / "split.json"), "requests_jsonl_sha256": sha256_file(output / "requests.jsonl"),
               "request_sha256": [request["request_id"] for request in requests] if len(requests) <= 12 else None,
               "catalog_products": len(catalog), "training_gold_products": len(train_gold), "target_products": len(ordered),
               "requests": len(requests), "products_in_requests": int(sizes.sum()), "products_per_request": sorted(set(sizes.tolist())),
               "message_chars_per_request": {"mean": round(float(chars.mean()), 1), "max": int(chars.max())},
               "dev_coverage": {"dev_queries": len(dev_gold), "dev_gold_outside_training_gold": sum(item_id not in train_gold for item_id in dev_gold),
                                "covered_by_stage1": sum(item_id in first_third for item_id in dev_gold),
                                "covered_by_pilot": sum(item_id in pilot_ids for item_id in dev_gold) if pilot_ids else None},
               "estimate_not_measured": {"basis": "20 + reviews x (1.35 x words + 4) output tokens per product; 4 characters per input token. The pilot's usage replaces it.",
                                         "output_tokens_per_product_at_mean_words": mean_tokens, "output_tokens_per_product_at_max_words": at(settings["max_words"]),
                                         "largest_request_output_tokens_at_max_words": int(sizes.max() * at(settings["max_words"])),
                                         "max_completion_tokens": plan["parameters"]["max_completion_tokens"],
                                         "input_tokens_this_stage": int(chars.sum() / 4)},
               "call_estimates": {name: call_estimate(plan, size, plan["batch_rule"]["recovery_share_assumed"]) for name, size in
                                  (("rule_at_mean_words", math.floor(plan["batch_rule"]["fraction_of_max_completion_tokens"] * plan["parameters"]["max_completion_tokens"] / mean_tokens)),
                                   ("pilot_batch_kept", settings["pilot_batch_size"]))},
               "ledger_now": counts["total"], "sending_enabled": plan["sending"].get("enabled") is True}
    write_json(output / "summary.json", summary)
    print(json.dumps({key: summary[key] for key in ("stage", "requests", "products_in_requests", "dev_coverage", "call_estimates", "sending_enabled")}, indent=1), flush=True)


if __name__ == "__main__":
    main()
