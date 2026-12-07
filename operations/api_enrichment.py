"""GPT-4o mini product enrichment: everything around the API call, prepared with 0 calls.

    build      catalog.json -> requests.jsonl plus counts and token estimates. Reads the catalog file only. No network.
    verify     rebuilds every request from the catalog and the plan and requires byte equality (nothing else is in a prompt).
    status     ledger totals against the cap and the stage budgets.
    send       the only command that transmits. Refuses unless the plan has sending.enabled = true, --approve N is given and
               OPENAI_API_KEY is set. One HTTP request per call, no automatic retry, reserved in the ledger before it leaves.
    collect    ledger responses -> items.jsonl (terms per product), missing products, usage totals.
    features   items.jsonl + u50_dev.npz -> feature .npz for `u50_feature_eval.py compare`. Reads reviews locally only.
    self-test  synthetic data, fake transport, temporary ledger; the real network function is disabled while it runs.

Course rules this file enforces: GPT-4o mini only, every physical request counted (failures and timeouts included) against
980 of the 1,000 allowed, every prompt and raw response kept in the ledger for submission, prompts built from catalog
fields only (review text never enters a request), the API key read from the environment at send time and never written.
"""

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import tempfile
import time
import urllib.error
import urllib.request

import numpy as np

from reviewmatch.artifacts import PROJECT_ROOT, read_json, write_json
from reviewmatch.data import sha256_file
from reviewmatch.text import clean_for_encoder, combine_metadata, combine_reviews, tokenize

SCHEMA = {"type": "object", "additionalProperties": False, "required": ["items"], "properties": {"items": {"type": "array", "items": {
    "type": "object", "additionalProperties": False, "required": ["n", "terms"],
    "properties": {"n": {"type": "integer"}, "terms": {"type": "array", "items": {"type": "string"}}}}}}}


def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def sha256_text(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def clip(text, limit):
    text = " ".join(clean_for_encoder(text or "").split())
    if len(text) <= limit:
        return text
    cut = text[:limit]
    return cut.rsplit(" ", 1)[0] if " " in cut else cut


def item_text(item, settings):
    """The one line a product contributes to a prompt. Catalog fields only."""
    parts = [clip(item.get("title"), settings["title_chars"])]
    store, features = clip(item.get("store"), settings["store_chars"]), clip(item.get("features"), settings["features_chars"])
    if store:
        parts.append("brand: " + store)
    if features:
        parts.append(features)
    return " | ".join(parts)


def make_request(items, plan):
    settings = plan["product"]
    texts = [item_text(item, settings) for item in items]
    instruction = settings["instruction"].format(max_terms=settings["max_terms"], max_term_words=settings["max_term_words"])
    user_content = "\n".join(f"{n}. {text}" for n, text in enumerate(texts, 1))
    if settings.get("reminder"):
        user_content += "\n\n" + settings["reminder"].format(
            count=len(texts), max_terms=settings["max_terms"], max_term_words=settings["max_term_words"]
        )
    body = {"model": plan["model"], **plan["parameters"],
            "messages": [{"role": "system", "content": instruction},
                         {"role": "user", "content": user_content}],
            "response_format": {"type": "json_schema", "json_schema": {"name": "product_terms", "strict": True, "schema": SCHEMA}}}
    return {"request_id": sha256_text(canonical(body)), "version": settings["version"], "item_ids": [item["item_id"] for item in items],
            "item_sha256": [sha256_text(text) for text in texts], "body": body}


def build_requests(catalog, plan, done=frozenset(), batch_size=None, max_requests=None):
    """Deterministic batches over the products that have no collected record yet (shuffled once with the plan seed)."""
    settings = plan["product"]
    ordered = sorted(catalog, key=lambda item: item["item_id"])
    ordered = [ordered[i] for i in np.random.default_rng(settings["order_seed"]).permutation(len(ordered))]
    todo = [item for item in ordered if (item["item_id"], sha256_text(item_text(item, settings)), settings["version"]) not in done]
    size = batch_size or settings["batch_size"]
    requests = [make_request(todo[start:start + size], plan) for start in range(0, len(todo), size)]
    return requests[:max_requests] if max_requests else requests


def verify_requests(requests, catalog, plan):
    """Each request must equal what the catalog and the plan alone produce. Returns the number checked."""
    by_id = {item["item_id"]: item for item in catalog}
    for request in requests:
        if any(item_id not in by_id for item_id in request["item_ids"]) or len(set(request["item_ids"])) != len(request["item_ids"]):
            raise ValueError("A request lists an unknown or repeated product")
        rebuilt = make_request([by_id[item_id] for item_id in request["item_ids"]], plan)
        if canonical(rebuilt) != canonical(request):
            raise ValueError(f"Request {request['request_id'][:12]} is not reproducible from the catalog and the plan")
    if len({request["request_id"] for request in requests}) != len(requests):
        raise ValueError("Duplicate requests")
    return len(requests)


def read_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def write_jsonl(path, rows):
    Path(path).write_text("".join(canonical(row) + "\n" for row in rows), encoding="utf-8")


class Ledger:
    """Append-only record of every physical request. A call counts from the moment it is reserved, whatever happens next."""

    def __init__(self, path, plan):
        self.path, self.plan = Path(path), plan

    def records(self):
        return read_jsonl(self.path) if self.path.exists() else []

    def counts(self):
        reserved = [record for record in self.records() if record["event"] == "reserved"]
        return {"total": len(reserved), "by_stage": dict(Counter(record["stage"] for record in reserved))}

    def request_ids(self):
        return {record["request_id"] for record in self.records() if record["event"] == "reserved"}

    def completed_ok_request_ids(self):
        records = self.records()
        reserved = {record["call"]: record["request_id"] for record in records if record["event"] == "reserved"}
        return {
            reserved[record["call"]]
            for record in records
            if record["event"] == "completed" and record.get("outcome") == "ok" and record["call"] in reserved
        }

    def _append(self, record):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as stream:
            stream.write(canonical(record) + "\n")
            stream.flush()
            os.fsync(stream.fileno())

    def reserve(self, stage, request):
        counts = self.counts()
        if stage not in self.plan["stages"]:
            raise ValueError(f"Unknown stage {stage}")
        if counts["total"] >= self.plan["hard_cap"]:
            raise RuntimeError(f"Ledger cap reached: {counts['total']} of {self.plan['hard_cap']}")
        if counts["by_stage"].get(stage, 0) >= self.plan["stages"][stage]:
            raise RuntimeError(f"Stage budget reached: {stage} {counts['by_stage'].get(stage, 0)} of {self.plan['stages'][stage]}")
        call = counts["total"] + 1
        self._append({"event": "reserved", "call": call, "utc": datetime.now(timezone.utc).isoformat(), "stage": stage,
                      "request_id": request["request_id"], "endpoint": self.plan["endpoint"], "body": request["body"]})
        return call

    def complete(self, call, outcome, http_status, response_text):
        self._append({"event": "completed", "call": call, "utc": datetime.now(timezone.utc).isoformat(), "outcome": outcome,
                      "http_status": http_status, "response_text": response_text})


def http_transport(endpoint, payload, timeout):
    """One POST, no retry. Returns (outcome, http status, raw text). The key goes into the header and nowhere else."""
    key = os.environ.get("OPENAI_API_KEY")
    if not key:
        raise SystemExit("OPENAI_API_KEY is not set. The user sets it in the shell; this script never stores it.")
    request = urllib.request.Request(endpoint, data=payload, method="POST", headers={"Authorization": "Bearer " + key, "Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return "ok", response.status, response.read().decode("utf-8")
    except urllib.error.HTTPError as error:
        return "http_error", error.code, error.read().decode("utf-8", errors="replace")
    except (urllib.error.URLError, TimeoutError, OSError) as error:
        return "unknown", None, type(error).__name__  # the request may or may not have been processed


def plan_send(requests, plan, ledger, stage, approve=None, skip_completed_only=False):
    """Inspect pending requests and cap headroom without network or ledger writes."""
    if stage not in plan["stages"]:
        raise ValueError(f"Unknown stage {stage}")
    counts = ledger.counts()
    seen = ledger.completed_ok_request_ids() if skip_completed_only else ledger.request_ids()
    pending = [(idx, request) for idx, request in enumerate(requests, 1) if request["request_id"] not in seen]
    selected = pending[:approve] if isinstance(approve, int) and approve > 0 else pending
    ledger_total = counts["total"]
    stage_used = counts["by_stage"].get(stage, 0)
    hard_cap = plan["hard_cap"]
    stage_budget = plan["stages"][stage]
    return {
        "skip_completed_only": bool(skip_completed_only),
        "total_requests": len(requests),
        "skipped_count": len(requests) - len(pending),
        "pending_count": len(pending),
        "would_send_count": len(selected),
        "first_pending_batch_1based": pending[0][0] if pending else None,
        "first_pending_request_id": pending[0][1]["request_id"] if pending else None,
        "last_pending_batch_1based": pending[-1][0] if pending else None,
        "pending_products": sum(len(request["item_ids"]) for _, request in pending),
        "first_pending_size": len(pending[0][1]["item_ids"]) if pending else 0,
        "last_pending_size": len(pending[-1][1]["item_ids"]) if pending else 0,
        "ledger_total": ledger_total,
        "projected_total_all_pending": ledger_total + len(pending),
        "hard_cap": hard_cap,
        "within_hard_cap": (ledger_total + len(pending)) <= hard_cap,
        "stage": stage,
        "stage_used": stage_used,
        "stage_budget": stage_budget,
        "projected_stage_all_pending": stage_used + len(pending),
        "within_stage_budget": (stage_used + len(pending)) <= stage_budget,
        "sending_enabled": plan["sending"].get("enabled") is True,
        "pending_requests": [request for _, request in pending],
        "selected_requests": [request for _, request in selected],
    }


def send(requests, catalog, plan, ledger, stage, approve, transport, skip_completed_only=False, progress=False):
    """Send at most `approve` unsent requests (or not yet `completed ok` when skip_completed_only=True). Stops at first failure."""
    if plan["sending"].get("enabled") is not True:
        raise SystemExit("Sending is disabled in the plan (sending.enabled). Nothing was sent.")
    if not isinstance(approve, int) or approve < 1:
        raise SystemExit("--approve N (the number of calls the user approved for this run) is required. Nothing was sent.")
    if not plan["model"].startswith("gpt-4o-mini"):
        raise SystemExit("Only GPT-4o mini is allowed. Nothing was sent.")
    seen = ledger.completed_ok_request_ids() if skip_completed_only else ledger.request_ids()
    batch = [request for request in requests if request["request_id"] not in seen][:approve]
    verify_requests(batch, catalog, plan)
    outcomes = []
    for idx, request in enumerate(batch, 1):
        started = time.perf_counter()
        call = ledger.reserve(stage, request)
        outcome, status, text = transport(plan["endpoint"], canonical(request["body"]).encode("utf-8"), plan["timeout_seconds"])
        ledger.complete(call, outcome, status, text)
        outcomes.append(outcome)
        if progress:
            print(f"[call {call}/{plan['hard_cap']}] {idx}/{len(batch)} outcome={outcome} http={status} elapsed={time.perf_counter() - started:.1f}s", flush=True)
        if outcome != "ok":
            break
    return outcomes


def parse_response(text, count, settings):
    """(terms by item number, problem, usage). A response that did not finish normally is discarded as a whole."""
    try:
        response = json.loads(text)
        choice = response["choices"][0]
        usage = response.get("usage") or {}
        if choice["message"].get("refusal"):
            return {}, "refusal", usage
        if choice.get("finish_reason") != "stop":
            return {}, "not_finished", usage
        rows = json.loads(choice["message"]["content"])["items"]
    except (ValueError, KeyError, IndexError, TypeError):
        return {}, "unreadable", {}
    numbers = Counter(row.get("n") for row in rows if isinstance(row, dict))
    terms = {}
    for row in rows:
        n = row.get("n") if isinstance(row, dict) else None
        if not isinstance(n, int) or isinstance(n, bool) or not 1 <= n <= count or numbers[n] != 1 or not isinstance(row.get("terms"), list):
            continue
        kept = []
        for term in row["terms"]:
            words = tokenize(term) if isinstance(term, str) else []
            if 1 <= len(words) <= settings["max_term_words"] and " ".join(words) not in kept:
                kept.append(" ".join(words))
        terms[n] = kept[:settings["max_terms"]]
    return terms, None, usage


def collect(requests, records, plan):
    settings = plan["product"]
    by_id = {request["request_id"]: request for request in requests}
    reserved = {record["call"]: record for record in records if record["event"] == "reserved"}
    items, problems, usage = {}, Counter(), Counter()
    for record in records:
        request = by_id.get(reserved[record["call"]]["request_id"]) if record["event"] == "completed" else None
        if request is None:
            continue
        if record["outcome"] != "ok":
            problems[record["outcome"]] += 1
            continue
        terms, problem, used = parse_response(record["response_text"], len(request["item_ids"]), settings)
        usage.update({key: used[key] for key in ("prompt_tokens", "completion_tokens") if isinstance(used.get(key), int)})
        if problem:
            problems[problem] += 1
        for n, kept in terms.items():
            items[request["item_ids"][n - 1]] = {"item_id": request["item_ids"][n - 1], "version": request["version"],
                                                 "text_sha256": request["item_sha256"][n - 1], "terms": kept, "call": record["call"]}
    requested = {item_id for request in requests for item_id in request["item_ids"]}
    return list(items.values()), sorted(requested - set(items)), dict(problems), dict(usage)


def build_features(dev, catalog, candidates, items, settings):
    """queries x candidates x 3 array following experiments/api_enrichment.json -> features.definition."""
    k1, b = settings["bm25"]["k1"], settings["bm25"]["b"]
    position = {item["item_id"]: i for i, item in enumerate(catalog)}
    enrich, novel = {}, {}
    for record in items:
        i = position[record["item_id"]]
        tokens = Counter(token for term in record["terms"] for token in term.split())
        own = set(tokenize(combine_metadata(catalog[i])))
        enrich[i], novel[i] = tokens, frozenset(token for token in tokens if token not in own)
    frequency = Counter(token for tokens in enrich.values() for token in tokens)
    idf = {token: math.log1p((len(enrich) - df + 0.5) / (df + 0.5)) for token, df in frequency.items()}
    average = (sum(sum(tokens.values()) for tokens in enrich.values()) / len(enrich)) if enrich else 1.0
    average = average or 1.0
    features = np.full((*candidates.shape, 3), np.nan, dtype=np.float32)
    for q, row in enumerate(dev):
        review = set(tokenize(combine_reviews(row)))
        for c, i in enumerate(candidates[q].tolist()):
            if i not in enrich:
                continue
            tokens, length = enrich[i], sum(enrich[i].values())
            matched = [token for token in tokens if token in review]
            new = [token for token in matched if token in novel[i]]
            features[q, c, 0] = sum(idf[t] * tokens[t] * (k1 + 1) / (tokens[t] + k1 * (1 - b + b * length / average)) for t in matched)
            features[q, c, 1] = sum(idf[t] for t in new)
            features[q, c, 2] = len(new) / len(novel[i]) if novel[i] else 0.0
    return features


def load_catalog(path, baseline=None):
    """The catalog file alone. With a baseline, its hash must equal the frozen data manifest."""
    path = Path(path)
    if path.name != "catalog.json":
        raise SystemExit("Only catalog.json may feed a prompt")
    digest = sha256_file(path)
    if baseline and read_json(Path(baseline) / "manifest.json")["dataset"]["files"]["catalog.json"]["sha256"] != digest:
        raise SystemExit("catalog.json differs from the frozen baseline data")
    return json.loads(path.read_text(encoding="utf-8")), digest


def run_build(args):
    plan = read_json(args.plan)
    catalog, digest = load_catalog(args.catalog, args.baseline)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=False)
    done = {(row["item_id"], row["text_sha256"], row["version"]) for path in args.done for row in read_jsonl(path)}
    requests = build_requests(catalog, plan, done, args.batch_size, args.max_requests)
    verify_requests(requests, catalog, plan)
    write_jsonl(output / "requests.jsonl", requests)
    settings, price = plan["product"], plan["pricing_usd_per_million_tokens"]
    chars = np.asarray([len(canonical(request["body"]["messages"])) for request in requests])
    sizes = np.asarray([len(request["item_ids"]) for request in requests])
    input_tokens = int(chars.sum() / 4)
    output_tokens = int(sizes.sum() * (12 + 4 * settings["max_terms"]))
    counts = Ledger(PROJECT_ROOT / plan["ledger"], plan).counts()
    summary = {"api_calls_made_by_this_command": 0, "catalog_sha256": digest, "plan_sha256": sha256_file(args.plan), "operation_sha256": sha256_file(__file__),
               "requests_jsonl_sha256": sha256_file(output / "requests.jsonl"), "products": int(sizes.sum()), "products_already_collected": len(catalog) - int(sizes.sum()) if not args.max_requests else None,
               "requests": len(requests), "batch_size": args.batch_size or settings["batch_size"],
               "message_chars_per_request": {"mean": float(chars.mean()), "max": int(chars.max())} if len(requests) else None,
               "estimate_not_measured": {"basis": "4 characters per input token; 12 + 4 per term output tokens per product at the term cap. The first real response's usage replaces this.",
                                         "input_tokens": input_tokens, "output_tokens_at_cap": output_tokens,
                                         "largest_request_output_tokens_at_cap": int(sizes.max() * (12 + 4 * settings["max_terms"])) if len(requests) else 0,
                                         "max_completion_tokens": plan["parameters"]["max_completion_tokens"],
                                         "usd": round(input_tokens * price["input"] / 1e6 + output_tokens * price["output"] / 1e6, 3)},
               "ledger": {**counts, "hard_cap": plan["hard_cap"], "remaining_after_these_requests": plan["hard_cap"] - counts["total"] - len(requests)},
               "sending_enabled": plan["sending"].get("enabled") is True}
    write_json(output / "summary.json", summary)
    print(f"built {len(requests)} requests for {int(sizes.sum())} products (0 API calls). Estimated, not measured: {input_tokens} input tokens, "
          f"{output_tokens} output tokens at the cap, about ${summary['estimate_not_measured']['usd']}. Ledger {counts['total']}/{plan['hard_cap']}.", flush=True)


def run_verify(args):
    plan = read_json(args.plan)
    catalog, _ = load_catalog(args.catalog, args.baseline)
    print(f"{verify_requests(read_jsonl(args.requests), catalog, plan)} requests reproduce from the catalog and the plan", flush=True)


def run_status(args):
    plan = read_json(args.plan)
    counts = Ledger(PROJECT_ROOT / plan["ledger"], plan).counts()
    print(json.dumps({"calls": counts["total"], "hard_cap": plan["hard_cap"], "course_limit": plan["course_limit"], "by_stage": counts["by_stage"],
                      "stage_budgets": plan["stages"], "sending_enabled": plan["sending"].get("enabled") is True}, indent=2), flush=True)


def run_send(args):
    plan = read_json(args.plan)
    catalog, _ = load_catalog(args.catalog, args.baseline)
    ledger = Ledger(PROJECT_ROOT / plan["ledger"], plan)
    requests = read_jsonl(args.requests)
    if args.dry_run:
        info = plan_send(requests, plan, ledger, args.stage, args.approve, skip_completed_only=args.skip_completed_ok)
        verify_requests(info["selected_requests"], catalog, plan)
        summary = {k: v for k, v in info.items() if k not in ("pending_requests", "selected_requests")}
        summary["dry_run"] = True
        print(json.dumps(summary, indent=2), flush=True)
        if not info["within_hard_cap"]:
            raise SystemExit(
                f"Dry-run cap check failed: ledger {info['ledger_total']} + pending {info['pending_count']} "
                f"= {info['projected_total_all_pending']} > hard_cap {info['hard_cap']}."
            )
        return
    outcomes = send(
        requests, catalog, plan, ledger, args.stage, args.approve, http_transport,
        skip_completed_only=args.skip_completed_ok, progress=True,
    )
    print(f"sent {len(outcomes)} requests: {dict(Counter(outcomes))}. Ledger {ledger.counts()['total']}/{plan['hard_cap']}.", flush=True)
    if outcomes and outcomes[-1] != "ok":
        raise SystemExit(f"Stopped at first non-ok outcome: {outcomes[-1]}")


def run_collect(args):
    plan = read_json(args.plan)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=False)
    requests = [request for path in args.requests for request in read_jsonl(path)]
    ledger = Ledger(PROJECT_ROOT / plan["ledger"], plan)
    items, missing, problems, usage = collect(requests, ledger.records(), plan)
    write_jsonl(output / "items.jsonl", items)
    write_json(output / "missing_item_ids.json", missing)
    terms = np.asarray([len(item["terms"]) for item in items])
    summary = {"products_requested": len(items) + len(missing), "products_collected": len(items), "products_missing": len(missing),
               "products_with_no_term": int((terms == 0).sum()), "mean_terms": float(terms.mean()) if len(terms) else None, "response_problems": problems,
               "usage_tokens": usage, "ledger": ledger.counts(), "items_jsonl_sha256": sha256_file(output / "items.jsonl"), "plan_sha256": sha256_file(args.plan)}
    write_json(output / "summary.json", summary)
    print(json.dumps(summary, indent=2), flush=True)


def run_features(args):
    from reviewmatch.preparation import load_frozen
    started = time.perf_counter()
    plan = read_json(args.plan)
    output = Path(args.output)
    if output.exists():
        raise SystemExit("Output file exists")
    dataset, _, _, dev = load_frozen(args.data_dir, args.baseline)
    with np.load(args.u50, allow_pickle=False) as saved:
        query_ids, candidates = saved["query_ids"], saved["candidates"]
    if query_ids.tolist() != [row["query_id"] for row in dev]:
        raise SystemExit("u50_dev.npz query order differs from DEV")
    items = read_jsonl(args.items)
    features = build_features(dev, dataset.catalog, candidates.astype(np.int64), items, plan["features"])
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez(output, query_ids=query_ids, candidates=candidates, features=features, names=np.asarray(plan["features"]["names"]))
    print(f"features {features.shape}, products with a record {len(items)}, missing share {float(np.isnan(features[:, :, 0]).mean()):.4f}, "
          f"{time.perf_counter() - started:.1f}s", flush=True)


def self_test():
    def blocked(*_, **__):
        raise AssertionError("self-test reached the network")
    real_urlopen, urllib.request.urlopen = urllib.request.urlopen, blocked
    try:
        plan = {"model": "gpt-4o-mini-2024-07-18", "endpoint": "https://example.invalid", "parameters": {"temperature": 0}, "timeout_seconds": 1,
                "hard_cap": 3, "stages": {"pilot": 2, "products": 5}, "sending": {"enabled": False},
                "product": {"version": "t", "batch_size": 3, "order_seed": 1, "title_chars": 30, "store_chars": 10, "features_chars": 20, "max_terms": 2,
                            "max_term_words": 2, "instruction": "List up to {max_terms} terms of {max_term_words} words."},
                "features": {"bm25": {"k1": 1.2, "b": 0.75}}}
        catalog = [{"item_id": f"P{i}", "title": f"Widget <b>number</b> {i} &amp; friends", "store": "Acme", "features": "red steel frame " * 5, "description": None} for i in range(7)]
        requests = build_requests(catalog, plan)
        assert [len(r["item_ids"]) for r in requests] == [3, 3, 1] and verify_requests(requests, catalog, plan) == 3
        assert sorted(i for r in requests for i in r["item_ids"]) == sorted(item["item_id"] for item in catalog)
        user = requests[0]["body"]["messages"][1]["content"]
        assert "<b>" not in user and "&amp;" not in user and all(len(line) < 80 for line in user.splitlines())
        assert canonical(build_requests(catalog, plan)) == canonical(requests)
        tampered = json.loads(canonical(requests[0]))
        tampered["body"]["messages"][1]["content"] += "\n4. words that are not in the catalog"
        for bad in (tampered, {**requests[0], "item_ids": ["P0", "P0", "P1"]}):
            try:
                verify_requests([bad], catalog, plan)
                raise AssertionError("a changed request passed verification")
            except ValueError:
                pass

        def reply(body, finish="stop", extra=()):
            count = len(json.loads(body)["messages"][1]["content"].splitlines())
            rows = [{"n": n, "terms": ["Gadget!", "gadget", "a b c", "tool kit", "spare"]} for n in range(1, count + 1) if n != 2] + list(extra)
            return json.dumps({"choices": [{"finish_reason": finish, "message": {"content": json.dumps({"items": rows}), "refusal": None}}],
                               "usage": {"prompt_tokens": 10, "completion_tokens": 5}})
        sent = []

        def fake(endpoint, payload, timeout):
            sent.append(payload)
            if len(sent) == 2:
                return "ok", 200, reply(payload, finish="length")
            return "ok", 200, reply(payload, extra=[{"n": 3, "terms": ["dup"]}, {"n": 99, "terms": ["out"]}] if len(sent) == 1 else ())

        with tempfile.TemporaryDirectory() as folder:
            ledger = Ledger(Path(folder) / "calls.jsonl", plan)
            for arguments in ((plan, "pilot", 2), ({**plan, "sending": {"enabled": True}}, "pilot", None), ({**plan, "sending": {"enabled": True}, "model": "gpt-4o"}, "pilot", 2)):
                try:
                    send(requests, catalog, arguments[0], ledger, arguments[1], arguments[2], fake)
                    raise AssertionError("a blocked send went through")
                except SystemExit:
                    pass
            assert not sent and ledger.counts()["total"] == 0
            enabled = {**plan, "sending": {"enabled": True}}
            ledger = Ledger(Path(folder) / "calls.jsonl", enabled)
            assert send(requests, catalog, enabled, ledger, "pilot", 2, fake) == ["ok", "ok"] and len(sent) == 2
            try:
                send(requests, catalog, enabled, ledger, "pilot", 1, fake)
                raise AssertionError("the stage budget did not stop a send")
            except RuntimeError:
                pass
            assert len(sent) == 2 and send(requests, catalog, enabled, ledger, "products", 5, lambda *_: ("unknown", None, "TimeoutError")) == ["unknown"]
            assert ledger.counts() == {"total": 3, "by_stage": {"pilot": 2, "products": 1}}
            assert send(requests, catalog, enabled, ledger, "products", 5, fake) == [] and len(sent) == 2  # every request is already in the ledger
            extra = build_requests(catalog, {**enabled, "product": {**plan["product"], "batch_size": 7}})
            try:
                send(extra, catalog, {**enabled, "product": {**plan["product"], "batch_size": 7}}, ledger, "products", 1, fake)
                raise AssertionError("the hard cap did not stop a send")
            except RuntimeError:
                pass
            records = ledger.records()
            assert [record["event"] for record in records] == ["reserved", "completed"] * 3 and "Authorization" not in canonical(records)
            items, missing, problems, usage = collect(requests, records, enabled)
            first = requests[0]["item_ids"]
            assert {item["item_id"] for item in items} == {first[0]} and all(item["terms"] == ["gadget", "tool kit"] for item in items)
            assert missing == sorted(set(i for r in requests for i in r["item_ids"]) - {first[0]})
            assert problems == {"not_finished": 1, "unknown": 1} and usage == {"prompt_tokens": 20, "completion_tokens": 10}
            done = {(item["item_id"], item["text_sha256"], item["version"]) for item in items}
            assert sorted(i for r in build_requests(catalog, plan, done) for i in r["item_ids"]) == missing

            # Verify skip_completed_only resume: batches 1-3 ok, batch 4 fails -> resumes from batch 4
            cat5 = [{"item_id": f"Q{i}", "title": f"Item {i}", "store": "Brand", "features": "steel", "description": None} for i in range(10)]
            plan5 = {**enabled, "hard_cap": 10, "stages": {"products": 10}, "product": {**plan["product"], "batch_size": 2}}
            reqs5 = build_requests(cat5, plan5)
            assert len(reqs5) == 5
            ledger5 = Ledger(Path(folder) / "resume_calls.jsonl", plan5)
            r5_sent = []

            def fail_on_4th(endpoint, payload, timeout):
                r5_sent.append(sha256_text(payload.decode("utf-8")))
                if len(r5_sent) == 4:
                    return "http_error", 500, "server error"
                return "ok", 200, reply(payload)

            assert send(reqs5, cat5, plan5, ledger5, "products", 5, fail_on_4th, skip_completed_only=True) == ["ok", "ok", "ok", "http_error"]
            assert len(ledger5.completed_ok_request_ids()) == 3 and len(ledger5.request_ids()) == 4
            assert reqs5[3]["request_id"] not in ledger5.completed_ok_request_ids()
            pinfo = plan_send(reqs5, plan5, ledger5, "products", 5, skip_completed_only=True)
            assert pinfo["skipped_count"] == 3 and pinfo["pending_count"] == 2 and pinfo["first_pending_batch_1based"] == 4
            assert pinfo["first_pending_request_id"] == reqs5[3]["request_id"] and pinfo["within_hard_cap"] is True
            # Retry batch 4 hits timeout -> still does not mark batch 4 completed ok
            r5_timeout = []

            def timeout_once(endpoint, payload, timeout):
                r5_timeout.append(sha256_text(payload.decode("utf-8")))
                return "unknown", None, "TimeoutError"

            assert send(reqs5, cat5, plan5, ledger5, "products", 5, timeout_once, skip_completed_only=True) == ["unknown"]
            assert r5_timeout == [reqs5[3]["request_id"]]
            # Next resume sends batch 4 then batch 5, both ok
            r5_ok = []

            def ok_all(endpoint, payload, timeout):
                r5_ok.append(sha256_text(payload.decode("utf-8")))
                return "ok", 200, reply(payload)

            assert send(reqs5, cat5, plan5, ledger5, "products", 5, ok_all, skip_completed_only=True) == ["ok", "ok"]
            assert r5_ok == [reqs5[3]["request_id"], reqs5[4]["request_id"]]
            assert send(reqs5, cat5, plan5, ledger5, "products", 5, ok_all, skip_completed_only=True) == []
            assert ledger5.counts() == {"total": 7, "by_stage": {"products": 7}}
            items5, missing5, probs5, _ = collect(reqs5, ledger5.records(), plan5)
            assert len(items5) == 5 and probs5 == {"http_error": 1, "unknown": 1}  # reply() intentionally omits n==2 per batch

        dev = [{"reviews": [{"text": "great gadget for the kitchen"}] + [{"text": ""}] * 4}, {"reviews": [{"text": "nothing related"}] * 5}]
        records = [{"item_id": "P0", "terms": ["gadget", "widget holder"]}, {"item_id": "P1", "terms": []}]
        features = build_features(dev, catalog, np.asarray([[0, 1, 2], [0, 1, 2]]), records, plan["features"])
        assert features.shape == (2, 3, 3) and np.isnan(features[:, 2]).all() and (features[:, 1] == 0).all() and (features[1, 0] == 0).all()
        assert features[0, 0, 0] > 0 and features[0, 0, 1] > 0 and abs(features[0, 0, 2] - 0.5) < 1e-6  # novel tokens: gadget, holder; one is in the review
    finally:
        urllib.request.urlopen = real_urlopen
    print("self-test passed (no network, no project data)", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("self-test")
    for name in ("build", "verify", "status", "send", "collect", "features"):
        command = commands.add_parser(name)
        command.add_argument("--plan", required=True)
        if name in ("build", "verify", "send"):
            command.add_argument("--catalog", required=True, help="Path to catalog.json (the only data file these commands open)")
            command.add_argument("--baseline", required=True, help="Frozen baseline folder; its manifest pins the catalog hash")
        if name in ("verify", "send"):
            command.add_argument("--requests", required=True)
        if name in ("build", "collect", "features"):
            command.add_argument("--output", required=True)
    build, sender, collector, features = (commands.choices[name] for name in ("build", "send", "collect", "features"))
    build.add_argument("--done", nargs="*", default=[], help="items.jsonl files whose products are skipped")
    build.add_argument("--batch-size", type=int)
    build.add_argument("--max-requests", type=int)
    sender.add_argument("--stage", required=True)
    sender.add_argument("--approve", type=int, help="Number of calls the user approved for this run")
    sender.add_argument("--skip-completed-ok", action="store_true", help="Skip only request_ids recorded as completed ok (retry failed/incomplete batches)")
    sender.add_argument("--dry-run", action="store_true", help="Inspect pending batches and cap headroom with 0 API calls and no ledger writes")
    collector.add_argument("--requests", nargs="+", required=True)
    for option in ("data-dir", "baseline", "u50", "items"):
        features.add_argument("--" + option, required=True)
    args = parser.parse_args()
    if args.command == "self-test":
        return self_test()
    {"build": run_build, "verify": run_verify, "status": run_status, "send": run_send, "collect": run_collect, "features": run_features}[args.command](args)


if __name__ == "__main__":
    sys.exit(main())
