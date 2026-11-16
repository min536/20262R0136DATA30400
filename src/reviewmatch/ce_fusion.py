"""Stage 6 fusion: the AWS cross-encoder scores combined with the S5-dense signals inside the same top-50 candidates.

The cross-encoder scored the top 50 of the S5-dense order (v2 z-score + 0.5 x BERT z-score, the weight used for the
S5-dense test predictions). Every fusion choice is made on four DEV folds and applied to the fifth, as in Stage 5.
The candidate set itself uses the weight chosen on all of DEV, so the anchor here is that in-sample order (2,489
DEV hits@10); the out-of-fold S5-dense result (2,485) is reported beside it.
"""

import argparse
from pathlib import Path
import time

import numpy as np

from .artifacts import environment_snapshot, read_json, seed_everything, source_fingerprint, write_json
from .data import sha256_file
from .dense_fusion import cross_select, best_parameter, dense_cosines, dev_folds, load_dense, pool_ranks, zscore
from .lexical_rerank import labels_for, predict, rank_summary, ranks_of, train_ranker
from .lexical_trials import paired_bootstrap
from .metrics import evaluate_retrieval
from .predictions import read_predictions, validate_prediction_file, write_predictions
from .preparation import digest_object, load_frozen
from .token_cache import verify_tokens


STACK_FEATURES = ("ce_score", "ce_rank", "ce_gap_to_top", "rr_score", "rr_rank", "dense_cosine", "dense_rank", "s5_rank")


def top_candidates(rerank_scores, dense_scores, candidates, weight, depth):
    fused = zscore(rerank_scores) + weight * zscore(dense_scores)
    order = np.lexsort((np.broadcast_to(np.arange(candidates.shape[1]), candidates.shape), -fused), axis=1)[:, :depth]
    take = lambda values: np.take_along_axis(values, order, axis=1)
    return take(candidates), take(rerank_scores), take(dense_scores)


def bi_encoder_extras(query_vectors, item_vectors, exclude, k, batch_size=512):
    """Per query, the first k catalog positions of the full-catalog bi-encoder order (descending dot product, ties by lower
    position) that are not in its exclude row (the candidates the cross-encoder already scored)."""
    exclude = np.asarray(exclude)
    if exclude.ndim != 2 or len(exclude) != len(query_vectors) or k < 1 or batch_size < 1:
        raise ValueError("Invalid bi-encoder query rows, candidate count or batch size")
    width = min(item_vectors.shape[0], exclude.shape[1] + k + 64)
    extras = np.empty((len(exclude), k), dtype=np.int64)
    for start in range(0, len(exclude), batch_size):
        scores = np.asarray(query_vectors[start:start + batch_size], dtype=np.float32) @ item_vectors.T
        part = np.argpartition(-scores, width - 1, axis=1)[:, :width]
        part_scores = np.take_along_axis(scores, part, axis=1)
        order = np.lexsort((part, -part_scores), axis=1)
        for row, ranked in enumerate(np.take_along_axis(part, order, axis=1)):
            present = set(exclude[start + row].tolist())
            kept = [item for item in ranked.tolist() if item not in present][:k]
            if len(kept) < k:
                raise ValueError("The bi-encoder list is too short to fill the extra candidates")
            if width < item_vectors.shape[0] and scores[row, kept[-1]] == part_scores[row].min():
                tied_order = np.argsort(-scores[row], kind="stable")
                kept = [item for item in tied_order.tolist() if item not in present][:k]
            extras[start + row] = kept
    return extras


def finite_ranks(values):
    """1-based descending rank among each row's finite entries (ties keep column order); NaN entries stay NaN."""
    present = np.isfinite(values)
    return np.where(present, pool_ranks(np.where(present, values, -np.inf)).astype(np.float64), np.nan)


def union_features(ce, rr, dense, s5_position):
    """The eight Stage 6 features over the cross-encoder top-100 plus extra candidates. An extra candidate outside the Stage 1
    pool has no v2 score or S5-dense position: those stay NaN (missing for LightGBM). Without NaN this equals stack_features."""
    columns = (ce, pool_ranks(ce), ce - ce.max(axis=1, keepdims=True), rr, finite_ranks(rr), dense, pool_ranks(dense), s5_position)
    return np.stack([np.asarray(c, dtype=np.float64) for c in columns], axis=2).astype(np.float32)


def pool_lookup(pool, pool_values, candidates):
    """Value of pool_values at each candidate's column in its query's pool row; NaN when the candidate is not in the pool."""
    result = np.full(candidates.shape, np.nan)
    for row in range(len(candidates)):
        column = {item: c for c, item in enumerate(pool[row].tolist())}
        for j, item in enumerate(candidates[row].tolist()):
            if item in column:
                result[row, j] = pool_values[row, column[item]]
    return result


def union_signals(s, k):
    """Cross-encoder top-100 followed by the first k extra candidates, with every signal the union stack reads."""
    x = s["union"]
    join = lambda base, extra: np.concatenate([base, extra[:, :k]], axis=1)
    position = np.broadcast_to(np.arange(1, s["candidates"].shape[1] + 1, dtype=np.float64), s["candidates"].shape)
    return {"candidates": join(s["candidates"], x["candidates"]), "ce": join(s["ce"], x["ce"]), "rr": join(s["rr"], x["rr"]),
            "dense": join(s["dense"], x["dense"]), "s5_position": join(position, x["s5_position"])}


def verified_preparation(path):
    """Manifest of a finished CPU preparation whose artifacts still match their recorded SHA-256."""
    manifest = read_json(Path(path) / "preparation_manifest.json")
    if not manifest.get("complete") or any(sha256_file(Path(path) / name) != digest for name, digest in manifest["artifact_sha256"].items()):
        raise ValueError(f"Prepared inputs are incomplete or changed: {path}")
    return manifest


def ordered_ranks(scores, candidates, gold, missing):
    """Rank of gold after sorting candidates by descending score; ties keep the S5-dense candidate order."""
    order = np.lexsort((np.broadcast_to(np.arange(scores.shape[1]), scores.shape), -scores), axis=1)
    return ranks_of(np.take_along_axis(candidates, order, axis=1), gold, missing), order


def ce_columns(ce):
    """Score, within-query rank and gap to the query's top score. A query the scorer skipped (a NaN row) stays NaN in all three,
    which LightGBM treats as missing."""
    present = np.isfinite(ce).all(axis=1, keepdims=True)
    if not (present | np.isnan(ce).all(axis=1, keepdims=True)).all():
        raise ValueError("Cross-encoder rows must be fully scored or fully skipped")
    filled = np.where(present, ce, 0.0)
    return [np.where(present, c, np.nan) for c in (filled, pool_ranks(filled).astype(np.float64), filled - filled.max(axis=1, keepdims=True))]


def stack_features(ce, rr, dense, extras=()):
    """The eight Stage 6 features, then score/rank/gap for each extra cross-encoder (none: the original C4 matrix)."""
    position = np.broadcast_to(np.arange(1, ce.shape[1] + 1, dtype=np.float64), ce.shape)
    columns = (ce, pool_ranks(ce), ce - ce.max(axis=1, keepdims=True), rr, pool_ranks(rr), dense, pool_ranks(dense), position)
    for extra in extras:
        columns += tuple(ce_columns(extra))
    return np.stack([np.asarray(c, dtype=np.float64) for c in columns], axis=2).astype(np.float32)


def stack_names(extra_ids):
    return STACK_FEATURES + tuple(f"{name}_{part}" for name in extra_ids for part in ("score", "rank", "gap"))


def score_run_identity(folder, preparation, tokens, columns=None):
    folder = Path(folder)
    session = read_json(folder.parent.parent / "session.json")["binding"]
    plan = session["plan"]
    candidates = plan["candidates"]
    if (session["preparation"] != digest_object(preparation) or session["tokens"] != tokens
            or session["smoke"] or candidates["depth"] != preparation["candidate_depth"]
            or candidates.get("columns") != columns):
        raise ValueError(f"Cross-encoder session does not match the prepared candidates: {folder}")
    training = read_json(folder / "training.json")
    trial = next((trial for trial in plan["trials"] if trial["id"] == folder.name), None)
    if trial is None or not training["complete"]:
        raise ValueError(f"Cross-encoder trial is incomplete or not in its session plan: {folder}")
    checkpoint = training["checkpoint_sha256"]
    if trial.get("init_checkpoint") and checkpoint != trial["init_checkpoint"]["sha256"]:
        raise ValueError(f"Cross-encoder trial used a different initial checkpoint: {folder}")
    identity = {"checkpoint": checkpoint, "tokens": tokens, "layout": plan["input"]}
    if "query_supplement" in session:
        identity["query_supplement"] = session["query_supplement"]
    return digest_object(identity), checkpoint


def load_ce_scores(folder, key, shape, identity=None):
    """One cross-encoder's scores for a split, checked against its manifest. A scorer that skipped queries (no second review
    window) leaves query_index.npy beside its scores; the skipped rows come back as NaN."""
    folder = Path(folder) / key
    manifest = read_json(folder / "manifest.json")
    if identity is not None:
        binding = manifest["binding"]
        if not manifest["complete"] or binding["identity"] != f"{identity}:{key}":
            raise ValueError(f"Cross-encoder {key} scores do not belong to the planned session: {folder}")
    if sha256_file(folder / "scores.npy") != manifest["scores_sha256"]:
        raise ValueError(f"Cross-encoder {key} scores changed in {folder}")
    scores = np.load(folder / "scores.npy", allow_pickle=False).astype(np.float64)
    if not np.isfinite(scores).all():
        raise ValueError(f"Cross-encoder {key} scores are not finite in {folder}")
    if (folder / "query_index.npy").exists():
        subset = read_json(folder / "query_index.json")
        if sha256_file(folder / "query_index.npy") != subset["sha256"]:
            raise ValueError(f"Cross-encoder {key} query subset changed in {folder}")
        index = np.load(folder / "query_index.npy", allow_pickle=False)
        if (index.ndim != 1 or not np.issubdtype(index.dtype, np.integer)
                or subset["queries_total"] != shape[0] or subset.get("queries_scored", len(index)) != len(index)
                or scores.shape != (len(index), shape[1]) or len(np.unique(index)) != len(index)
                or len(index) == 0 or index.min() < 0 or index.max() >= shape[0]):
            raise ValueError(f"Cross-encoder {key} query subset does not fit the split")
        full = np.full(shape, np.nan)
        full[index] = scores
        scores = full
    if scores.shape != shape:
        raise ValueError(f"Cross-encoder {key} scores do not match the candidates")
    return scores, manifest


def select_candidate(plan, eligible, dev_best, comparisons):
    policy = plan["selection"].get("candidate_policy")
    if policy is None:
        return dev_best
    reference = policy["reference"]
    if reference not in eligible:
        raise ValueError("Candidate selection reference must be an eligible method")
    kind = "stacked_multi" if policy["kind"] == "positive_ci" else "stacked_union"
    alternatives = {method["id"]: method for method in plan["methods"] if method["type"] == kind}
    candidates = [name for name in eligible if name in alternatives and name != reference
                  and comparisons[f"{name}_vs_{reference}"]["ci95"][0] > 0]
    if policy["kind"] == "positive_ci":
        return candidates[0] if candidates else reference
    if policy["kind"] != "smallest_union":
        raise ValueError("Unknown candidate selection policy")
    selected = reference
    for name in sorted(candidates, key=lambda name: alternatives[name]["extra_columns"]):
        if selected == reference or comparisons[f"{name}_vs_{selected}"]["ci95"][0] > 0:
            selected = name
    return selected


def run(args):
    import lightgbm

    started = time.perf_counter()
    plan = read_json(args.plan)
    inputs = plan["inputs"]
    dev_only = bool(getattr(args, "dev_only", False))
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "status.json", {"state": "running"})
    try:
        dataset, split, training, validation = load_frozen(args.data_dir, args.baseline)
        fusion_run, ce_folder, prepared = Path(inputs["fusion_run"]), Path(inputs["ce_results"]), Path(inputs["prepared"])
        fusion_summary, fusion_inputs = read_json(fusion_run / "summary.json"), read_json(fusion_run / "inputs.json")
        base_manifest = verified_preparation(prepared)
        weight, depth = fusion_summary["selected_test_parameter"]["dense_weight"], base_manifest["candidate_depth"]
        rerank_run = Path(fusion_inputs["plan"]["inputs"]["rerank_run"])
        if sha256_file(rerank_run / "candidate_scores.npz") != fusion_inputs["candidate_scores_sha256"]:
            raise ValueError("Candidate scores differ from those the S5-dense run used")
        saved = np.load(rerank_run / "candidate_scores.npz", allow_pickle=False)
        item_ids = [item["item_id"] for item in dataset.catalog]
        if list(saved["item_ids"]) != item_ids:
            raise ValueError("Stage 5 candidate positions use a different catalog order")
        sets = {"dev": ("validation", validation), "test": ("test", dataset.test)}
        query_ids = {key: [row["query_id"] for row in rows] for key, (_, rows) in sets.items()}
        catalog_vectors, query_vectors, dense_record = load_dense(fusion_inputs["plan"], item_ids, query_ids)
        if dense_record["feature_sha256"] != fusion_inputs["dense"]["feature_sha256"]:
            raise ValueError("Dense features differ from those the S5-dense run used")
        manifest_path = getattr(args, "token_manifest", None)
        token_manifest = read_json(manifest_path) if manifest_path else verify_tokens(Path(args.tokens))
        if (not token_manifest["complete"] or token_manifest["dataset"] != dataset.manifest()
                or token_manifest["catalog_ids"] != item_ids
                or token_manifest["query_ids"] != [row["query_id"] for row in dataset.train + dataset.test]):
            raise ValueError("Token cache row order or release data differs")
        token_identity = token_manifest["cache_identity"]
        if base_manifest["token_cache_identity"] != token_identity or base_manifest["data"] != dataset.manifest():
            raise ValueError("Prepared candidates use a different token cache or release")
        base_identity, checkpoint = score_run_identity(ce_folder, base_manifest, token_identity)
        extra_identities = {e["id"]: score_run_identity(e["path"], base_manifest, token_identity)[0] for e in inputs.get("extra_ce", [])}
        token_row = {cid: i for i, cid in enumerate(token_manifest["catalog_ids"])}
        to_token = np.asarray([token_row[cid] for cid in item_ids], dtype=np.int64)

        extra_candidates = inputs.get("extra_candidates")
        extra_parts = []
        if extra_candidates is not None:
            extra_prepared = Path(extra_candidates["prepared"])
            extra_manifest = verified_preparation(extra_prepared)
            if (extra_manifest.get("kind") != "cross_encoder_extra_candidates"
                    or extra_manifest["sources"]["base_preparation_manifest_sha256"] != sha256_file(prepared / "preparation_manifest.json")):
                raise ValueError("Extra candidates were built on a different cross-encoder candidate set")
            expected_start = 0
            for part in extra_candidates["scores"]:
                first, stop = part["columns"]
                if first != expected_start or not first < stop <= extra_manifest["candidate_depth"]:
                    raise ValueError("Extra score columns must cover the prepared candidates once in order")
                identity, part_checkpoint = score_run_identity(part["path"], extra_manifest, token_identity, part["columns"])
                if part_checkpoint != checkpoint:
                    raise ValueError("Extra candidates must be scored with the primary checkpoint")
                extra_parts.append((part["path"], first, stop, identity))
                expected_start = stop
            if expected_start != extra_manifest["candidate_depth"]:
                raise ValueError("Extra score columns do not cover the prepared candidates")

        signals = {}
        for key, (name, rows) in sets.items():
            if dev_only and key == "test":
                continue
            if list(saved[f"{name}_query_ids"]) != query_ids[key]:
                raise ValueError(f"Saved {name} query order differs")
            pool = saved[f"{name}_candidates"].astype(np.int64)
            cand, rr, dense = top_candidates(saved[f"{name}_scores"].astype(np.float64), dense_cosines(query_vectors[key], catalog_vectors, pool), pool, weight, depth)
            if not np.array_equal(to_token[cand], np.load(prepared / f"{key}_candidate_rows.npy")):
                raise ValueError(f"Rebuilt {key} top-{depth} differs from the candidates the cross-encoder scored")
            ce, _ = load_ce_scores(ce_folder, key, cand.shape, base_identity)
            if not np.isfinite(ce).all():
                raise ValueError(f"Primary cross-encoder {key} scores must cover every query")
            extra = {e["id"]: load_ce_scores(e["path"], key, cand.shape, extra_identities[e["id"]])[0] for e in inputs.get("extra_ce", [])}
            signals[key] = {"candidates": cand, "rr": rr, "dense": dense, "s5": zscore(rr) + weight * zscore(dense), "ce": ce, "extra": extra}
            if extra_candidates is not None:
                if "encoder" in extra_manifest["sources"]:
                    # Extras of another bi-encoder (operations/build_be_extra_candidates.py): this run holds only the bert_top2
                    # vectors, so the verified prepared rows are used as they are; the dense feature stays the bert_top2 cosine.
                    from_token = np.empty(len(to_token), dtype=np.int64)
                    from_token[to_token] = np.arange(len(to_token))
                    extras = from_token[np.load(extra_prepared / f"{key}_candidate_rows.npy").astype(np.int64)]
                    if any(np.isin(extras[i], cand[i]).any() for i in range(len(extras))):
                        raise ValueError(f"Prepared {key} extra candidates overlap the scored top candidates")
                else:
                    extras = bi_encoder_extras(query_vectors[key], catalog_vectors, cand, extra_manifest["candidate_depth"])
                    if not np.array_equal(to_token[extras], np.load(extra_prepared / f"{key}_candidate_rows.npy")):
                        raise ValueError(f"Rebuilt {key} extra candidates differ from those the cross-encoder scored")
                scored = np.full(extras.shape, np.nan)
                for path, first, stop, identity in extra_parts:
                    scored[:, first:stop] = load_ce_scores(path, key, (len(extras), stop - first), identity)[0]
                if not np.isfinite(scored).all():
                    raise ValueError(f"Extra {key} candidates are not all scored")
                pool_scores = saved[f"{name}_scores"].astype(np.float64)
                pool_position = pool_ranks(zscore(pool_scores) + weight * zscore(dense_cosines(query_vectors[key], catalog_vectors, pool))).astype(np.float64)
                signals[key]["union"] = {"candidates": extras, "ce": scored, "rr": pool_lookup(pool, pool_scores, extras),
                                         "dense": dense_cosines(query_vectors[key], catalog_vectors, extras), "s5_position": pool_lookup(pool, pool_position, extras)}

        positions = {item_id: index for index, item_id in enumerate(item_ids)}
        gold = np.asarray([positions[row["item_id"]] for row in validation])
        missing = depth + 1
        dev = signals["dev"]
        fold_of = dev_folds(len(validation), plan["dev_folds"]["k"], plan["dev_folds"]["seed"])
        write_json(output / "inputs.json", {
            "plan": plan, "plan_sha256": sha256_file(args.plan), "data": dataset.manifest(), "fusion_summary_sha256": sha256_file(fusion_run / "summary.json"),
            "ce_dev_scores_sha256": read_json(ce_folder / "dev" / "manifest.json")["scores_sha256"], "ce_test_scores_sha256": None if dev_only else read_json(ce_folder / "test" / "manifest.json")["scores_sha256"], "dev_only": dev_only,
            "extra_ce": [{**e, "scores_sha256": {k: read_json(Path(e["path"]) / k / "manifest.json")["scores_sha256"] for k in (("dev",) if dev_only else ("dev", "test"))},
                          "dev_queries_scored": int(np.isfinite(dev["extra"][e["id"]]).all(axis=1).sum())} for e in inputs.get("extra_ce", [])],
            "s5_weight": weight, "depth": depth, "ce_checkpoint_sha256": checkpoint, "source": source_fingerprint(),
            "environment": {**environment_snapshot(), "lightgbm": lightgbm.__version__}, "seeding": seed_everything(42),
            **({"extra_candidates": {**extra_candidates, "preparation_manifest_sha256": sha256_file(extra_prepared / "preparation_manifest.json"),
                                     "scores_sha256": [{k: read_json(Path(p["path"]) / k / "manifest.json")["scores_sha256"] for k in (("dev",) if dev_only else ("dev", "test"))}
                                                       for p in extra_candidates["scores"]],
                                     "dev_gold_in_union": int((dev["union"]["candidates"] == gold[:, None]).any(axis=1).sum() + (dev["candidates"] == gold[:, None]).any(axis=1).sum())}}
               if extra_candidates is not None else {}),
        })

        def grid_scores(method, parameter, s):
            if method["type"] == "s5_plus_ce":
                return zscore(s["s5"]) + parameter["ce_weight"] * zscore(s["ce"])
            return zscore(s["rr"]) + parameter["dense_weight"] * zscore(s["dense"]) + parameter["ce_weight"] * zscore(s["ce"])

        def grid(method):
            if method["type"] == "s5_plus_ce":
                return [{"ce_weight": w} for w in method["ce_weights"]]
            return [{"dense_weight": a, "ce_weight": b} for a in method["dense_weights"] for b in method["ce_weights"]]

        def cross_fit(method, features, labels, names):
            scores, models, folds = np.empty(labels.shape), [], []
            for fold in range(plan["dev_folds"]["k"]):
                fit, held = np.flatnonzero(fold_of != fold), fold_of == fold
                shuffled = np.random.default_rng(method["ranker"]["seed"] + fold).permutation(fit)
                stop_count = int(round(method["early_stopping_fraction"] * len(fit)))
                stop, train = np.sort(shuffled[:stop_count]), np.sort(shuffled[stop_count:])
                model = train_ranker(lightgbm, method["configuration"], method["ranker"], features[train], labels[train], features[stop], labels[stop], feature_names=names)
                scores[held] = predict(model, features[held])
                gain = model.feature_importance(importance_type="gain")
                folds.append({"fold": fold, "best_iteration": int(model.best_iteration), "gain_share": {n: float(g) / (float(gain.sum()) or 1.0) for n, g in zip(names, gain)}})
                models.append(model)
            return scores, models, folds

        results, oof_ranks, oof_scores, test_scores, method_candidates = {}, {}, {}, {}, {}
        for method in plan["methods"]:
            begin = time.perf_counter()
            width = depth
            if method["type"] == "anchor":
                scores = -np.broadcast_to(np.arange(depth, dtype=np.float64), dev["s5"].shape).copy()
                ranks, _ = ordered_ranks(scores, dev["candidates"], gold, missing)
                if int((ranks <= 10).sum()) != inputs["anchor_dev_hits_at_10"]:
                    raise ValueError(f"Top-{depth} order does not reproduce the recorded S5-dense in-sample DEV hits")
                record = {"parameters": None}
                if not dev_only:
                    test_scores[method["id"]] = -np.broadcast_to(np.arange(depth, dtype=np.float64), signals["test"]["s5"].shape).copy()
            elif method["type"] == "ce_only":
                scores = dev["ce"]
                ranks, _ = ordered_ranks(scores, dev["candidates"], gold, missing)
                record = {"parameters": None}
                if not dev_only:
                    test_scores[method["id"]] = signals["test"]["ce"]
            elif method["type"] in ("s5_plus_ce", "three_way"):
                parameters = grid(method)
                scored = [grid_scores(method, p, dev) for p in parameters]
                ranks_by = [ordered_ranks(s, dev["candidates"], gold, missing)[0] for s in scored]
                ranks, chosen = cross_select(ranks_by, fold_of)
                scores = np.empty_like(dev["ce"])
                for fold, index in enumerate(chosen):
                    scores[fold_of == fold] = scored[index][fold_of == fold]
                full = best_parameter(ranks_by)
                record = {"cross_selected_by_fold": [parameters[i] for i in chosen], "test_parameter": parameters[full],
                          "in_sample_grid": [{"parameter": p, "hits_at_10": int((r <= 10).sum())} for p, r in zip(parameters, ranks_by)]}
                if not dev_only:
                    test_scores[method["id"]] = grid_scores(method, parameters[full], signals["test"])
            elif method["type"] == "stacked_union":
                k = method["extra_columns"]
                if "union" not in dev or not 0 < k <= dev["union"]["candidates"].shape[1]:
                    raise ValueError("A union stack needs inputs.extra_candidates with at least extra_columns candidates")
                u = union_signals(dev, k)
                width = u["candidates"].shape[1]
                scores, models, folds = cross_fit(method, union_features(u["ce"], u["rr"], u["dense"], u["s5_position"]), labels_for(u["candidates"], gold), STACK_FEATURES)
                ranks, _ = ordered_ranks(scores, u["candidates"], gold, width + 1)
                method_candidates[method["id"]] = {"dev": u["candidates"]}
                if not dev_only:
                    t = union_signals(signals["test"], k)
                    test_features = union_features(t["ce"], t["rr"], t["dense"], t["s5_position"])
                    test_scores[method["id"]] = np.mean([predict(m, test_features) for m in models], axis=0)
                    method_candidates[method["id"]]["test"] = t["candidates"]
                record = {"folds": folds, "features": list(STACK_FEATURES), "extra_columns": k,
                          "dev_gold_in_candidates": int((u["candidates"] == gold[:, None]).any(axis=1).sum())}
            else:
                if method["type"] not in ("stacked_lambdamart", "stacked_multi"):
                    raise ValueError(f"Unknown method type {method['type']}")
                extra_ids = list(method.get("extra", [])) if method["type"] == "stacked_multi" else []
                if method["type"] == "stacked_multi" and not extra_ids:
                    raise ValueError("A multi-cross-encoder stack needs at least one extra score set")
                names = stack_names(extra_ids)
                features = stack_features(dev["ce"], dev["rr"], dev["dense"], [dev["extra"][e] for e in extra_ids])
                scores, models, folds = cross_fit(method, features, labels_for(dev["candidates"], gold), names)
                ranks, _ = ordered_ranks(scores, dev["candidates"], gold, missing)
                if not dev_only:
                    test_features = stack_features(signals["test"]["ce"], signals["test"]["rr"], signals["test"]["dense"], [signals["test"]["extra"][e] for e in extra_ids])
                    test_scores[method["id"]] = np.mean([predict(m, test_features) for m in models], axis=0)
                record = {"folds": folds, "features": list(names)}
            oof_ranks[method["id"]], oof_scores[method["id"]] = ranks, scores
            results[method["id"]] = {"type": method["type"], "dev_out_of_fold": rank_summary(ranks, width), "seconds": round(time.perf_counter() - begin, 1), **record}
            print(f"{method['id']}: DEV hits@10 {results[method['id']]['dev_out_of_fold']['hits_at_10']}", flush=True)

        order = [m["id"] for m in plan["methods"]]
        anchor = order[0]
        eligible = [m for m in order if plan["methods"][order.index(m)]["type"] not in ("anchor", "ce_only")]
        eligible.sort(key=lambda m: (-results[m]["dev_out_of_fold"]["hits_at_10"], -results[m]["dev_out_of_fold"]["mrr_at_10"], order.index(m)))
        dev_best = eligible[0]
        resamples, seed = plan["bootstrap"]["resamples"], plan["bootstrap"]["seed"]
        comparisons = {f"{m}_vs_{anchor}": paired_bootstrap(oof_ranks[m] <= 10, oof_ranks[anchor] <= 10, resamples, seed) for m in order if m != anchor}
        references = plan["bootstrap"].get("references", [])
        for reference in references:
            comparisons.update({f"{m}_vs_{reference}": paired_bootstrap(oof_ranks[m] <= 10, oof_ranks[reference] <= 10, resamples, seed) for m in order if m not in (anchor, reference)})
        selected = select_candidate(plan, eligible, dev_best, comparisons)
        with np.load(fusion_run / "dev_ranks.npz", allow_pickle=False) as s5_ranks:
            if list(s5_ranks["query_ids"]) != query_ids["dev"] or not np.array_equal(s5_ranks["fold_of"], fold_of):
                raise ValueError("S5 out-of-fold reference uses different query IDs or folds")
            s5_oof = s5_ranks["F2_zlinear"]
        comparisons["selected_vs_s5_out_of_fold"] = paired_bootstrap(oof_ranks[selected] <= 10, s5_oof <= 10, resamples, seed)
        adopt = results[selected]["dev_out_of_fold"]["hits_at_10"] > int((s5_oof <= 10).sum()) and comparisons["selected_vs_s5_out_of_fold"]["ci95"][0] > 0
        write_json(output / "dev_evaluation.json", {
            "role": "out-of-fold DEV; " + plan["limits"], "dev_best": dev_best, "selected": selected, "adopt_over_s5_dense": bool(adopt), "methods": results, "paired_bootstrap": comparisons,
            "references": {"s5_dense_out_of_fold_hits_at_10": int((s5_oof <= 10).sum()), "candidate_recall_at_depth": float((oof_ranks[anchor] <= depth).mean())},
            "rescued_vs_anchor": {m: {"gained": int(((oof_ranks[m] <= 10) & (oof_ranks[anchor] > 10)).sum()), "lost": int(((oof_ranks[m] > 10) & (oof_ranks[anchor] <= 10)).sum())} for m in order if m != anchor},
            **({"rescued_vs_references": {reference: {m: {"gained": int(((oof_ranks[m] <= 10) & (oof_ranks[reference] > 10)).sum()), "lost": int(((oof_ranks[m] > 10) & (oof_ranks[reference] <= 10)).sum())}
                                                      for m in order if m not in (anchor, reference)} for reference in references}} if references else {}),
        })
        np.savez(output / "dev_ranks.npz", query_ids=np.asarray(query_ids["dev"]), fold_of=fold_of, **oof_ranks)
        for key, scores in (("validation", oof_scores[selected]),) + (() if dev_only else (("test", test_scores[selected]),)):
            split = "dev" if key == "validation" else "test"
            candidates = method_candidates.get(selected, {}).get(split, signals[split]["candidates"])
            ordered = np.take_along_axis(candidates, np.lexsort((np.broadcast_to(np.arange(candidates.shape[1]), scores.shape), -scores), axis=1), axis=1)
            write_predictions(output / f"{key}_predictions.csv", query_ids["dev" if key == "validation" else "test"], [[item_ids[i] for i in row[:10]] for row in ordered], item_ids)
        _, _, rows = read_predictions(output / "validation_predictions.csv")
        csv_metrics = evaluate_retrieval(rows, [row["item_id"] for row in validation])
        if csv_metrics["hits_at_10"] != results[selected]["dev_out_of_fold"]["hits_at_10"]:
            raise ValueError("Validation CSV does not reproduce the out-of-fold result")
        test_check = None if dev_only else validate_prediction_file(output / "test_predictions.csv", query_ids["test"], item_ids)
        summary = {"state": "complete", "stage": plan["stage"], "dev_best": dev_best, "selected": selected, "adopt_over_s5_dense": bool(adopt), "selected_test_parameter": results[selected].get("test_parameter"),
                   "dev_anchor": results[anchor]["dev_out_of_fold"], "dev_selected_out_of_fold": results[selected]["dev_out_of_fold"],
                   "selected_vs_s5_out_of_fold": comparisons["selected_vs_s5_out_of_fold"], "validation_csv_metrics": csv_metrics, "test_csv_check": test_check,
                   "artifact_sha256": {n: sha256_file(output / n) for n in ("validation_predictions.csv", "test_predictions.csv", "dev_ranks.npz") if (output / n).exists()}, "dev_only": dev_only,
                   "elapsed_seconds": round(time.perf_counter() - started, 1), "kaggle_submitted": False, "runtime_llm_api_calls": 0}
        write_json(output / "summary.json", summary)
        write_json(output / "status.json", {"state": "complete"})
        print(f"Selected {selected}: DEV hits@10 {results[selected]['dev_out_of_fold']['hits_at_10']} (S5-dense out-of-fold {int((s5_oof <= 10).sum())}); adopt={adopt}", flush=True)
    except Exception as error:
        write_json(output / "status.json", {"state": "failed", "error_type": type(error).__name__})
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    for name in ("--data-dir", "--baseline", "--plan", "--output"):
        parser.add_argument(name, required=True)
    token_source = parser.add_mutually_exclusive_group(required=True)
    token_source.add_argument("--tokens", help="Verify the original token cache and use its row order")
    token_source.add_argument("--token-manifest", help="Use the token row manifest for score replay, without the token arrays")
    parser.add_argument("--dev-only", action="store_true", help="Compare on DEV only, before the test scores exist; writes no test CSV")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
