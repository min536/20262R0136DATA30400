"""Pre-registered CPU diagnostic for API enrichment candidate pull-in (docs/P4_DIRECTION_CLAUDE_20261204.md §29–§30).

Uses EXACTLY ONE pre-registered 5-field BM25F setting (experiments/api_pullin_bm25f_config.json):
  - Mirror of Stage 1 v3 winning BM25F (field normalization, k1=9.0, b=1.0, binary query,
    title=5.0, store=3.0, features=0.5, description=0.25) + enrichment=2.0.
  - Extracts top-20 catalog items NOT in the existing 200-candidate DEV pool (dev_c).
  - Counts how many of the 167 missing DEV golds enter these 20 new slots (proceed gate: >= 20).
  - Also records bottom-20 ref 59331000 slot gold loss for exact net ceiling visibility.
  - Self-check mode (--self-check) verifies:
      (1) Empty enrichment reproduces runs/stage1_lexical_v3_20261104/candidates_top200_validation.npy BIT-FOR-BIT!
      (2) Synthetic enrichment on missing golds pulls them cleanly into the new top-20 slots.
"""

import argparse
from collections import Counter
import gc
from pathlib import Path
import sys
import time

import numpy as np
from scipy import sparse

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "operations"))
sys.path.insert(0, str(ROOT / "src"))

import api_enrichment as api  # noqa: E402
from build_p3_final_submission import build_base8_200  # noqa: E402
from eval_p4_ranker_precheck import A2_EXTRA_DIR, REF_59331000_NPZ  # noqa: E402
from reviewmatch.artifacts import read_json, write_json  # noqa: E402
from reviewmatch.data import sha256_file  # noqa: E402
from reviewmatch.field_bm25 import _matrix, query_matrix  # noqa: E402
from reviewmatch.text import combine_reviews, tokenize  # noqa: E402
import u50_feature_eval as evaluation  # noqa: E402
import u50_score_upgrade as base  # noqa: E402


FIELDS_5 = ("title", "store", "features", "description", "enrichment")


def build_bm25f_5field_weights(catalog, enrich_by_id, setting):
    """Exact field_bm25.FieldCounts.weights() math extended to 5 fields (4 catalog + enrichment)."""
    field_weights = setting["field_weights"]
    k1, b = float(setting["k1"]), float(setting["b"])
    assert setting["normalization"] == "field", "Pre-registered setting uses per-field normalization"
    n_docs = len(catalog)
    item_ids = [item["item_id"] for item in catalog]
    order = np.argsort(np.asarray(item_ids), kind="stable")
    tie_rank = np.empty(len(order), dtype=np.int64)
    tie_rank[order] = np.arange(len(order))

    vocabulary = {}
    triplets = {f: ([], [], []) for f in FIELDS_5}
    lengths = {f: np.zeros(n_docs, dtype=np.float64) for f in FIELDS_5}
    for row, item in enumerate(catalog):
        for f in FIELDS_5:
            if f == "enrichment":
                value = enrich_by_id.get(item["item_id"], "")
            else:
                value = item.get(f) or ""
            counts = Counter(tokenize(value))
            lengths[f][row] = sum(counts.values())
            r_list, c_list, v_list = triplets[f]
            for term, cnt in counts.items():
                r_list.append(row)
                c_list.append(vocabulary.setdefault(term, len(vocabulary)))
                v_list.append(cnt)

    shape = (n_docs, len(vocabulary))
    pseudo = sparse.csr_matrix(shape, dtype=np.float64)
    for f in FIELDS_5:
        w = float(field_weights[f])
        if w <= 0.0:
            continue
        f_mat = _matrix(*triplets[f], shape)
        f_len = lengths[f]
        present = f_len > 0
        if not present.any():
            continue
        # Preserve exact field_bm25.py mean over all docs for the 4 catalog fields;
        # for enrichment, normalize over non-empty enriched products so partial/missing records do not distort scale.
        avg = float(f_len[present].mean()) if f == "enrichment" else (float(f_len.mean()) or 1.0)
        normalizer = 1.0 - b + b * f_len / avg
        scale = np.zeros(n_docs, dtype=np.float64)
        scale[present] = w / normalizer[present]
        pseudo = pseudo + sparse.diags(scale) @ f_mat

    pseudo = pseudo.tocsr()
    pseudo.sum_duplicates()
    pseudo.eliminate_zeros()
    pseudo.sort_indices()
    df = np.bincount(pseudo.indices, minlength=len(vocabulary))
    idf = np.log1p((n_docs - df + 0.5) / (df + 0.5))
    denom = np.full(n_docs, k1, dtype=np.float64)
    row_denom = np.repeat(denom, np.diff(pseudo.indptr))
    pseudo.data = idf[pseudo.indices] * pseudo.data * (k1 + 1.0) / (pseudo.data + row_denom)
    return pseudo.transpose().tocsr(), vocabulary, tie_rank


def top_k_excluding(queries_mat, weights, tie_rank, existing_200, top_k=20, batch_size=512):
    """For each query, return top-K catalog positions NOT in existing_200[q], using exact tie_rank tie-breaking."""
    n_q = queries_mat.shape[0]
    n_items = len(tie_rank)
    out = np.empty((n_q, top_k), dtype=np.int32)
    for start in range(0, n_q, batch_size):
        end = min(n_q, start + batch_size)
        scores = (queries_mat[start:end] @ weights).toarray()
        for off in range(end - start):
            q = start + off
            row_scores = scores[off].copy()
            row_scores[existing_200[q]] = -np.inf
            threshold = np.partition(row_scores, n_items - top_k)[n_items - top_k]
            above = np.flatnonzero(row_scores > threshold)
            tied = np.flatnonzero(row_scores == threshold)
            tied = tied[np.argsort(tie_rank[tied], kind="stable")[: top_k - len(above)]]
            selected = np.concatenate((above, tied))
            out[q] = selected[np.lexsort((tie_rank[selected], -row_scores[selected]))]
    return out


def top_k_raw(queries_mat, weights, tie_rank, top_k=200, batch_size=512):
    """Standard top-K without exclusion (used to verify empty enrichment == Stage 1 v3 bit-for-bit)."""
    n_q = queries_mat.shape[0]
    n_items = len(tie_rank)
    out = np.empty((n_q, top_k), dtype=np.int32)
    for start in range(0, n_q, batch_size):
        end = min(n_q, start + batch_size)
        scores = (queries_mat[start:end] @ weights).toarray()
        for off in range(end - start):
            row_scores = scores[off]
            threshold = np.partition(row_scores, n_items - top_k)[n_items - top_k]
            above = np.flatnonzero(row_scores > threshold)
            tied = np.flatnonzero(row_scores == threshold)
            tied = tied[np.argsort(tie_rank[tied], kind="stable")[: top_k - len(above)]]
            selected = np.concatenate((above, tied))
            out[start + off] = selected[np.lexsort((tie_rank[selected], -row_scores[selected]))]
    return out


def load_dev_context():
    context = evaluation.load_u50("../project_release", "runs/bm25_baseline_20261028", "experiments/u50_feature_eval.json")
    dataset = context["dataset"]
    dev = context["dev"]
    gold = context["gold"].astype(np.int64)
    bound = base.bind_inputs(context["plan"], dataset)
    bound["plan_screen"] = context["plan"]["screen"]
    dev_signals = base.load_split(bound, "dev", dev)
    dev_extra50 = np.load(A2_EXTRA_DIR / "dev_extra50_rows.npy", allow_pickle=False)
    dev_c, _ = build_base8_200(dev_signals, bound, "dev", dev_extra50)
    del dev_signals, bound
    gc.collect()
    return dataset, dev, gold, dev_c


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, default=Path("experiments/api_pullin_bm25f_config.json"))
    parser.add_argument("--items", type=Path, help="Collected items.jsonl from api_enrichment.py collect")
    parser.add_argument("--output", type=Path, help="Output directory for pull-in diagnostic summary & new20 .npy")
    parser.add_argument("--self-check", action="store_true", help="Verify bit-exact Stage 1 v3 identity (empty enrichment) + synthetic pull-in")
    args = parser.parse_args()

    cfg = read_json(args.config)
    setting = cfg["bm25f_setting"]
    top_k = int(cfg["pullin_protocol"]["new_candidates_per_query"])
    gate_min = int(cfg["pullin_protocol"]["proceed_gate_min_new_gold_hits"])

    t0 = time.time()
    dataset, dev, gold, dev_c = load_dev_context()
    in_existing_200 = (dev_c == gold[:, None]).any(axis=1)
    missing_mask = ~in_existing_200
    n_missing = int(missing_mask.sum())
    assert n_missing == int(cfg["pullin_protocol"]["dev_missing_gold_count_expected"]), f"Expected 167 missing DEV golds, got {n_missing}"

    if args.self_check:
        # 1. Empty enrichment must reproduce Stage 1 v3 validation top-200 BIT-FOR-BIT!
        weights_empty, vocab_empty, tie_rank = build_bm25f_5field_weights(dataset.catalog, {}, setting)
        qmat_empty = query_matrix(dev, vocab_empty, setting["query_mode"])
        rebuilt_200 = top_k_raw(qmat_empty, weights_empty, tie_rank, top_k=200)
        stage1_v3_val = np.load(ROOT / "runs/stage1_lexical_v3_20261104/candidates_top200_validation.npy", allow_pickle=False)
        assert np.array_equal(rebuilt_200, stage1_v3_val), "5-field BM25F with empty enrichment does NOT match Stage 1 v3 bit-for-bit!"

        # 2. Synthetic pull-in test on 5 missing DEV golds (assign 8 longest/distinctive review tokens as synthetic enrichment, 0 API calls)
        missing_q_idx = np.flatnonzero(missing_mask)[:5]
        synth_enrich = {}
        for q in missing_q_idx.tolist():
            g_id = dataset.catalog[int(gold[q])]["item_id"]
            rev_toks = sorted(set(tokenize(combine_reviews(dev[q]))), key=lambda t: (-len(t), t))[:8]
            synth_enrich[g_id] = " ".join(rev_toks)
        weights_s, vocab_s, tie_s = build_bm25f_5field_weights(dataset.catalog, synth_enrich, setting)
        qmat_s = query_matrix([dev[q] for q in missing_q_idx.tolist()], vocab_s, setting["query_mode"])
        new20_s = top_k_excluding(qmat_s, weights_s, tie_s, dev_c[missing_q_idx], top_k=top_k)
        pulled_hits = int((new20_s == gold[missing_q_idx, None]).any(axis=1).sum())
        assert pulled_hits >= 3, f"Synthetic pull-in test pulled only {pulled_hits}/5 golds"
        print(
            f"SELF-CHECK PASS ({time.time() - t0:.1f}s):\n"
            f"  Empty enrichment reproduces Stage 1 v3 candidates_top200_validation.npy (4000x200) BIT-FOR-BIT!\n"
            f"  Missing DEV golds outside existing 200: {n_missing} (expected 167)\n"
            f"  Synthetic 5-query pull-in check: {pulled_hits}/5 pulled into new top-20 slots",
            flush=True,
        )
        return

    if args.items is None or args.output is None:
        parser.error("--items and --output are required unless --self-check is passed")

    items = api.read_jsonl(args.items)
    enrich_by_id = {row["item_id"]: " ".join(row["terms"]) for row in items if row.get("terms")}
    weights, vocab, tie_rank = build_bm25f_5field_weights(dataset.catalog, enrich_by_id, setting)
    qmat = query_matrix(dev, vocab, setting["query_mode"])
    new20 = top_k_excluding(qmat, weights, tie_rank, dev_c, top_k=top_k)

    # Verify zero overlap with existing 200 and zero duplicates inside new20
    for q in range(len(dev)):
        assert len(set(new20[q].tolist())) == top_k
        assert len(set(new20[q].tolist()) & set(dev_c[q].tolist())) == 0

    gold_in_new20 = (new20 == gold[:, None]).any(axis=1)
    pulled_from_167 = int((gold_in_new20 & missing_mask).sum())
    proceed = bool(pulled_from_167 >= gate_min)

    # Compute exact ref 59331000 bottom-20 gold count for full visibility
    ref_npz = np.load(REF_59331000_NPZ, allow_pickle=False)
    ref_order = np.argsort(-ref_npz["dev_scores"].astype(np.float64), axis=1, kind="stable")
    bottom20_cols = ref_order[:, -top_k:]
    bottom20_cands = dev_c[np.arange(len(dev))[:, None], bottom20_cols]
    gold_in_bottom20 = int((bottom20_cands == gold[:, None]).any(axis=1).sum())

    # Breakdown by rank inside new20 (1..5, 1..10, 1..20)
    ranks_in_new20 = np.where(gold_in_new20, (new20 == gold[:, None]).argmax(axis=1) + 1, top_k + 1)
    args.output.mkdir(parents=True, exist_ok=True)
    new20_path = args.output / "dev_pullin_new20_rows.npy"
    np.save(new20_path, new20.astype(np.int32), allow_pickle=False)

    summary = {
        "api_calls_made_by_this_command": 0,
        "proceed_to_kaggle_scoring": proceed,
        "gate_rule": f"pulled_from_167 >= {gate_min} (else STOP, 0 GPU)",
        "config": str(args.config),
        "config_sha256": sha256_file(args.config),
        "items_jsonl": str(args.items),
        "items_jsonl_sha256": sha256_file(args.items),
        "script_sha256": sha256_file(__file__),
        "bm25f_setting": setting,
        "products_with_nonempty_terms": len(enrich_by_id),
        "dev_missing_gold_total": n_missing,
        "pulled_into_new20": pulled_from_167,
        "pulled_into_new5": int((ranks_in_new20 <= 5).sum()),
        "pulled_into_new10": int((ranks_in_new20 <= 10).sum()),
        "existing_gold_in_ref_bottom20": gold_in_bottom20,
        "net_pool_recall_200_change": pulled_from_167 - gold_in_bottom20,
        "dev_pullin_new20_sha256": sha256_file(new20_path),
        "elapsed_seconds": round(time.time() - t0, 1),
    }
    write_json(args.output / "summary.json", summary)
    print(
        f"=== API BM25F PULL-IN CHECK: {'PROCEED' if proceed else 'STOP_0_GPU'} ===\n"
        f"  Missing DEV golds pulled into new top-20: {pulled_from_167} / {n_missing} (gate >= {gate_min})\n"
        f"  Breakdown: top-5={summary['pulled_into_new5']}, top-10={summary['pulled_into_new10']}, top-20={pulled_from_167}\n"
        f"  Existing golds in ref bottom-20: {gold_in_bottom20} -> net pool@200 change: {summary['net_pool_recall_200_change']:+d}",
        flush=True,
    )


if __name__ == "__main__":
    main()
