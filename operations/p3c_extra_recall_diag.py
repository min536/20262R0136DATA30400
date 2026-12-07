"""Local Apple Silicon MPS (AWS $0) P3-C 50k Bi-Encoder extra-candidate recall diagnostic.

Loads the AWS-trained P3-C (12-layer RoBERTa-base) weights_only.pt locally, verifies MPS fp16 cosines against the
AWS bf16 dev_cosines.npy across all 600,000 DEV pairs, and measures how many of the 352 missing DEV gold products
(outside the frozen 150 U50/M3 candidates) are recovered by P3-C top-K extra candidates (+10..+200).
"""

import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch
from transformers import RobertaConfig, RobertaModel

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from reviewmatch.artifacts import write_json  # noqa: E402
from reviewmatch.neural import pooled  # noqa: E402


WEIGHTS = ROOT / "runs/aws_p3c_biencoder_20261202_retrieved/final_project/runs/aws_p3c_biencoder_20261201/checkpoint/weights_only.pt"
AWS_DEV_COS = ROOT / "runs/aws_p3c_biencoder_20261202_retrieved/final_project/runs/aws_p3c_biencoder_20261201/dev_cosines.npy"
TOKENS = ROOT / "prepared/tokens_roberta_large_20261201/balanced256"
CE_INPUTS = ROOT / "prepared/ce_roberta_20261201_d150"
OUT = ROOT / "runs/p3c_extra_diag_20261202"


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def load_p3c_model(device):
    ckpt = torch.load(WEIGHTS, map_location="cpu", weights_only=False)
    sd = {k.removeprefix("encoder."): v.float() for k, v in ckpt["model"].items() if k.startswith("encoder.")}
    cfg = RobertaConfig(
        vocab_size=50265, hidden_size=768, num_hidden_layers=12, num_attention_heads=12,
        intermediate_size=3072, max_position_embeddings=514, type_vocab_size=1,
        pad_token_id=1, bos_token_id=0, eos_token_id=2, layer_norm_eps=1e-5,
    )
    model = RobertaModel(cfg, add_pooling_layer=False)
    model.load_state_dict(sd, strict=True)
    if device.type == "mps":
        model = model.to(device).half().eval()
    else:
        model = model.to(device).eval()
    return model


def encode_sorted(model, arr, lengths, row_indices, device, batch_size=128, label="seq"):
    row_indices = np.asarray(row_indices, dtype=np.int64)
    lens = np.asarray(lengths[row_indices], dtype=np.int64)
    order = np.argsort(-lens, kind="stable")
    out = np.empty((len(row_indices), 768), dtype=np.float32)
    t0 = time.perf_counter()
    use_half = device.type == "mps"
    with torch.inference_mode():
        for start in range(0, len(order), batch_size):
            pos = order[start : start + batch_size]
            rows = row_indices[pos]
            ls = lens[pos]
            w = min(arr.shape[1], int(((int(ls.max()) + 7) // 8) * 8))
            ids = torch.tensor(np.asarray(arr[rows, :w]), dtype=torch.long, device=device)
            mask = (torch.arange(w, device=device)[None, :] < torch.tensor(ls, device=device)[:, None]).long()
            vecs = pooled(model, {"input_ids": ids, "attention_mask": mask})["mean"]
            out[pos] = vecs.cpu().numpy()
            done = min(len(order), start + batch_size)
            if done == len(order) or (start // batch_size) % 40 == 0:
                if use_half:
                    torch.mps.synchronize()
                elapsed = time.perf_counter() - t0
                print(f"[{label}] {done}/{len(order)} ({done/elapsed:.1f} seq/s, elapsed {elapsed:.1f}s)", flush=True)
    return out


def top_extra(q_vecs, cat_vecs, existing_cands, k_max=200, batch_size=256):
    """Per query, return top k_max catalog positions NOT in existing_cands (sorted by descending cosine, ties by lower index)."""
    n_q = len(q_vecs)
    extra_rows = np.empty((n_q, k_max), dtype=np.int32)
    extra_cos = np.empty((n_q, k_max), dtype=np.float32)
    cat_t = cat_vecs.T  # (768, 50000)
    for start in range(0, n_q, batch_size):
        stop = min(n_q, start + batch_size)
        scores = q_vecs[start:stop] @ cat_t  # (B, 50000)
        # Mask existing 150 candidates with -inf
        for i, row_idx in enumerate(range(start, stop)):
            scores[i, existing_cands[row_idx]] = -1e9
        # Partial top-k then exact descending sort
        part = np.argpartition(-scores, kth=k_max, axis=1)[:, :k_max]
        part_s = np.take_along_axis(scores, part, axis=1)
        ord_idx = np.lexsort((part, -part_s), axis=1)
        extra_rows[start:stop] = np.take_along_axis(part, ord_idx, axis=1)
        extra_cos[start:stop] = np.take_along_axis(part_s, ord_idx, axis=1)
    return extra_rows, extra_cos


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--include-test", action="store_true")
    args = parser.parse_args()

    started = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"Using device: {device}", flush=True)

    cat_tok = np.load(TOKENS / "catalog.npy", mmap_mode="r", allow_pickle=False)
    cat_len = np.load(TOKENS / "catalog_lengths.npy", mmap_mode="r", allow_pickle=False)
    q_tok = np.load(TOKENS / "queries.npy", mmap_mode="r", allow_pickle=False)
    q_len = np.load(TOKENS / "queries_lengths.npy", mmap_mode="r", allow_pickle=False)
    dev_q = np.load(CE_INPUTS / "dev_query_rows.npy", allow_pickle=False)
    dev_c = np.load(CE_INPUTS / "dev_candidate_rows.npy", allow_pickle=False)
    dev_gold = np.load(CE_INPUTS / "dev_gold_rows.npy", allow_pickle=False)

    model = load_p3c_model(device)

    cat_path = OUT / "catalog_mean.npy"
    if cat_path.exists():
        cat_vecs = np.load(cat_path, allow_pickle=False)
        print(f"Loaded cached {cat_path}: {cat_vecs.shape}", flush=True)
    else:
        cat_vecs = encode_sorted(model, cat_tok, cat_len, np.arange(len(cat_tok)), device, args.batch_size, "catalog50k")
        np.save(cat_path, cat_vecs, allow_pickle=False)

    dev_path = OUT / "dev_mean.npy"
    if dev_path.exists():
        dev_vecs = np.load(dev_path, allow_pickle=False)
        print(f"Loaded cached {dev_path}: {dev_vecs.shape}", flush=True)
    else:
        dev_vecs = encode_sorted(model, q_tok, q_len, dev_q, device, args.batch_size, "dev4k")
        np.save(dev_path, dev_vecs, allow_pickle=False)

    # 1. Cross-precision verification against AWS bf16 dev_cosines.npy
    local_dev_cos = np.empty((len(dev_q), dev_c.shape[1]), dtype=np.float32)
    for s in range(0, len(dev_q), 512):
        sl = slice(s, min(len(dev_q), s + 512))
        local_dev_cos[sl] = np.einsum("qd,qkd->qk", dev_vecs[sl], cat_vecs[dev_c[sl]])
    aws_dev_cos = np.load(AWS_DEV_COS, allow_pickle=False)
    diff = np.abs(local_dev_cos - aws_dev_cos)
    pearson_r = float(np.corrcoef(local_dev_cos.ravel(), aws_dev_cos.ravel())[0, 1])
    print(f"VERIFICATION vs AWS bf16 (600k pairs): pearson_r={pearson_r:.6f}, max_err={diff.max():.5f}, mean_err={diff.mean():.5f}", flush=True)
    assert pearson_r > 0.9995, f"Precision mismatch: r={pearson_r}"

    # 2. Check full-50k R@10 reproduction + exact missing-352 recovery curve
    in_pool = (dev_c == dev_gold[:, None]).any(axis=1)
    n_in_pool = int(in_pool.sum())
    n_missing = int((~in_pool).sum())
    assert n_in_pool == 3648 and n_missing == 352, (n_in_pool, n_missing)

    # Full-50k R@10 check
    full_hits10 = 0
    cat_t = cat_vecs.T
    for s in range(0, len(dev_q), 256):
        stop = min(len(dev_q), s + 256)
        sc = dev_vecs[s:stop] @ cat_t
        top10 = np.argpartition(-sc, kth=10, axis=1)[:, :10]
        full_hits10 += int((top10 == dev_gold[s:stop, None]).any(axis=1).sum())

    extra_rows, extra_cos = top_extra(dev_vecs, cat_vecs, dev_c, k_max=200)
    np.save(OUT / "dev_extra50_rows.npy", extra_rows[:, :50], allow_pickle=False)
    np.save(OUT / "dev_extra50_cosines.npy", extra_cos[:, :50], allow_pickle=False)

    missing_mask = ~in_pool
    missing_golds = dev_gold[missing_mask]
    missing_extra = extra_rows[missing_mask]

    recovery = {}
    for k in (10, 20, 30, 40, 50, 75, 100, 150, 200):
        rec = int((missing_extra[:, :k] == missing_golds[:, None]).any(axis=1).sum())
        new_ceil = n_in_pool + rec
        recovery[f"plus_{k}"] = {
            "recovered_of_352": rec,
            "recovery_rate_of_352": round(rec / n_missing, 4),
            "new_ceiling_hits": new_ceil,
            "new_ceiling_pct": round(100.0 * new_ceil / len(dev_gold), 3),
            "ceiling_gain_pct": round(100.0 * rec / len(dev_gold), 3),
        }

    # Also check how many recovered items rank in P3-C's own top-10 among all 50k!
    summary = {
        "device": str(device),
        "weights_sha256": sha(WEIGHTS),
        "aws_verification_600k": {
            "pearson_r": round(pearson_r, 6),
            "max_abs_error": round(float(diff.max()), 5),
            "mean_abs_error": round(float(diff.mean()), 5),
        },
        "dev_full50k_hits_at_10_local": full_hits10,
        "dev_full50k_hits_at_10_aws": 2217,
        "base_pool_150_ceiling": n_in_pool,
        "base_missing_golds": n_missing,
        "extra_candidate_recovery": recovery,
        "pass_gate_plus50_ge_100": bool(recovery["plus_50"]["recovered_of_352"] >= 100),
        "elapsed_seconds": round(time.time() - started, 1),
    }

    if args.include_test:
        test_q = np.load(CE_INPUTS / "test_query_rows.npy", allow_pickle=False)
        test_c = np.load(CE_INPUTS / "test_candidate_rows.npy", allow_pickle=False)
        test_path = OUT / "test_mean.npy"
        if test_path.exists():
            test_vecs = np.load(test_path, allow_pickle=False)
        else:
            test_vecs = encode_sorted(model, q_tok, q_len, test_q, device, args.batch_size, "test19k")
            np.save(test_path, test_vecs, allow_pickle=False)
        t_extra_rows, t_extra_cos = top_extra(test_vecs, cat_vecs, test_c, k_max=50)
        np.save(OUT / "test_extra50_rows.npy", t_extra_rows, allow_pickle=False)
        np.save(OUT / "test_extra50_cosines.npy", t_extra_cos, allow_pickle=False)
        summary["test_extra50_rows_sha256"] = sha(OUT / "test_extra50_rows.npy")
        summary["test_extra50_cosines_sha256"] = sha(OUT / "test_extra50_cosines.npy")

    write_json(OUT / "summary.json", summary)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
