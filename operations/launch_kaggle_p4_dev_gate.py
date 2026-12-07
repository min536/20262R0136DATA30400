"""Package and (optionally) push the private Kaggle T4x2 P4 DEV-only session (Gate ① -> Gate ②).

Reuses the existing private P3-B dataset (min536/reviewmatch-p3b-deberta-probe-20261203-data, 898 MB)
and uploads a tiny (~4.8 MB) private dataset containing DEV extra-50 candidates + DEV window-2 tokens/top-30.
Strictly DEV-only: NEVER scores Test, NEVER submits to leaderboard.
"""

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time

import numpy as np

KAGGLE = ["uvx", "--python", "3.11", "--from", "kaggle==2.2.5", "--with", "six", "kaggle"]


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--p3b-receipt", type=Path, default=Path("dist/kaggle_p3b_test_s1_20261203/receipt.json"))
    parser.add_argument("--extra-dir", type=Path, default=Path("runs/p3c_extra_diag_20261202"))
    parser.add_argument("--w2-dir", type=Path, default=Path("prepared/tokens_deberta_v3_large_20261201/balanced256_w2"))
    parser.add_argument("--ce-dir", type=Path, default=Path("prepared/ce_deberta_20261201_d150"))
    parser.add_argument("--ref-scores-npz", type=Path, default=Path("runs/eval_p3b_k100_plus_a2_20261204/scores.npz"))
    parser.add_argument("--owner", default="min536")
    parser.add_argument("--slug", default="reviewmatch-p4-dev-gates-20261204")
    parser.add_argument("--dist", type=Path, required=True)
    parser.add_argument("--max-seconds", type=int, default=12420, help="Session cap = (Q - 0.5h) * 3600 (default 3.45h for Q=3.95h)")
    parser.add_argument("--reserve-seconds", type=int, default=600)
    parser.add_argument("--run-stage2", action="store_true", default=True)
    parser.add_argument("--no-stage2", dest="run_stage2", action="store_false")
    parser.add_argument("--push", action="store_true")
    args = parser.parse_args()

    p3b_receipt = json.loads(args.p3b_receipt.read_text(encoding="utf-8"))
    p3b_ds_slug = p3b_receipt["dataset"]
    p3b_sess = p3b_receipt["session"]
    sep_id = int(p3b_sess["sep_id"])

    # Load and strictly validate all DEV gate inputs
    dev_q_rows = np.load(args.ce_dir / "dev_query_rows.npy", allow_pickle=False)
    dev_c_150 = np.load(args.ce_dir / "dev_candidate_rows.npy", allow_pickle=False)
    dev_extra50 = np.load(args.extra_dir / "dev_extra50_rows.npy", allow_pickle=False)
    if dev_q_rows.shape != (4000,) or dev_c_150.shape != (4000, 150) or dev_extra50.shape != (4000, 50):
        raise ValueError("Unexpected DEV array shapes")
    dev_c_200 = np.concatenate([dev_c_150, dev_extra50], axis=1)
    if (np.diff(np.sort(dev_c_200, axis=1), axis=1) <= 0).any():
        raise ValueError("Duplicate catalog ID inside dev_c_200")

    # Slice DEV-only window-2 queries from verified DeBERTa supplement cache
    w2_supp = json.loads((args.w2_dir / "supplement.json").read_text(encoding="utf-8"))
    if not w2_supp.get("window1_reproduced"):
        raise ValueError("window-2 supplement did not confirm window1_reproduced=True")
    empty_len = int(w2_supp["empty_length"])
    all_w2_q = np.load(args.w2_dir / "queries.npy", mmap_mode="r", allow_pickle=False)
    all_w2_l = np.load(args.w2_dir / "queries_lengths.npy", allow_pickle=False)
    dev_w2_queries = np.asarray(all_w2_q[dev_q_rows], dtype=np.int32)
    dev_w2_lengths = np.asarray(all_w2_l[dev_q_rows], dtype=np.int32)
    active_idx = np.flatnonzero(dev_w2_lengths > empty_len).astype(np.int32)

    # Verify every active DEV w2 row ends with DeBERTa [SEP]
    rows_chk = np.arange(len(active_idx))
    if not (dev_w2_queries[active_idx, dev_w2_lengths[active_idx] - 1] == sep_id).all():
        raise ValueError("Active DEV w2 queries do not all end with sep_id!")

    # Extract exact top-30 from ref 59331000 pre-CSLS OOF dev_scores
    ref = np.load(args.ref_scores_npz, allow_pickle=False)
    ref_dev_scores = ref["dev_scores"]
    if ref_dev_scores.shape != (4000, 200) or not np.isfinite(ref_dev_scores).all():
        raise ValueError("Invalid ref dev_scores")
    top30_cols = np.argsort(-ref_dev_scores, axis=1, kind="stable")[:, :30].astype(np.int32)
    top30_cands = np.take_along_axis(dev_c_200, top30_cols, axis=1).astype(np.int32)

    ds_dir = args.dist / "dataset"
    k_dir = args.dist / "kernel"
    ds_dir.mkdir(parents=True, exist_ok=False)
    k_dir.mkdir(parents=True, exist_ok=False)

    shutil.copyfile(args.extra_dir / "dev_extra50_rows.npy", ds_dir / "dev_extra50_rows.npy")
    np.save(ds_dir / "dev_w2_queries.npy", dev_w2_queries, allow_pickle=False)
    np.save(ds_dir / "dev_w2_lengths.npy", dev_w2_lengths, allow_pickle=False)
    np.save(ds_dir / "dev_w2_active_idx.npy", active_idx, allow_pickle=False)
    np.save(ds_dir / "dev_w2_top30_cols.npy", top30_cols, allow_pickle=False)
    np.save(ds_dir / "dev_w2_top30_cands.npy", top30_cands, allow_pickle=False)

    gate_files = [
        "dev_extra50_rows.npy",
        "dev_w2_queries.npy",
        "dev_w2_lengths.npy",
        "dev_w2_active_idx.npy",
        "dev_w2_top30_cols.npy",
        "dev_w2_top30_cands.npy",
    ]
    gate_file_shas = {name: sha(ds_dir / name) for name in gate_files}
    gate_manifest = {
        "kind": "p4_dev_gates_inputs",
        "private": True,
        "dev_queries": 4000,
        "p1_extra50_pairs": 4000 * 50,
        "p2_w2_active_queries": int(len(active_idx)),
        "p2_w2_pairs": int(len(active_idx)) * 30,
        "p2_empty_length": empty_len,
        "w2_base_cache_identity": w2_supp["base_cache_identity"],
        "ref_scores_npz_sha256": sha(args.ref_scores_npz),
        "files": gate_file_shas,
    }
    write_json(ds_dir / "p4_dev_manifest.json", gate_manifest)
    gate_manifest_sha = sha(ds_dir / "p4_dev_manifest.json")

    gate_ds_slug = f"{args.owner}/{args.slug}-data"
    write_json(ds_dir / "dataset-metadata.json", {
        "title": f"{args.slug}-data",
        "id": gate_ds_slug,
        "licenses": [{"name": "other"}],
    })

    session = {
        "name": args.slug,
        "seed": int(p3b_sess["seed"]),
        "dropout": float(p3b_sess["dropout"]),
        "expected_step": int(p3b_sess["expected_step"]),
        "sep_id": sep_id,
        "pad_id": int(p3b_sess["pad_id"]),
        "layout": p3b_sess["layout"],
        "deterministic": False,
        "dev_probe_file": p3b_sess["dev_probe_file"],
        "probe_queries": int(p3b_sess["probe_queries"]),
        "probe_cols": int(p3b_sess["probe_cols"]),
        "probe_batch": int(p3b_sess["probe_batch"]),
        "probe_ranges": p3b_sess["probe_ranges"],
        "max_vram_gib": float(p3b_sess["max_vram_gib"]),
        "scoring": p3b_sess["scoring"],
        "p1_parts": [[0, 25], [25, 50]],
        "p2_parts": [[0, 15], [15, 30]],
        "run_stage2": bool(args.run_stage2),
        "max_seconds": int(args.max_seconds),
        "reserve_seconds": int(args.reserve_seconds),
        "min_stage2_seconds": 900,
        "weights_sha256": p3b_sess["weights_sha256"],
        "deploy_zip_sha256": p3b_sess["deploy_zip_sha256"],
        "p3b_dataset_manifest_sha256": p3b_sess["dataset_manifest_sha256"],
        "gate_manifest_sha256": gate_manifest_sha,
        "gate_file_shas": gate_file_shas,
    }

    template = Path("operations/kaggle_p4_dev_gate_session.py").read_text(encoding="utf-8")
    if template.count("\nSESSION = {}\n") != 1:
        raise ValueError("Template marker missing")
    filled = template.replace("\nSESSION = {}\n", f"\nSESSION = json.loads({repr(json.dumps(session))})\n")
    compile(filled, "kaggle_p4_dev_gate_session.py", "exec")
    (k_dir / "kaggle_p4_dev_gate_session.py").write_text(filled, encoding="utf-8")

    k_slug = f"{args.owner}/{args.slug}"
    write_json(k_dir / "kernel-metadata.json", {
        "id": k_slug,
        "title": args.slug,
        "code_file": "kaggle_p4_dev_gate_session.py",
        "language": "python",
        "kernel_type": "script",
        "is_private": True,
        "enable_gpu": True,
        "enable_tpu": False,
        "enable_internet": True,
        "dataset_sources": [p3b_ds_slug, gate_ds_slug],
        "competition_sources": [],
        "kernel_sources": [],
        "model_sources": [],
    })
    write_json(args.dist / "receipt.json", {
        "p3b_dataset": p3b_ds_slug,
        "gate_dataset": gate_ds_slug,
        "kernel": k_slug,
        "gate_manifest": gate_manifest,
        "session": session,
    })
    print(json.dumps({
        "packaged": True,
        "p3b_dataset": p3b_ds_slug,
        "gate_dataset": gate_ds_slug,
        "kernel": k_slug,
        "p1_pairs": 200000,
        "p2_active_queries": int(len(active_idx)),
        "p2_pairs": int(len(active_idx)) * 30,
        "max_seconds": args.max_seconds,
    }, indent=2))

    if args.push:
        print("Uploading tiny private Kaggle P4 DEV gate dataset (~4.8 MB)...", flush=True)
        subprocess.run(KAGGLE + ["datasets", "create", "-p", str(ds_dir), "--dir-mode", "zip"], check=True)
        print("Waiting for Kaggle dataset status == ready (up to 300s)...", flush=True)
        deadline = time.time() + 300
        ready = False
        while time.time() < deadline:
            res = subprocess.run(KAGGLE + ["datasets", "status", gate_ds_slug], capture_output=True, text=True)
            status_txt = (res.stdout + " " + res.stderr).strip()
            print(f"  dataset status: {status_txt}", flush=True)
            if res.returncode == 0 and "ready" in status_txt.lower():
                ready = True
                break
            time.sleep(10)
        if not ready:
            raise TimeoutError(f"Kaggle dataset {gate_ds_slug} did not become ready within 300s")
        print("Pushing private Kaggle T4x2 P4 DEV gate kernel (① -> ②)...", flush=True)
        subprocess.run(KAGGLE + ["kernels", "push", "-p", str(k_dir), "--accelerator", "NvidiaTeslaT4"], check=True)
        print(f"Kernel pushed: {k_slug}", flush=True)


if __name__ == "__main__":
    main()
