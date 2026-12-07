"""Prepare Method B packages for P4 Gate ② Test (P3-B window-2 top-30):
  1) Kaggle T4x2 package (cols 0..15: GPU 0 [0,8) + GPU 1 [8,15)) -> dist/kaggle_p4_w2_test_cols0_15_20261204/
  2) Colab T4 notebook + Drive input folder (cols 15..30)         -> dist/colab_p4_w2_test_cols15_30_20261204/

Both packages share byte-identical w2_test inputs and SHA-verified manifests.
Does NOT push to Kaggle unless --push-kaggle is explicitly passed (never pushes by default).
"""

import argparse
import csv
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "operations"))
sys.path.insert(0, str(ROOT / "src"))

from kaggle_large_test_session import array_sha  # noqa: E402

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


def build_colab_notebook(expected_shas, meta):
    """Create a clean, resumable Google Colab notebook for cols 15..30 with strict SHA + dual probe gates."""
    cells = []

    def md(lines):
        cells.append({"cell_type": "markdown", "metadata": {}, "source": [line + "\n" for line in lines]})

    def code(lines):
        cells.append({
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [line + "\n" for line in lines],
        })

    md([
        "# P4 Gate ② Test — P3-B (`DeBERTa-v3-large`) Window-2 `cols 15..30` (Colab T4)",
        "",
        "- **분할 (Method B):** Kaggle `T4×2` = `cols 0..15` (`[0, 15)`), **이 노트북 (Colab) = `cols 15..30` (`[15, 30)`)**",
        "- **대상 쌍:** 활성 Test 질의 `14,068 / 19,858` × `15`열 = **`211,020`쌍** (T4 1장 `~25 pairs/s` → 약 **`2시간 20분`**)",
        "- **중단·재개 안전:** Google Drive `output/scores/`에 `512`질의(약 5분)마다 샤드 단위 원자 저장·SHA 기록. 세션이 끊기면 **런타임 재연결 후 전체 셀 재실행** 시 완료 샤드를 건너뛰고 이어서 진행합니다.",
        "- **실행 방법:**",
        "  1. 로컬 `dist/colab_p4_w2_test_cols15_30_20261204/input/` 폴더 전체를 Google Drive `MyDrive/reviewmatch_p4_w2_test_20261204/input/`에 업로드",
        "  2. Colab 상단 메뉴 `런타임 → 런타임 유형 변경 → T4 GPU` 선택",
        "  3. `런타임 → 모두 실행` 클릭",
        "  4. 완료 후 Google Drive `MyDrive/reviewmatch_p4_w2_test_20261204/output/`의 3개 파일(`p2_test_w2_cols_15_30.npy`, `p2_test_w2_active_cols_15_30.npy`, `colab_summary.json`)을 로컬 `runs/colab_p4_w2_test_cols15_30_20261204_retrieved/`로 다운로드",
    ])

    code([
        "# Cell 1: Mount Google Drive, unpack bundle to fast local /tmp SSD, install pinned transformers BEFORE importing transformers",
        "import hashlib, json, os, subprocess, sys, time, zipfile",
        "from pathlib import Path",
        "",
        "from google.colab import drive",
        "drive.mount('/content/drive', force_remount=False)",
        "",
        "DRIVE_ROOT = Path('/content/drive/MyDrive/reviewmatch_p4_w2_test_20261204')",
        "INPUT_DIR = DRIVE_ROOT / 'input'",
        "OUTPUT_DIR = DRIVE_ROOT / 'output'",
        "OUTPUT_DIR.mkdir(parents=True, exist_ok=True)",
        "UNPACKED = Path('/tmp/p4_w2_colab_unpacked')",
        "PYDEPS = UNPACKED / 'pydeps'",
        "",
        "os.environ['PYTHONHASHSEED'] = '42'",
        "os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'",
        "os.environ['TOKENIZERS_PARALLELISM'] = 'false'",
        "os.environ['HF_HUB_OFFLINE'] = '1'",
        "os.environ['TRANSFORMERS_OFFLINE'] = '1'",
        "os.environ['HF_HUB_DISABLE_IMPLICIT_TOKEN'] = '1'",
        "",
        "def sha(path):",
        "    h = hashlib.sha256()",
        "    with Path(path).open('rb') as f:",
        "        for chunk in iter(lambda: f.read(1 << 20), b''):",
        "            h.update(chunk)",
        "    return h.hexdigest()",
        "",
        "def write_json_atomic(path, obj):",
        "    path = Path(path)",
        "    path.parent.mkdir(parents=True, exist_ok=True)",
        "    tmp = path.with_name('.' + path.name)",
        "    tmp.write_text(json.dumps(obj, indent=2, sort_keys=True) + '\\n', encoding='utf-8')",
        "    os.replace(tmp, path)",
        "",
        "def save_npy_atomic(path, arr):",
        "    import numpy as np",
        "    path = Path(path)",
        "    path.parent.mkdir(parents=True, exist_ok=True)",
        "    tmp = path.with_name('.' + path.name)",
        "    with tmp.open('wb') as f:",
        "        np.save(f, arr, allow_pickle=False)",
        "    os.replace(tmp, path)",
        "",
        "if not PYDEPS.exists():",
        "    PYDEPS.mkdir(parents=True, exist_ok=True)",
        "    subprocess.run([",
        "        sys.executable, '-m', 'pip', 'install', '--no-deps', '--target', str(PYDEPS),",
        "        '--disable-pip-version-check', '--quiet',",
        "        'transformers==4.51.3', 'tokenizers==0.21.4',",
        "        'huggingface-hub==0.36.2', 'safetensors==0.8.0',",
        "    ], check=True)",
        "",
        "if str(PYDEPS) not in sys.path:",
        "    sys.path.insert(0, str(PYDEPS))",
        "",
        "import importlib.metadata, torch",
        "print('CUDA available:', torch.cuda.is_available())",
        "if not torch.cuda.is_available():",
        "    raise RuntimeError('GPU가 연결되지 않았습니다! 런타임 유형을 T4 GPU로 변경하세요.')",
        "print('GPU:', torch.cuda.get_device_name(0), '| torch:', torch.__version__, '| transformers:', importlib.metadata.version('transformers'))",
        "assert importlib.metadata.version('transformers') == '4.51.3', importlib.metadata.version('transformers')",
    ])

    code([
        "# Cell 2: Strict SHA-256 verification of EVERY input file before touching GPU",
        f"EXPECTED_INPUT_SHAS = json.loads({repr(json.dumps(expected_shas, sort_keys=True))})",
        f"SESSION_META = json.loads({repr(json.dumps(meta, sort_keys=True))})",
        "",
        "missing = [f for f in EXPECTED_INPUT_SHAS if not (INPUT_DIR / f).is_file()]",
        "if missing:",
        "    raise FileNotFoundError(f'Drive input 폴더에 누락된 파일: {missing}')",
        "for fname, exp in sorted(EXPECTED_INPUT_SHAS.items()):",
        "    got = sha(INPUT_DIR / fname)",
        "    if got != exp:",
        "        raise ValueError(f'SHA mismatch for {fname}: got={got}, expected={exp}')",
        "    print(f'  OK {fname:36s} {got[:16]}...')",
        "print('ALL', len(EXPECTED_INPUT_SHAS), 'INPUT SHAs VERIFIED!')",
        "",
        "if not (UNPACKED / 'final_project/src').exists():",
        "    with zipfile.ZipFile(INPUT_DIR / 'deploy_bundle.bin') as zf:",
        "        zf.extractall(UNPACKED)",
        "SRC_DIR = str(UNPACKED / 'final_project/src')",
        "if SRC_DIR not in sys.path:",
        "    sys.path.insert(1, SRC_DIR)",
    ])

    code([
        "# Cell 3: Load P3-B (DeBERTa-v3-large) & run DUAL cross-platform precision probe",
        "#   Probe A: 512-pair AWS bf16 DEV probe (cols 75..150, identical to Kaggle S4 GPU 1)",
        "#   Probe B: 960-pair Kaggle T4 fp16 window-2 DEV probe (64 active queries x cols 15..30)",
        "import gc, inspect",
        "import numpy as np",
        "import torch",
        "from transformers import AutoConfig, AutoModel",
        "from reviewmatch.artifacts import seed_everything",
        "from reviewmatch.cross_encoder import CrossEncoder, score_candidates",
        "from reviewmatch.neural import load_weights_only, precision_name",
        "from reviewmatch.preparation import digest_object",
        "",
        "seed_everything(int(SESSION_META['seed']), warn_only=True)",
        "torch.use_deterministic_algorithms(False)",
        "device = torch.device('cuda')",
        "torch.backends.cuda.matmul.allow_tf32 = True",
        "torch.backends.cudnn.allow_tf32 = True",
        "",
        "cfg = AutoConfig.from_pretrained(str(INPUT_DIR / 'config.json'), local_files_only=True)",
        "model_cls = AutoModel._model_mapping[type(cfg)]",
        "kwargs = {}",
        "if 'add_pooling_layer' in inspect.signature(model_cls.__init__).parameters:",
        "    kwargs['add_pooling_layer'] = cfg.model_type == 'bert'",
        "if getattr(model_cls, '_supports_sdpa', False):",
        "    cfg._attn_implementation = 'sdpa'",
        "encoder = model_cls(cfg, **kwargs)",
        "model = CrossEncoder(encoder, float(SESSION_META['dropout']))",
        "w_state = load_weights_only(INPUT_DIR / 'weights_only.pt', model)",
        "assert int(w_state['step']) == int(SESSION_META['expected_step']), w_state['step']",
        "model.to(device).eval()",
        "",
        "layout = SESSION_META['layout']",
        "sep_id, pad_id = int(SESSION_META['sep_id']), int(SESSION_META['pad_id'])",
        "double_sep = bool(layout.get('double_sep', False))",
        "cat_tokens = np.load(UNPACKED / 'tokens/balanced256/catalog.npy', mmap_mode='r', allow_pickle=False)",
        "cat_lengths = np.load(UNPACKED / 'tokens/balanced256/catalog_lengths.npy', mmap_mode='r', allow_pickle=False)",
        "probe_tmp = Path('/tmp/p4_w2_colab_probes')",
        "",
        "# --- Probe A: 512-pair AWS bf16 DEV parity ---",
        "w1_tokens = {",
        "    'query': np.load(UNPACKED / 'tokens/balanced256/queries.npy', mmap_mode='r', allow_pickle=False),",
        "    'query_lengths': np.load(UNPACKED / 'tokens/balanced256/queries_lengths.npy', mmap_mode='r', allow_pickle=False),",
        "    'product': cat_tokens, 'product_lengths': cat_lengths,",
        "}",
        "dev_q64 = np.load(UNPACKED / 'ce_inputs/dev_query_rows.npy', allow_pickle=False)[:64]",
        "dev_c64 = np.load(UNPACKED / 'ce_inputs/dev_candidate_rows.npy', allow_pickle=False)[:64]",
        "sel = np.linspace(75, 149, 8, dtype=int)",
        "exp_a = np.load(INPUT_DIR / 'dev_probe_64x150.npy', allow_pickle=False)[:64, sel]",
        "torch.cuda.synchronize(device); torch.cuda.reset_peak_memory_stats(device)",
        "t0 = time.perf_counter()",
        "got_a, man_a = score_candidates(",
        "    model, w1_tokens, dev_q64, dev_c64[:, sel], layout, sep_id, probe_tmp / 'probe_aws',",
        "    f\"{SESSION_META['weights_sha256']}:colab_probe_aws\", device,",
        "    pairs_per_batch=256, shard_queries=64, pad_id=pad_id, double_sep=double_sep, token_budget=32768,",
        ")",
        "torch.cuda.synchronize(device)",
        "dt_a = max(1e-6, time.perf_counter() - t0)",
        "vram_a = round(torch.cuda.max_memory_allocated(device) / (1024 ** 3), 3)",
        "diff_a = np.abs(got_a - exp_a)",
        "probe_a = {",
        "    'precision': precision_name(device), 'device': torch.cuda.get_device_name(0),",
        "    'all_finite': bool(np.isfinite(got_a).all()), 'pairs': int(got_a.size),",
        "    'pearson_r': float(np.corrcoef(got_a.ravel(), exp_a.ravel())[0, 1]),",
        "    'max_abs_error': float(diff_a.max()), 'mean_abs_error': float(diff_a.mean()),",
        "    'max_memory_allocated_gib': vram_a, 'pairs_per_second': round(float(got_a.size) / dt_a, 2),",
        "}",
        "print('PROBE A (AWS bf16 parity):', json.dumps(probe_a))",
        "assert probe_a['all_finite'] and probe_a['pearson_r'] >= 0.998 and probe_a['max_abs_error'] <= 0.25, probe_a",
        "",
        "# --- Probe B: 960-pair Kaggle T4 window-2 cols 15..30 parity ---",
        "w2_probe_tokens = {",
        "    'query': np.load(INPUT_DIR / 'dev_w2_probe_queries.npy', allow_pickle=False),",
        "    'query_lengths': np.load(INPUT_DIR / 'dev_w2_probe_lengths.npy', allow_pickle=False),",
        "    'product': cat_tokens, 'product_lengths': cat_lengths,",
        "}",
        "w2_probe_cands = np.load(INPUT_DIR / 'dev_w2_probe_cands_15_30.npy', allow_pickle=False)",
        "exp_b = np.load(INPUT_DIR / 'dev_w2_probe_expected_15_30.npy', allow_pickle=False)",
        "t1 = time.perf_counter()",
        "got_b, man_b = score_candidates(",
        "    model, w2_probe_tokens, np.arange(len(exp_b), dtype=np.int64), w2_probe_cands, layout, sep_id,",
        "    probe_tmp / 'probe_kaggle_w2', f\"{SESSION_META['weights_sha256']}:colab_probe_w2_15_30\", device,",
        "    pairs_per_batch=256, shard_queries=64, pad_id=pad_id, double_sep=double_sep, token_budget=32768,",
        ")",
        "torch.cuda.synchronize(device)",
        "dt_b = max(1e-6, time.perf_counter() - t1)",
        "diff_b = np.abs(got_b - exp_b)",
        "probe_b = {",
        "    'all_finite': bool(np.isfinite(got_b).all()), 'pairs': int(got_b.size),",
        "    'pearson_r': float(np.corrcoef(got_b.ravel(), exp_b.ravel())[0, 1]),",
        "    'max_abs_error': float(diff_b.max()), 'mean_abs_error': float(diff_b.mean()),",
        "    'pairs_per_second': round(float(got_b.size) / dt_b, 2),",
        "}",
        "print('PROBE B (Kaggle w2 cols 15..30 parity):', json.dumps(probe_b))",
        "assert probe_b['all_finite'] and probe_b['pearson_r'] >= 0.999 and probe_b['max_abs_error'] <= 0.20, probe_b",
        "print('BOTH PROBES PASSED!')",
    ])

    code([
        "# Cell 4: Resumable sharded scoring of Test window-2 cols [15, 30) (14,068 active queries x 15 cols = 211,020 pairs)",
        "# Every 512-query shard (~5 min on T4) is atomically saved with SHA-256 directly to Google Drive!",
        "COL_START, COL_END = 15, 30",
        "WIDTH = COL_END - COL_START",
        "active_queries = np.load(INPUT_DIR / 'test_w2_active_queries.npy', allow_pickle=False)",
        "active_lengths = np.load(INPUT_DIR / 'test_w2_active_lengths.npy', allow_pickle=False)",
        "active_idx = np.load(INPUT_DIR / 'test_w2_active_idx.npy', allow_pickle=False).astype(np.int64)",
        "top30_cands = np.load(INPUT_DIR / 'test_w2_top30_cands.npy', allow_pickle=False)",
        "assert len(active_idx) == int(SESSION_META['active_queries']), len(active_idx)",
        "",
        "w2_test_tokens = {",
        "    'query': active_queries, 'query_lengths': active_lengths,",
        "    'product': cat_tokens, 'product_lengths': cat_lengths,",
        "}",
        "cand_slice = top30_cands[active_idx, COL_START:COL_END]",
        "identity = digest_object({",
        "    'weights_sha256': SESSION_META['weights_sha256'],",
        "    'stage': 'p2_test_w2_top30',",
        "    'columns': [COL_START, COL_END],",
        "    'layout': layout,",
        "})",
        "score_dir = OUTPUT_DIR / 'scores_cols_15_30'",
        "score_dir.mkdir(parents=True, exist_ok=True)",
        "",
        "run_t0 = time.time()",
        "def on_shard(done, total, rate):",
        "    os.sync()",
        "    eta_min = ((total - done) * WIDTH / rate / 60.0) if rate else None",
        "    status = {'columns': [COL_START, COL_END], 'queries_done': int(done), 'queries_total': int(total),",
        "              'pairs_per_second': round(float(rate), 1), 'eta_minutes': round(eta_min, 1) if eta_min is not None else None}",
        "    write_json_atomic(OUTPUT_DIR / 'status.json', status)",
        "    print(json.dumps(status), flush=True)",
        "",
        "scores_active, score_manifest = score_candidates(",
        "    model, w2_test_tokens, np.arange(len(active_idx), dtype=np.int64), cand_slice, layout, sep_id,",
        "    score_dir, identity, device,",
        "    pairs_per_batch=256, shard_queries=512, progress=on_shard,",
        "    pad_id=pad_id, double_sep=double_sep, token_budget=32768,",
        ")",
        "wall_seconds = round(time.time() - run_t0, 1)",
        "assert scores_active.shape == (len(active_idx), WIDTH) and np.isfinite(scores_active).all()",
        "print(f'Scoring complete in {wall_seconds}s ({score_manifest[\"pairs_per_second\"]} pairs/s)')",
    ])

    code([
        "# Cell 5: Scatter into (19858, 15) float32 (NaN on 5,790 inactive rows), save atomically to Drive, print SHAs",
        "full_mat = np.full((19858, WIDTH), np.nan, dtype=np.float32)",
        "full_mat[active_idx] = scores_active.astype(np.float32)",
        "active_path = OUTPUT_DIR / 'p2_test_w2_active_cols_15_30.npy'",
        "full_path = OUTPUT_DIR / 'p2_test_w2_cols_15_30.npy'",
        "save_npy_atomic(active_path, scores_active.astype(np.float32))",
        "save_npy_atomic(full_path, full_mat)",
        "",
        "summary = {",
        "    'complete': True,",
        "    'platform': 'colab',",
        "    'device': torch.cuda.get_device_name(0),",
        "    'precision': precision_name(device),",
        "    'col_range': [COL_START, COL_END],",
        "    'active_queries': int(len(active_idx)),",
        "    'shape_active': list(scores_active.shape),",
        "    'shape_full': list(full_mat.shape),",
        "    'finite_cells': int(np.isfinite(full_mat).sum()),",
        "    'nan_cells': int(np.isnan(full_mat).sum()),",
        "    'inf_cells': int(np.isinf(full_mat).sum()),",
        "    'min': float(scores_active.min()),",
        "    'max': float(scores_active.max()),",
        "    'mean': float(scores_active.mean()),",
        "    'std': float(scores_active.std()),",
        "    'active_sha256': sha(active_path),",
        "    'full_sha256': sha(full_path),",
        "    'score_manifest': score_manifest,",
        "    'wall_seconds': wall_seconds,",
        "    'probe_aws_bf16': probe_a,",
        "    'probe_kaggle_w2_15_30': probe_b,",
        "    'w2_manifest_sha256': EXPECTED_INPUT_SHAS['w2_test_manifest.json'],",
        "    'weights_sha256': EXPECTED_INPUT_SHAS['weights_only.pt'],",
        "}",
        "write_json_atomic(OUTPUT_DIR / 'colab_summary.json', summary)",
        "os.sync()",
        "print('=== COLAB COLS 15..30 COMPLETE ===')",
        "print(json.dumps(summary, indent=2))",
        "print('다운로드 대상 (Google Drive output/): p2_test_w2_cols_15_30.npy, p2_test_w2_active_cols_15_30.npy, colab_summary.json')",
    ])

    return {
        "cells": cells,
        "metadata": {
            "accelerator": "GPU",
            "colab": {"gpuType": "T4", "provenance": []},
            "kernelspec": {"display_name": "Python 3", "name": "python3"},
            "language_info": {"name": "python"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--p3b-receipt", type=Path, default=Path("dist/kaggle_p3b_test_s1_20261203/receipt.json"))
    parser.add_argument("--p3b-probe-ds", type=Path, default=Path("dist/kaggle_p3b_probe_20261203/dataset"))
    parser.add_argument("--extra-dir", type=Path, default=Path("runs/p3c_extra_diag_20261202"))
    parser.add_argument("--w2-dir", type=Path, default=Path("prepared/tokens_deberta_v3_large_20261201/balanced256_w2"))
    parser.add_argument("--tok-manifest", type=Path, default=Path("prepared/tokens_deberta_v3_large_20261201/manifest.json"))
    parser.add_argument("--ce-dir", type=Path, default=Path("prepared/ce_deberta_20261201_d150"))
    parser.add_argument("--ref-dir", type=Path, default=Path("runs/eval_p3b_k100_plus_a2_20261204"))
    parser.add_argument("--dev-w2-ds", type=Path, default=Path("dist/kaggle_p4_dev_gates_20261204/dataset"))
    parser.add_argument("--dev-w2-scores", type=Path, default=Path("runs/kaggle_p4_dev_gates_20261204_retrieved/p2_dev_w2_top30_scores_4000x30.npy"))
    parser.add_argument("--kaggle-dist", type=Path, default=Path("dist/kaggle_p4_w2_test_cols0_15_20261204"))
    parser.add_argument("--colab-dist", type=Path, default=Path("dist/colab_p4_w2_test_cols15_30_20261204"))
    parser.add_argument("--owner", default="min536")
    parser.add_argument("--slug", default="reviewmatch-p4-w2-test-20261204")
    parser.add_argument("--max-seconds", type=int, default=6000)
    parser.add_argument("--reserve-seconds", type=int, default=300)
    parser.add_argument("--push-kaggle", action="store_true", help="Upload private Kaggle w2_test dataset and push cols 0..15 kernel (OFF by default)")
    args = parser.parse_args()

    p3b_receipt = json.loads(args.p3b_receipt.read_text(encoding="utf-8"))
    p3b_ds_slug = p3b_receipt["dataset"]
    p3b_sess = p3b_receipt["session"]
    sep_id = int(p3b_sess["sep_id"])

    # 1. Verify Test candidate binding & query order against frozen M3/ref 59331000
    test_q_rows = np.load(args.ce_dir / "test_query_rows.npy", allow_pickle=False)
    test_c_150 = np.load(args.ce_dir / "test_candidate_rows.npy", allow_pickle=False)
    test_extra50 = np.load(args.extra_dir / "test_extra50_rows.npy", allow_pickle=False)
    if test_q_rows.shape != (19858,) or test_c_150.shape != (19858, 150) or test_extra50.shape != (19858, 50):
        raise ValueError("Unexpected Test array shapes")
    plan_large = json.loads(Path("dist/kaggle_large_seed7_test_20261125/plan.json").read_text(encoding="utf-8"))
    if array_sha(test_c_150) != plan_large["test_binding"]["candidate_rows_sha256"]:
        raise ValueError("test_candidate_rows does not match frozen M3 test binding!")
    test_c_200 = np.concatenate([test_c_150, test_extra50], axis=1)
    if (np.diff(np.sort(test_c_200, axis=1), axis=1) <= 0).any():
        raise ValueError("Duplicate catalog ID inside test_c_200")

    tok_man = json.loads(args.tok_manifest.read_text(encoding="utf-8"))
    with open(args.ref_dir / "2024320196_final.csv", newline="", encoding="utf-8") as handle:
        csv_qids = [row[0] for row in csv.reader(handle)][1:]
    tok_test_qids = [tok_man["query_ids"][int(i)] for i in test_q_rows]
    if tok_test_qids != csv_qids:
        raise ValueError("Test query_id order differs from ref 59331000 CSV!")

    # 2. Extract ref 59331000 pre-CSLS 5-fold mean top-30
    ref_npz_path = args.ref_dir / "scores.npz"
    ref = np.load(ref_npz_path, allow_pickle=False)
    mean_test = ref["test_scores"].mean(axis=0)
    if mean_test.shape != (19858, 200) or not np.isfinite(mean_test).all():
        raise ValueError("Invalid ref test_scores")
    top30_cols = np.argsort(-mean_test, axis=1, kind="stable")[:, :30].astype(np.int32)
    top30_cands = np.take_along_axis(test_c_200, top30_cols, axis=1).astype(np.int32)

    # 3. Slice active Test window-2 queries from verified DeBERTa balanced256_w2 supplement
    w2_supp = json.loads((args.w2_dir / "supplement.json").read_text(encoding="utf-8"))
    if not w2_supp.get("window1_reproduced"):
        raise ValueError("window-2 supplement missing window1_reproduced=True")
    empty_len = int(w2_supp["empty_length"])
    all_w2_q = np.load(args.w2_dir / "queries.npy", mmap_mode="r", allow_pickle=False)
    all_w2_l = np.load(args.w2_dir / "queries_lengths.npy", allow_pickle=False)
    test_w2_l_all = np.asarray(all_w2_l[test_q_rows], dtype=np.int32)
    active_idx = np.flatnonzero(test_w2_l_all > empty_len).astype(np.int32)
    active_queries = np.asarray(all_w2_q[test_q_rows[active_idx]], dtype=np.int32)
    active_lengths = np.asarray(test_w2_l_all[active_idx], dtype=np.int32)
    if not (active_queries[np.arange(len(active_idx)), active_lengths - 1] == sep_id).all():
        raise ValueError("Active Test w2 queries do not all end with sep_id!")

    # 4. Build shared Kaggle dataset (cols 0..15)
    k_ds = args.kaggle_dist / "dataset"
    k_dir = args.kaggle_dist / "kernel"
    k_ds.mkdir(parents=True, exist_ok=False)
    k_dir.mkdir(parents=True, exist_ok=False)

    np.save(k_ds / "test_w2_active_queries.npy", active_queries, allow_pickle=False)
    np.save(k_ds / "test_w2_active_lengths.npy", active_lengths, allow_pickle=False)
    np.save(k_ds / "test_w2_active_idx.npy", active_idx, allow_pickle=False)
    np.save(k_ds / "test_w2_top30_cols.npy", top30_cols, allow_pickle=False)
    np.save(k_ds / "test_w2_top30_cands.npy", top30_cands, allow_pickle=False)

    w2_files = [
        "test_w2_active_queries.npy",
        "test_w2_active_lengths.npy",
        "test_w2_active_idx.npy",
        "test_w2_top30_cols.npy",
        "test_w2_top30_cands.npy",
    ]
    w2_file_shas = {name: sha(k_ds / name) for name in w2_files}
    w2_manifest = {
        "kind": "p4_w2_test_inputs_method_b",
        "private": True,
        "test_queries": 19858,
        "active_queries": int(len(active_idx)),
        "inactive_queries": int(19858 - len(active_idx)),
        "top_k": 30,
        "total_pairs": int(len(active_idx)) * 30,
        "kaggle_col_range": [0, 15],
        "colab_col_range": [15, 30],
        "empty_length": empty_len,
        "w2_base_cache_identity": w2_supp["base_cache_identity"],
        "ref_scores_npz_sha256": sha(ref_npz_path),
        "test_c150_binding_sha256": array_sha(test_c_150),
        "files": w2_file_shas,
    }
    write_json(k_ds / "w2_test_manifest.json", w2_manifest)
    w2_manifest_sha = sha(k_ds / "w2_test_manifest.json")

    w2_ds_slug = f"{args.owner}/{args.slug}-data"
    write_json(k_ds / "dataset-metadata.json", {
        "title": f"{args.slug}-data",
        "id": w2_ds_slug,
        "licenses": [{"name": "other"}],
    })

    k_session = {
        "name": f"{args.slug}-cols0-15",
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
        "col_range": [0, 15],
        "parts": [[0, 8], [8, 15]],
        "max_seconds": int(args.max_seconds),
        "reserve_seconds": int(args.reserve_seconds),
        "weights_sha256": p3b_sess["weights_sha256"],
        "deploy_zip_sha256": p3b_sess["deploy_zip_sha256"],
        "p3b_dataset_manifest_sha256": p3b_sess["dataset_manifest_sha256"],
        "w2_manifest_sha256": w2_manifest_sha,
        "w2_file_shas": w2_file_shas,
    }
    template = Path("operations/kaggle_p4_w2_test_session.py").read_text(encoding="utf-8")
    if template.count("\nSESSION = {}\n") != 1:
        raise ValueError("Template marker missing")
    filled = template.replace("\nSESSION = {}\n", f"\nSESSION = json.loads({repr(json.dumps(k_session))})\n")
    compile(filled, "kaggle_p4_w2_test_session.py", "exec")
    (k_dir / "kaggle_p4_w2_test_session.py").write_text(filled, encoding="utf-8")

    k_slug = f"{args.owner}/{args.slug}-cols0-15"
    write_json(k_dir / "kernel-metadata.json", {
        "id": k_slug,
        "title": f"{args.slug}-cols0-15",
        "code_file": "kaggle_p4_w2_test_session.py",
        "language": "python",
        "kernel_type": "script",
        "is_private": True,
        "enable_gpu": True,
        "enable_tpu": False,
        "enable_internet": True,
        "dataset_sources": [p3b_ds_slug, w2_ds_slug],
        "competition_sources": [],
        "kernel_sources": [],
        "model_sources": [],
    })
    write_json(args.kaggle_dist / "receipt.json", {
        "p3b_dataset": p3b_ds_slug,
        "w2_dataset": w2_ds_slug,
        "kernel": k_slug,
        "w2_manifest": w2_manifest,
        "session": k_session,
    })

    # 5. Build Colab package (cols 15..30) + 64-query Kaggle w2 parity probe + .ipynb notebook
    c_in = args.colab_dist / "input"
    c_in.mkdir(parents=True, exist_ok=False)

    # Copy exact shared w2_test files + P3-B static assets from verified probe dataset dir
    for fname in w2_files + ["w2_test_manifest.json"]:
        shutil.copyfile(k_ds / fname, c_in / fname)
    for fname in ("weights_only.pt", "deploy_bundle.bin", "config.json", "dev_probe_64x150.npy"):
        shutil.copyfile(args.p3b_probe_ds / fname, c_in / fname)

    # Build 64-query Kaggle w2 parity probe (first 64 active DEV queries x cols 15..30)
    dev_w2_act = np.load(args.dev_w2_ds / "dev_w2_active_idx.npy", allow_pickle=False)[:64]
    dev_w2_q = np.load(args.dev_w2_ds / "dev_w2_queries.npy", allow_pickle=False)[dev_w2_act]
    dev_w2_l = np.load(args.dev_w2_ds / "dev_w2_lengths.npy", allow_pickle=False)[dev_w2_act]
    dev_w2_cands_15_30 = np.load(args.dev_w2_ds / "dev_w2_top30_cands.npy", allow_pickle=False)[dev_w2_act, 15:30]
    dev_w2_exp_15_30 = np.load(args.dev_w2_scores, allow_pickle=False)[dev_w2_act, 15:30].astype(np.float32)
    assert np.isfinite(dev_w2_exp_15_30).all() and dev_w2_exp_15_30.shape == (64, 15)
    np.save(c_in / "dev_w2_probe_queries.npy", dev_w2_q, allow_pickle=False)
    np.save(c_in / "dev_w2_probe_lengths.npy", dev_w2_l, allow_pickle=False)
    np.save(c_in / "dev_w2_probe_cands_15_30.npy", dev_w2_cands_15_30, allow_pickle=False)
    np.save(c_in / "dev_w2_probe_expected_15_30.npy", dev_w2_exp_15_30, allow_pickle=False)

    colab_input_files = sorted([p.name for p in c_in.iterdir() if p.is_file()])
    colab_shas = {name: sha(c_in / name) for name in colab_input_files}
    assert colab_shas["weights_only.pt"] == p3b_sess["weights_sha256"]
    assert colab_shas["deploy_bundle.bin"] == p3b_sess["deploy_zip_sha256"]
    assert colab_shas["w2_test_manifest.json"] == w2_manifest_sha

    colab_meta = {
        "seed": int(p3b_sess["seed"]),
        "dropout": float(p3b_sess["dropout"]),
        "expected_step": int(p3b_sess["expected_step"]),
        "sep_id": sep_id,
        "pad_id": int(p3b_sess["pad_id"]),
        "layout": p3b_sess["layout"],
        "weights_sha256": p3b_sess["weights_sha256"],
        "col_range": [15, 30],
        "active_queries": int(len(active_idx)),
    }
    nb = build_colab_notebook(colab_shas, colab_meta)
    nb_path = args.colab_dist / "p4_w2_test_cols15_30_colab.ipynb"
    nb_path.write_text(json.dumps(nb, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    # Compile every code cell of the notebook to catch syntax errors locally
    for ci, cell in enumerate(nb["cells"]):
        if cell["cell_type"] == "code":
            compile("".join(cell["source"]), f"colab_cell_{ci}", "exec")

    write_json(args.colab_dist / "receipt.json", {
        "notebook": str(nb_path),
        "notebook_sha256": sha(nb_path),
        "col_range": [15, 30],
        "active_queries": int(len(active_idx)),
        "pairs": int(len(active_idx)) * 15,
        "input_dir": str(c_in),
        "input_shas": colab_shas,
        "drive_target": "MyDrive/reviewmatch_p4_w2_test_20261204/input/",
    })

    print(json.dumps({
        "packaged": True,
        "pushed": False,
        "active_queries": int(len(active_idx)),
        "kaggle_col_range": [0, 15],
        "kaggle_parts": [[0, 8], [8, 15]],
        "kaggle_pairs": int(len(active_idx)) * 15,
        "kaggle_max_seconds": args.max_seconds,
        "kaggle_dist": str(args.kaggle_dist),
        "colab_col_range": [15, 30],
        "colab_pairs": int(len(active_idx)) * 15,
        "colab_notebook": str(nb_path),
        "colab_notebook_sha256": sha(nb_path),
        "w2_manifest_sha256": w2_manifest_sha,
    }, indent=2))

    if args.push_kaggle:
        print("Uploading private Kaggle w2_test dataset (~19.3 MB)...", flush=True)
        subprocess.run(KAGGLE + ["datasets", "create", "-p", str(k_ds), "--dir-mode", "zip"], check=True)
        deadline = time.time() + 300
        ready = False
        while time.time() < deadline:
            res = subprocess.run(KAGGLE + ["datasets", "status", w2_ds_slug], capture_output=True, text=True)
            txt = (res.stdout + " " + res.stderr).strip()
            print(f"  dataset status: {txt}", flush=True)
            if res.returncode == 0 and "ready" in txt.lower():
                ready = True
                break
            time.sleep(10)
        if not ready:
            raise TimeoutError(f"Kaggle dataset {w2_ds_slug} not ready within 300s")
        print("Pushing private Kaggle T4x2 cols 0..15 kernel...", flush=True)
        subprocess.run(KAGGLE + ["kernels", "push", "-p", str(k_dir), "--accelerator", "NvidiaTeslaT4"], check=True)
        print(f"Kernel pushed: {k_slug}", flush=True)


if __name__ == "__main__":
    main()
