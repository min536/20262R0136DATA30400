"""One Kaggle GPU session that scores extra candidates with an already trained cross-encoder (score-only ce_queue jobs).

Runs on Kaggle as the kernel's code file (operations/package_kaggle_ce_extra.py fills in SESSION). Inputs: the existing
cross-encoder bundle (only its token cache and pinned BERT are used), a small private overlay holding the current source,
the extra-candidate index arrays and one plan per job, and the output of the kernel that trained the cross-encoder (its
checkpoint is found by SHA-256). One job per GPU, side by side. Everything is kept under /kaggle/working.
"""

import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tarfile
import tempfile
import time

SESSION = {}

WORK = Path(os.environ.get("KAGGLE_CX_WORK", "/kaggle/working"))
INPUT_ROOT = Path(os.environ.get("KAGGLE_CX_INPUT_ROOT", "/kaggle/input"))
SCRATCH = Path(os.environ.get("KAGGLE_CX_SCRATCH", "/tmp"))
PINNED = ["transformers==4.51.3", "tokenizers==0.21.4", "huggingface-hub==0.36.2", "safetensors==0.8.0"]
ROOT_NAME = "ce_extra_overlay"


def log(message):
    print(time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), message, flush=True)


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def check_overlay(folder):
    marker = folder / "OVERLAY.json"
    if sha256(marker) != SESSION["overlay_manifest_sha256"]:
        raise ValueError("Overlay manifest differs from the session receipt")
    files = json.loads(marker.read_text())["files"]
    present = {path.relative_to(folder).as_posix() for path in folder.rglob("*") if path.is_file()} - {"OVERLAY.json"}
    if present != set(files) or any(sha256(folder / name) != digest for name, digest in files.items()):
        raise ValueError("Overlay files differ from the overlay manifest")


def find_overlay():
    for archive in sorted(INPUT_ROOT.rglob("reviewmatch_ce_extra_overlay.tar")):
        if sha256(archive) != SESSION["overlay_sha256"]:
            continue
        with tarfile.open(archive) as tar:
            members = tar.getmembers()
            paths = [Path(member.name) for member in members]
            if (len(set(paths)) != len(paths)
                    or any(path.is_absolute() or not path.parts or path.parts[0] != ROOT_NAME or ".." in path.parts
                           or not (member.isfile() or member.isdir()) for path, member in zip(paths, members))):
                raise ValueError("Unexpected paths or file types in the overlay archive")
            target = Path(tempfile.mkdtemp(prefix="cx_overlay_", dir=SCRATCH))
            tar.extractall(target, members=members)
        check_overlay(target / ROOT_NAME)
        log("overlay archive unpacked and verified")
        return target / ROOT_NAME
    for marker in sorted(INPUT_ROOT.rglob(f"{ROOT_NAME}/OVERLAY.json")):
        try:
            check_overlay(marker.parent)
        except (OSError, KeyError, ValueError):
            continue
        log(f"verified unpacked overlay at {marker.parent}")
        return marker.parent
    raise FileNotFoundError("No attached overlay matches the session receipt")


def find_base():
    for marker in sorted(INPUT_ROOT.rglob("bundle/BUNDLE.json")):
        try:
            bundle = marker.parent
            tokens = json.loads((bundle / "tokens" / "manifest.json").read_text())
            model = json.loads((bundle / "model" / "provenance.json").read_text())
        except (OSError, ValueError):
            continue
        if tokens.get("cache_identity") == SESSION["token_cache_identity"] and model.get("revision") == SESSION["model_revision"]:
            log(f"base bundle at {bundle} (token cache and model revision match; the queue verifies every file hash)")
            return bundle
    raise FileNotFoundError("No attached base bundle has the expected token cache and model")


def gpu_names():
    try:
        result = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"], capture_output=True, text=True)
    except FileNotFoundError:
        return []
    return [line.strip() for line in result.stdout.splitlines() if line.strip()]


def status_line(job):
    try:
        state = json.loads((WORK / "runs" / job["name"] / "status.json").read_text())
    except (OSError, ValueError):
        return f"{job['name']}: no status yet"
    keys = ("stage", "queries_done", "queries_total", "scoring_pairs_per_second")
    return f"{job['name']}: " + " ".join(f"{key}={state[key]}" for key in keys if key in state)


def main():
    started = time.time()
    for folder in ("runs", "logs", "operations"):
        (WORK / folder).mkdir(parents=True, exist_ok=True)
    gpus = gpu_names()
    log(f"GPUs: {gpus}")
    jobs = SESSION["jobs"]
    smoke_only = all(job.get("smoke") for job in jobs)
    if not smoke_only and len(gpus) < len({job["gpu"] for job in jobs}):
        raise RuntimeError("Fewer GPUs than the jobs ask for")
    overlay, base = find_overlay(), find_base()
    project = overlay / "final_project"
    pydeps = SCRATCH / "pydeps"
    skip_pip = os.environ.get("KAGGLE_CX_SKIP_PIP") == "1"
    if skip_pip:
        install = subprocess.CompletedProcess([], 0, "skipped by KAGGLE_CX_SKIP_PIP\n", "")
    else:
        install = subprocess.run([sys.executable, "-m", "pip", "install", "--no-deps", "--target", str(pydeps), "--disable-pip-version-check", "--quiet", *PINNED],
                                 capture_output=True, text=True)
    (WORK / "operations" / "pip_install.log").write_text(install.stdout + install.stderr)
    log(f"pinned install exit {install.returncode}")
    install.check_returncode()
    env = {**os.environ, "PYTHONPATH": (f"{pydeps}:" if not skip_pip else "") + str(project / "src"), "HF_HOME": str(SCRATCH / "hf"),
           "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "HF_HUB_DISABLE_IMPLICIT_TOKEN": "1", "PYTHONHASHSEED": "42",
           "CUBLAS_WORKSPACE_CONFIG": ":4096:8", "TOKENIZERS_PARALLELISM": "false", "OMP_NUM_THREADS": "2"}
    check = subprocess.run([sys.executable, "-c", "from reviewmatch.artifacts import source_fingerprint as f; print(f()['sha256'])"],
                           cwd=project, env=env, capture_output=True, text=True)
    if check.stdout.strip() != SESSION["source_fingerprint_sha256"]:
        raise ValueError(f"Source fingerprint mismatch: {check.stdout.strip()} {check.stderr[-500:]}")
    with (WORK / "operations" / "pip_freeze.txt").open("w") as stream:
        subprocess.run([sys.executable, "-m", "pip", "freeze"], stdout=stream, stderr=subprocess.STDOUT, env=env)
    running = []
    for job in jobs:
        command = [sys.executable, "-m", "reviewmatch.ce_queue", "--plan", str(overlay / "plans" / job["plan"]), "--prepared", str(overlay / "ce_inputs"),
                   "--tokens", str(base / "tokens"), "--model-dir", str(base / "model"), "--output", str(WORK / "runs" / job["name"]), "--checkpoint-root", str(INPUT_ROOT)]
        command += ["--smoke", str(job["smoke"])] if job.get("smoke") else []
        device = str(job["gpu"]) if job["gpu"] < len(gpus) else ""
        stream = (WORK / "logs" / f"{job['name']}.log").open("a")
        running.append((job, subprocess.Popen(command, cwd=project, env={**env, "CUDA_VISIBLE_DEVICES": device}, stdout=stream, stderr=subprocess.STDOUT), stream))
        log(f"{job['name']}: started on GPU {device or 'none'}")
    while active := next((process for _, process, _ in running if process.poll() is None), None):
        try:
            active.wait(timeout=120)
        except subprocess.TimeoutExpired:
            pass
        for job, process, _ in running:
            log(status_line(job) + ("" if process.poll() is None else f" (exited {process.returncode})"))
    results = {}
    for job, process, stream in running:
        stream.close()
        results[job["name"]] = process.returncode
    summary = {"session": SESSION["name"], "gpus": gpus, "pinned_install_exit": install.returncode, "pinned_install_skipped": skip_pip, "exit_codes": results,
               "seconds": round(time.time() - started, 1), "overlay_sha256": SESSION["overlay_sha256"], "source_fingerprint_sha256": SESSION["source_fingerprint_sha256"]}
    (WORK / "session_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    small = WORK / f"cx_results_small_{SESSION['name']}.tar.gz"
    with tarfile.open(small, "w:gz") as tar:
        for name in ("runs", "logs", "operations", "session_summary.json"):
            tar.add(WORK / name, name, filter=lambda info: None if "/checkpoint" in info.name else info)
    (WORK / f"{small.name}.sha256").write_text(f"{sha256(small)}  {small.name}\n")
    log(f"session done: {json.dumps(summary)}")
    if any(results.values()):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
