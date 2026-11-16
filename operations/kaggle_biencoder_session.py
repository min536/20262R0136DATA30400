"""One Kaggle GPU session of bi-encoder trials (operations/biencoder_trial.py).

Runs on Kaggle as the kernel's code file (operations/package_kaggle_biencoder.py fills in SESSION). Inputs are two private
datasets: the existing cross-encoder bundle (only its token cache and pinned BERT are used) and a small overlay holding
the current source, the trial runner and the CPU preparation. Jobs on the same GPU run one after another; the two GPUs
run side by side. Everything is kept under /kaggle/working, which Kaggle saves as the kernel output.
"""

import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tarfile
import tempfile
import threading
import time

SESSION = {}

WORK = Path(os.environ.get("KAGGLE_BE_WORK", "/kaggle/working"))
INPUT_ROOT = Path(os.environ.get("KAGGLE_BE_INPUT_ROOT", "/kaggle/input"))
SCRATCH = Path(os.environ.get("KAGGLE_BE_SCRATCH", "/tmp"))
PINNED = ["transformers==4.51.3", "tokenizers==0.21.4", "huggingface-hub==0.36.2", "safetensors==0.8.0"]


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
    for archive in sorted(INPUT_ROOT.rglob("reviewmatch_be_overlay.tar")):
        if sha256(archive) != SESSION["overlay_sha256"]:
            continue
        with tarfile.open(archive) as tar:
            members = tar.getmembers()
            paths = [Path(member.name) for member in members]
            if (len(set(paths)) != len(paths)
                    or any(path.is_absolute() or not path.parts or path.parts[0] != "be_overlay" or ".." in path.parts
                           or not (member.isfile() or member.isdir()) for path, member in zip(paths, members))):
                raise ValueError("Unexpected paths or file types in the overlay archive")
            target = Path(tempfile.mkdtemp(prefix="be_overlay_", dir=SCRATCH))
            tar.extractall(target, members=members)
        check_overlay(target / "be_overlay")
        log("overlay archive unpacked and verified")
        return target / "be_overlay"
    for marker in sorted(INPUT_ROOT.rglob("be_overlay/OVERLAY.json")):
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
            log(f"base bundle at {bundle} (token cache and model revision match; the trial verifies every file hash)")
            return bundle
    raise FileNotFoundError("No attached base bundle has the expected token cache and model")


def gpu_names():
    try:
        result = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"], capture_output=True, text=True)
    except FileNotFoundError:
        return []
    return [line.strip() for line in result.stdout.splitlines() if line.strip()]


def main():
    started = time.time()
    for folder in ("runs", "logs", "operations"):
        (WORK / folder).mkdir(parents=True, exist_ok=True)
    gpus = gpu_names()
    log(f"GPUs: {gpus}")
    jobs = SESSION["jobs"]
    smoke_only = all(job.get("smoke") for job in jobs)
    if not gpus and not smoke_only:
        raise RuntimeError("No GPU detected for the bi-encoder trials")
    overlay, base = find_overlay(), find_base()
    project = overlay / "final_project"
    pydeps = SCRATCH / "pydeps"
    skip_pip = os.environ.get("KAGGLE_BE_SKIP_PIP") == "1"
    if skip_pip:
        install = subprocess.CompletedProcess([], 0, "skipped by KAGGLE_BE_SKIP_PIP\n", "")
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
    results = {}

    def chain(gpu, queue):
        for job in queue:
            output = WORK / "runs" / job["name"]
            command = [sys.executable, "operations/biencoder_trial.py", "--prepared", str(overlay / "prepared"), "--tokens", str(base / "tokens"),
                       "--model-dir", str(base / "model"), "--variant", job["variant"], "--unfreeze", str(job["unfreeze"]), "--output", str(output)]
            command += ["--smoke", str(job["smoke"])] if job.get("smoke") else []
            device = str(gpu) if gpu < len(gpus) else "0" if gpus else ""
            log(f"{job['name']}: started on GPU {device or 'none'}")
            began = time.time()
            with (WORK / "logs" / f"{job['name']}.log").open("a") as stream:
                code = subprocess.run(command, cwd=project, env={**env, "CUDA_VISIBLE_DEVICES": device}, stdout=stream, stderr=subprocess.STDOUT).returncode
            for shard in (output / "features").glob("*/shard_*.npz"):
                shard.unlink()
            results[job["name"]] = code
            log(f"{job['name']}: exit {code} after {time.time() - began:.0f}s")

    threads = [threading.Thread(target=chain, args=(gpu, [job for job in jobs if job["gpu"] == gpu])) for gpu in sorted({job["gpu"] for job in jobs})]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    summary = {"session": SESSION["name"], "gpus": gpus, "pinned_install_exit": install.returncode, "pinned_install_skipped": skip_pip, "exit_codes": results,
               "seconds": round(time.time() - started, 1), "overlay_sha256": SESSION["overlay_sha256"], "source_fingerprint_sha256": SESSION["source_fingerprint_sha256"]}
    (WORK / "session_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    small = WORK / f"be_results_small_{SESSION['name']}.tar.gz"

    def keep(info):
        heavy = "/checkpoint" in info.name or "/smoke_checkpoint" in info.name or ("/features/" in info.name and info.name.endswith((".npy", ".npz")))
        return None if heavy else info

    with tarfile.open(small, "w:gz") as tar:
        for name in ("runs", "logs", "operations", "session_summary.json"):
            tar.add(WORK / name, name, filter=keep)
    (WORK / f"{small.name}.sha256").write_text(f"{sha256(small)}  {small.name}\n")
    log(f"session done: {json.dumps(summary)}")
    if any(results.values()) or len(results) != len(jobs):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
