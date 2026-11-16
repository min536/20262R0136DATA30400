"""One Kaggle GPU session: train a cross-encoder with review-subset views, then score the unchanged DEV candidates with it.

Runs on Kaggle as the kernel's code file (operations/package_kaggle_ce_views.py fills in SESSION). Inputs: the existing
cross-encoder bundle (token cache and pinned BERT) and a private overlay (current source, the view token supplement, the
training inputs with views, the two unchanged candidate folders, plans). Phase 1 trains on GPU 0 (--train-only). Phase 2
writes the new checkpoint's SHA-256 into the two score-only plans and scores DEV side by side, one job per GPU (--dev-only).
The checkpoint stays under /kaggle/working. Test is not scored.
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

WORK = Path(os.environ.get("KAGGLE_CV_WORK", "/kaggle/working"))
INPUT_ROOT = Path(os.environ.get("KAGGLE_CV_INPUT_ROOT", "/kaggle/input"))
SCRATCH = Path(os.environ.get("KAGGLE_CV_SCRATCH", "/tmp"))
PINNED = ["transformers==4.51.3", "tokenizers==0.21.4", "huggingface-hub==0.36.2", "safetensors==0.8.0"]
ROOT_NAME = "ce_views_overlay"
ARCHIVE = "reviewmatch_ce_views_overlay.tar"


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
    for archive in sorted(INPUT_ROOT.rglob(ARCHIVE)):
        if sha256(archive) != SESSION["overlay_sha256"]:
            continue
        with tarfile.open(archive) as tar:
            members = tar.getmembers()
            paths = [Path(member.name) for member in members]
            if (len(set(paths)) != len(paths)
                    or any(path.is_absolute() or not path.parts or path.parts[0] != ROOT_NAME or ".." in path.parts
                           or not (member.isfile() or member.isdir()) for path, member in zip(paths, members))):
                raise ValueError("Unexpected paths or file types in the overlay archive")
            target = Path(tempfile.mkdtemp(prefix="cv_overlay_", dir=SCRATCH))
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
    keys = ("stage", "step", "total_steps", "loss", "train_eta_seconds", "queries_done", "queries_total", "scoring_pairs_per_second")
    return f"{job['name']}: " + " ".join(f"{key}={state[key]}" for key in keys if key in state)


def run_jobs(jobs, commands, project, env, gpus):
    running = []
    for job in jobs:
        device = str(job["gpu"]) if job["gpu"] < len(gpus) else ""
        stream = (WORK / "logs" / f"{job['name']}.log").open("a")
        running.append((job, subprocess.Popen(commands[job["name"]], cwd=project, env={**env, "CUDA_VISIBLE_DEVICES": device}, stdout=stream, stderr=subprocess.STDOUT), stream))
        log(f"{job['name']}: started on GPU {device or 'none'}")
    while active := next((process for _, process, _ in running if process.poll() is None), None):
        try:
            active.wait(timeout=300)
        except subprocess.TimeoutExpired:
            pass
        for job, process, _ in running:
            log(status_line(job) + ("" if process.poll() is None else f" (exited {process.returncode})"))
    for _, _, stream in running:
        stream.close()
    return {job["name"]: process.returncode for job, process, _ in running}


def main():
    started = time.time()
    for folder in ("runs", "logs", "operations/plans"):
        (WORK / folder).mkdir(parents=True, exist_ok=True)
    gpus = gpu_names()
    log(f"GPUs: {gpus}")
    train, scorers = SESSION["train"], SESSION["scorers"]
    smoke = train.get("smoke", 0)
    if not smoke and len(gpus) < len({job["gpu"] for job in scorers}):
        raise RuntimeError("Fewer GPUs than the jobs ask for")
    overlay, base = find_overlay(), find_base()
    project = overlay / "final_project"
    pydeps = SCRATCH / "pydeps"
    skip_pip = os.environ.get("KAGGLE_CV_SKIP_PIP") == "1"
    if skip_pip:
        install = subprocess.CompletedProcess([], 0, "skipped by KAGGLE_CV_SKIP_PIP\n", "")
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

    # Token cache with the view supplement: the bundle's cache (read-only input) linked into scratch, the supplement folder beside it.
    tokens = Path(tempfile.mkdtemp(prefix="cv_tokens_", dir=SCRATCH))
    for entry in (base / "tokens").iterdir():
        if entry.name != SESSION["query_variant"]:  # the supplement always comes from the verified overlay
            (tokens / entry.name).symlink_to(entry, target_is_directory=entry.is_dir())
    (tokens / SESSION["query_variant"]).symlink_to(overlay / "token_supplement", target_is_directory=True)

    common = ["--model-dir", str(base / "model")] + (["--smoke", str(smoke)] if smoke else [])
    command = [sys.executable, "-m", "reviewmatch.ce_queue", "--plan", str(overlay / "plans" / train["plan"]), "--prepared", str(overlay / train["prepared"]),
               "--tokens", str(tokens), "--output", str(WORK / "runs" / train["name"]), "--train-only", *common]
    results = run_jobs([train], {train["name"]: command}, project, env, gpus)
    checkpoint = None
    if results[train["name"]] == 0:
        folder = WORK / "runs" / train["name"] / "results" / train["trial"]
        receipt = json.loads((folder / "training.json").read_text())
        files = [path for path in sorted((folder / "checkpoint").glob("state_*.pt")) if sha256(path) == receipt["checkpoint_sha256"]]
        if not receipt["complete"] or len(files) != 1:
            raise ValueError("Training did not leave exactly one final checkpoint")
        checkpoint = {"glob": f"runs/{train['name']}/results/{train['trial']}/checkpoint/state_*.pt", "sha256": receipt["checkpoint_sha256"],
                      "step": receipt["completed_steps"], "source": f"this session, {train['trial']} final checkpoint (training.json checkpoint_sha256)"}
        log(f"trained {receipt['completed_steps']} updates in {receipt['training_seconds']:.0f}s; checkpoint {checkpoint['sha256'][:12]}")
        commands = {}
        for job in scorers:
            plan = json.loads((overlay / "plans" / job["plan"]).read_text())
            plan["trials"][0]["init_checkpoint"] = checkpoint
            path = WORK / "operations" / "plans" / job["plan"]
            path.write_text(json.dumps(plan, indent=2) + "\n")
            commands[job["name"]] = [sys.executable, "-m", "reviewmatch.ce_queue", "--plan", str(path), "--prepared", str(overlay / job["prepared"]),
                                     "--tokens", str(base / "tokens"), "--output", str(WORK / "runs" / job["name"]), "--checkpoint-root", str(WORK), "--dev-only", *common]
        results.update(run_jobs(scorers, commands, project, env, gpus))
    summary = {"session": SESSION["name"], "gpus": gpus, "pinned_install_exit": install.returncode, "pinned_install_skipped": skip_pip, "exit_codes": results,
               "checkpoint": checkpoint, "seconds": round(time.time() - started, 1), "overlay_sha256": SESSION["overlay_sha256"],
               "source_fingerprint_sha256": SESSION["source_fingerprint_sha256"]}
    (WORK / "session_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    small = WORK / f"cv_results_small_{SESSION['name']}.tar.gz"
    with tarfile.open(small, "w:gz") as tar:
        for name in ("runs", "logs", "operations", "session_summary.json"):
            tar.add(WORK / name, name, filter=lambda info: None if "/checkpoint" in info.name else info)
    (WORK / f"{small.name}.sha256").write_text(f"{sha256(small)}  {small.name}\n")
    log(f"session done: {json.dumps(summary)}")
    if any(results.values()) or len(results) != 1 + len(scorers):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
