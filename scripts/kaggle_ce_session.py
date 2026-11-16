"""One Kaggle GPU session of the cross-encoder queue.

Runs on Kaggle as the kernel's code file (scripts/kaggle_ce_kernel.py fills in SESSION). It finds the private input
bundle, checks it, installs the transformers stack pinned on AWS, runs one ce_queue per GPU (one after another when only
one GPU is present), and keeps everything under /kaggle/working, which Kaggle saves as the kernel output.
"""

import glob
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time

SESSION = {}

WORK = Path(os.environ.get("KAGGLE_CE_WORK", "/kaggle/working"))
INPUT_ROOT = Path(os.environ.get("KAGGLE_CE_INPUT_ROOT", "/kaggle/input"))
SCRATCH = Path(os.environ.get("KAGGLE_CE_SCRATCH", "/tmp"))
PINNED = ["transformers==4.51.3", "tokenizers==0.21.4", "huggingface-hub==0.36.2", "safetensors==0.8.0"]


def log(message):
    print(time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), message, flush=True)


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def check_bundle(bundle):
    expected = SESSION["bundle_binding"]
    marker = json.loads((bundle / "BUNDLE.json").read_text())
    if any(marker.get(key) != value for key, value in expected.items()):
        raise ValueError("Bundle marker differs from the session receipt")
    if sha256(bundle / "ce_inputs" / "preparation_manifest.json") != expected["preparation_manifest_sha256"]:
        raise ValueError("Bundle preparation manifest differs from the session receipt")
    tokens = json.loads((bundle / "tokens" / "manifest.json").read_text())
    model = json.loads((bundle / "model" / "provenance.json").read_text())
    if tokens["cache_identity"] != expected["token_cache_identity"] or model["revision"] != expected["model_revision"]:
        raise ValueError("Bundle token cache or model differs from the session receipt")


def find_bundle():
    archives = sorted(INPUT_ROOT.rglob("reviewmatch_ce_bundle.tar"))
    for archive in archives:
        digest = sha256(archive)
        if digest != SESSION["bundle_sha256"]:
            continue
        with tarfile.open(archive) as tar:
            members = tar.getmembers()
            paths = [Path(member.name) for member in members]
            if (len(set(paths)) != len(paths)
                    or any(path.is_absolute() or not path.parts or path.parts[0] != "bundle" or ".." in path.parts
                           or not (member.isfile() or member.isdir()) for path, member in zip(paths, members))):
                raise ValueError("Unexpected paths or file types in the input archive")
            target = Path(tempfile.mkdtemp(prefix="ce_bundle_", dir=SCRATCH))
            tar.extractall(target, members=members)
        bundle = target / "bundle"
        check_bundle(bundle)
        log(f"bundle {digest[:12]} unpacked")
        return bundle, "archive_sha256"
    for marker in sorted(INPUT_ROOT.rglob("bundle/BUNDLE.json")):
        try:
            check_bundle(marker.parent)
        except (OSError, KeyError, ValueError):
            continue
        log(f"verified marker and input manifest of unpacked bundle at {marker.parent}")
        return marker.parent, "unpacked_manifests"
    raise FileNotFoundError("No attached private bundle matches the session receipt")


def gpu_names():
    try:
        result = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"], capture_output=True, text=True)
    except FileNotFoundError:
        return []
    return [line.strip() for line in result.stdout.splitlines() if line.strip()]


def gpu_usage():
    try:
        result = subprocess.run(["nvidia-smi", "--query-gpu=index,utilization.gpu,memory.used,power.draw,clocks.sm", "--format=csv,noheader"], capture_output=True, text=True)
    except FileNotFoundError:
        return "unavailable"
    return result.stdout.strip().replace("\n", " | ")


def job_command(job, bundle, output):
    project = bundle / "final_project"
    command = [sys.executable, "-m", "reviewmatch.ce_queue", "--plan", str(project / job["plan"]), "--prepared", str(bundle / "ce_inputs"),
               "--tokens", str(bundle / "tokens"), "--model-dir", str(bundle / "model"), "--output", str(output), "--checkpoint-root", str(INPUT_ROOT)]
    command += ["--smoke", str(job["smoke"])] if job.get("smoke") else []
    return command + (["--dev-only"] if job.get("dev_only") else []) + (["--new-session"] if job.get("new_session") else [])


def status_line(job):
    path = WORK / "runs" / job["name"] / "status.json"
    try:
        state = json.loads(path.read_text())
    except (OSError, ValueError):
        return f"{job['name']}: no status yet"
    keys = ("stage", "step", "total_steps", "loss", "pairs_per_second", "train_eta_seconds", "queries_done", "queries_total", "scoring_pairs_per_second")
    return f"{job['name']}: " + " ".join(f"{key}={state[key]}" for key in keys if key in state)


def main():
    started = time.time()
    for folder in ("runs", "logs", "operations"):
        (WORK / folder).mkdir(parents=True, exist_ok=True)
    gpus = gpu_names()
    log(f"GPUs: {gpus}")
    jobs = SESSION["jobs"]
    smoke_only = all(job.get("smoke") for job in jobs)
    if not gpus and not smoke_only:
        raise RuntimeError("No GPU detected for the cross-encoder jobs")
    bundle, bundle_verification = find_bundle()
    project = bundle / "final_project"
    pydeps = SCRATCH / "pydeps"
    skip_pip = os.environ.get("KAGGLE_CE_SKIP_PIP") == "1"
    if skip_pip:
        install = subprocess.CompletedProcess([], 0, "skipped by KAGGLE_CE_SKIP_PIP\n", "")
    else:
        install = subprocess.run([sys.executable, "-m", "pip", "install", "--no-deps", "--target", str(pydeps), "--disable-pip-version-check", "--quiet", *PINNED],
                                 capture_output=True, text=True)
    (WORK / "operations" / "pip_install.log").write_text(install.stdout + install.stderr)
    log(f"pinned install exit {install.returncode}")
    install.check_returncode()
    env = {**os.environ, "PYTHONPATH": (f"{pydeps}:" if not skip_pip else "") + str(project / "src"), "HF_HOME": str(SCRATCH / "hf"),
           "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "HF_HUB_DISABLE_IMPLICIT_TOKEN": "1", "PYTHONHASHSEED": "42",
           "CUBLAS_WORKSPACE_CONFIG": ":4096:8", "TOKENIZERS_PARALLELISM": "false", "OMP_NUM_THREADS": "2"}
    check = subprocess.run([sys.executable, "-c", "import json; from reviewmatch.artifacts import source_fingerprint as f; print(f()['sha256'])"],
                           cwd=project, env=env, capture_output=True, text=True)
    if check.stdout.strip() != SESSION["source_fingerprint_sha256"]:
        raise ValueError(f"Source fingerprint mismatch: {check.stdout.strip()} {check.stderr[-500:]}")
    preflight = [sys.executable, "scripts/preflight_aws.py", "--output", str(WORK / "operations" / "preflight.json")]
    subprocess.run(preflight + ([] if smoke_only else ["--require-cuda"]), cwd=project, env=env, stdout=subprocess.DEVNULL, check=True)
    with (WORK / "operations" / "pip_freeze.txt").open("w") as stream:
        if not skip_pip:
            subprocess.run([sys.executable, "-m", "pip", "freeze", "--path", str(pydeps)], stdout=stream, stderr=subprocess.STDOUT, env=env)
        subprocess.run([sys.executable, "-m", "pip", "freeze"], stdout=stream, stderr=subprocess.STDOUT, env=env)
    for job in jobs:
        output = WORK / "runs" / job["name"]
        if job.get("restore_from") and not output.exists():
            found = [path for path in glob.glob(f"{INPUT_ROOT}/**/runs/{job['name']}", recursive=True) if Path(path).is_dir()]
            if not found:
                raise FileNotFoundError(f"Previous output of {job['name']} is not attached")
            shutil.copytree(found[0], output)
            log(f"{job['name']}: restored from {found[0]}")
    requested = {job["gpu"] for job in jobs}
    parallel = len(requested) == len(jobs) and all(0 <= index < len(gpus) for index in requested)
    waves = [jobs] if parallel else [[job] for job in jobs]
    results = {}
    for wave in waves:
        running = []
        for job in wave:
            device = str(job["gpu"]) if parallel else "0" if gpus else ""
            stream = (WORK / "logs" / f"{job['name']}.log").open("a")
            process = subprocess.Popen(job_command(job, bundle, WORK / "runs" / job["name"]), cwd=project, env={**env, "CUDA_VISIBLE_DEVICES": device},
                                       stdout=stream, stderr=subprocess.STDOUT)
            running.append((job, process, stream))
            log(f"{job['name']}: started on GPU {device}")
        last_gpu_report = 0.0
        while active := next((process for _, process, _ in running if process.poll() is None), None):
            try:
                active.wait(timeout=60)
            except subprocess.TimeoutExpired:
                pass
            for job, process, _ in running:
                log(status_line(job) + ("" if process.poll() is None else f" (exited {process.returncode})"))
            if time.time() - last_gpu_report >= 600:
                log(f"nvidia-smi: {gpu_usage()}")
                last_gpu_report = time.time()
        for job, process, stream in running:
            stream.close()
            results[job["name"]] = process.returncode
            log(f"{job['name']}: exit {process.returncode}")
    summary = {"session": SESSION["name"], "gpus": gpus, "parallel": parallel, "pinned_install_exit": install.returncode, "exit_codes": results,
               "pinned_install_skipped": skip_pip, "bundle_verification": bundle_verification,
               "seconds": round(time.time() - started, 1), "bundle_sha256": SESSION["bundle_sha256"], "source_fingerprint_sha256": SESSION["source_fingerprint_sha256"]}
    (WORK / "session_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    small = WORK / f"ce_results_small_{SESSION['name']}.tar.gz"
    with tarfile.open(small, "w:gz") as tar:
        for name in ("runs", "logs", "operations", "session_summary.json"):
            tar.add(WORK / name, name, filter=lambda info: None if "/checkpoint" in info.name else info)
    (WORK / f"{small.name}.sha256").write_text(f"{sha256(small)}  {small.name}\n")
    log(f"session done: {json.dumps(summary)}")
    if any(results.values()):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
