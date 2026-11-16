"""Private Kaggle overlay dataset and kernel folder for one session of bi-encoder trials.

The overlay tar holds the current source (final_project/, including operations/biencoder_trial.py) and the CPU preparation
(prepared/). The token cache and the pinned BERT come from the cross-encoder bundle that is already on Kaggle. The
preparation holds DEV labels and review-derived indices: the dataset is created private and is never made public.

  PYTHONPATH=src .venv-neural/bin/python operations/package_kaggle_biencoder.py --name s1-20261115 --owner <owner> \
      --base-dataset <owner>/reviewmatch-ce-inputs-20261106 --base-receipt dist/kaggle_ce_inputs_20261107_v4.receipt.json \
      --output dist/kaggle_be_s1_20261115 \
      --job balanced256_top2:0 --job balanced128_top4:0 --job balanced256_top4:1 --job balanced128_top2:1
  kaggle datasets create -p <output>/overlay        # private (no --public)
  kaggle kernels push -p <output>/kernel --accelerator NvidiaTeslaT4
"""

import argparse
import hashlib
import io
import json
from pathlib import Path
import re
import tarfile

from reviewmatch.artifacts import source_fingerprint
from reviewmatch.aws_queue import preparation_binding
from reviewmatch.token_cache import validate_model, verify_tokens

ROOT = Path(__file__).resolve().parents[1]
EXTRA = ["operations/biencoder_trial.py"]


def sha256_bytes(data):
    return hashlib.sha256(data).hexdigest()


def normalized(info):
    info.uid = info.gid = 0
    info.uname = info.gname = ""
    info.mtime = 0
    return info


def parse_job(text):
    trial, gpu, *flags = text.split(":")
    match = re.fullmatch(r"(balanced128|balanced256)_top(\d+)", trial)
    if not match or int(gpu) < 0:
        raise ValueError("Job is <balanced128|balanced256>_top<N>:<gpu>[:smoke=N]")
    smoke = [int(flag.split("=")[1]) for flag in flags if flag.startswith("smoke=")]
    if len(smoke) != len(flags):
        raise ValueError("Only the smoke=N flag is known")
    return {"name": trial, "variant": match.group(1), "unfreeze": int(match.group(2)), "gpu": int(gpu), "smoke": smoke[0] if smoke else 0}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", required=True)
    parser.add_argument("--owner", required=True)
    parser.add_argument("--base-dataset", required=True)
    parser.add_argument("--base-receipt", type=Path, required=True)
    parser.add_argument("--prepared", type=Path, default=Path("prepared/preaws_20261102_ready"))
    parser.add_argument("--tokens", type=Path, default=Path("prepared/tokens_20261102_clean"))
    parser.add_argument("--model-dir", type=Path, default=Path("caches/bert_base_86b5e093"))
    parser.add_argument("--job", action="append", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not re.fullmatch(r"[a-z][a-z0-9-]*", args.name):
        parser.error("--name must be a safe Kaggle slug")
    jobs = [parse_job(text) for text in args.job]
    if len({job["name"] for job in jobs}) != len(jobs):
        parser.error("Trial names must be unique")
    preparation_binding(args.prepared)
    tokens = verify_tokens(args.tokens)
    model = validate_model(args.model_dir)
    base = json.loads(args.base_receipt.read_text())
    if base["token_cache_identity"] != tokens["cache_identity"] or base["model_revision"] != model["revision"]:
        raise ValueError("The base bundle on Kaggle does not hold this token cache and model")
    fingerprint = source_fingerprint()
    members = [(ROOT / name, "final_project/" + name) for name in sorted(set(fingerprint["files"]) | set(EXTRA)) if (ROOT / name).is_file()]
    members += [(path, "prepared/" + path.name) for path in sorted(args.prepared.iterdir()) if path.is_file()]
    manifest = {"kind": "reviewmatch_biencoder_overlay", "source_fingerprint_sha256": fingerprint["sha256"],
                "privacy": "DEV labels and review-derived indices: private Kaggle dataset only; never public, never sent to an LLM",
                "files": {name: sha256_bytes(path.read_bytes()) for path, name in members}}
    manifest_bytes = (json.dumps(manifest, indent=2, sort_keys=True) + "\n").encode()
    overlay = args.output / "overlay"
    overlay.mkdir(parents=True, exist_ok=False)
    archive = overlay / "reviewmatch_be_overlay.tar"
    with tarfile.open(archive, "x", format=tarfile.PAX_FORMAT) as tar:
        for path, name in members:
            tar.add(path, "be_overlay/" + name, recursive=False, filter=normalized)
        info = normalized(tarfile.TarInfo("be_overlay/OVERLAY.json"))
        info.size = len(manifest_bytes)
        tar.addfile(info, io.BytesIO(manifest_bytes))
    overlay_slug = f"reviewmatch-be-overlay-{args.name}"
    (overlay / "dataset-metadata.json").write_text(json.dumps({"title": overlay_slug, "id": f"{args.owner}/{overlay_slug}", "licenses": [{"name": "unknown"}]}, indent=2) + "\n")
    session = {"name": args.name, "jobs": jobs, "overlay_sha256": sha256_bytes(archive.read_bytes()), "overlay_manifest_sha256": sha256_bytes(manifest_bytes),
               "source_fingerprint_sha256": fingerprint["sha256"], "token_cache_identity": tokens["cache_identity"], "model_revision": model["revision"]}
    template = (ROOT / "operations" / "kaggle_biencoder_session.py").read_text()
    if template.count("\nSESSION = {}\n") != 1:
        raise ValueError("Session template marker missing")
    kernel = args.output / "kernel"
    kernel.mkdir()
    (kernel / "kaggle_biencoder_session.py").write_text(template.replace("\nSESSION = {}\n", f"\nSESSION = json.loads({json.dumps(json.dumps(session))})\n"))
    slug = f"reviewmatch-be-{args.name}"
    metadata = {"id": f"{args.owner}/{slug}", "title": slug, "code_file": "kaggle_biencoder_session.py", "language": "python", "kernel_type": "script",
                "is_private": "true", "enable_gpu": "true", "enable_tpu": "false", "enable_internet": "true", "machine_shape": "",
                "dataset_sources": [args.base_dataset, f"{args.owner}/{overlay_slug}"], "competition_sources": [], "kernel_sources": [], "model_sources": []}
    (kernel / "kernel-metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    receipt = {**session, "overlay_bytes": archive.stat().st_size, "overlay_members": len(members) + 1, "overlay_dataset": f"{args.owner}/{overlay_slug}",
               "base_dataset": args.base_dataset, "base_bundle_sha256": base["sha256"], "kernel": metadata["id"]}
    (args.output / "receipt.json").write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n")
    print(json.dumps({key: receipt[key] for key in ("kernel", "overlay_dataset", "overlay_bytes", "overlay_members", "jobs")}, indent=2))


if __name__ == "__main__":
    main()
