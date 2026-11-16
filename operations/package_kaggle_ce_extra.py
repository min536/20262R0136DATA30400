"""Private Kaggle overlay dataset and kernel folder for score-only cross-encoder jobs over an extra-candidate folder.

The overlay tar holds the current source (final_project/), the extra-candidate index arrays (ce_inputs/) and one plan per
GPU (plans/). Each plan is configs/kaggle_ce_q256_extra_a.json (the s4 score-only plan: q256 weights of the s1 checkpoint)
with only the candidate depth, the column slice, the trial ID and the description changed. The token cache and the pinned
BERT come from the cross-encoder bundle already on Kaggle; the checkpoint comes from the attached training kernel output.
The index arrays derive from the course data and DEV labels: the dataset is created private and is never made public.

  PYTHONPATH=src .venv-neural/bin/python operations/package_kaggle_ce_extra.py --name s1-20261115 --owner <owner> \
      --base-dataset <owner>/reviewmatch-ce-inputs-20261106 --base-receipt dist/kaggle_ce_inputs_20261107_v4.receipt.json \
      --checkpoint-kernel <owner>/reviewmatch-ce-s1-20261106 --prepared prepared/ce_20261115_b256top4_extra50 \
      --output dist/kaggle_cx_s1_20261115
  kaggle datasets create -p <output>/overlay        # private (no --public)
  kaggle kernels push -p <output>/kernel --accelerator NvidiaTeslaT4
"""

import argparse
import copy
import hashlib
import io
import json
from pathlib import Path
import re
import tarfile

from reviewmatch.artifacts import source_fingerprint
from reviewmatch.ce_fusion import verified_preparation
from reviewmatch.ce_queue import validate_plan
from reviewmatch.token_cache import validate_model, verify_tokens

ROOT = Path(__file__).resolve().parents[1]
ROOT_NAME = "ce_extra_overlay"


def sha256_bytes(data):
    return hashlib.sha256(data).hexdigest()


def normalized(info):
    info.uid = info.gid = 0
    info.uname = info.gname = ""
    info.mtime = 0
    return info


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", required=True)
    parser.add_argument("--owner", required=True)
    parser.add_argument("--base-dataset", required=True)
    parser.add_argument("--base-receipt", type=Path, required=True)
    parser.add_argument("--checkpoint-kernel", required=True, help="kernel whose output holds the trained cross-encoder checkpoint")
    parser.add_argument("--prepared", type=Path, required=True)
    parser.add_argument("--template-plan", type=Path, default=Path("configs/kaggle_ce_q256_extra_a.json"))
    parser.add_argument("--init-checkpoint", help="<glob>:<sha256> replacing the template's checkpoint (local rehearsal only)")
    parser.add_argument("--gpus", type=int, default=2)
    parser.add_argument("--smoke", type=int, default=0)
    parser.add_argument("--tokens", type=Path, default=Path("prepared/tokens_20261102_clean"))
    parser.add_argument("--model-dir", type=Path, default=Path("caches/bert_base_86b5e093"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not re.fullmatch(r"[a-z][a-z0-9-]*", args.name) or args.gpus < 1:
        parser.error("--name must be a safe Kaggle slug and --gpus positive")
    prepped = verified_preparation(args.prepared)
    if prepped.get("kind") != "cross_encoder_extra_candidates":
        raise ValueError("--prepared must be an extra-candidate folder")
    tokens = verify_tokens(args.tokens)
    model = validate_model(args.model_dir)
    base = json.loads(args.base_receipt.read_text())
    if not (base["token_cache_identity"] == tokens["cache_identity"] == prepped["token_cache_identity"]) or base["model_revision"] != model["revision"]:
        raise ValueError("The base bundle on Kaggle does not hold this token cache and model")
    depth = prepped["candidate_depth"]
    template = json.loads(args.template_plan.read_text())
    plans, jobs = {}, []
    for gpu in range(args.gpus):
        start, stop = depth * gpu // args.gpus, depth * (gpu + 1) // args.gpus
        plan = copy.deepcopy(template)
        plan["stage"] = "6_cross_encoder_kaggle_biencoder_extras"
        plan["question"] = (f"Scores the trained ce_e2_q256 model gives the {depth} extra candidates per query of {args.prepared.name} "
                            f"({prepped['rule']}). This job scores extra columns {start + 1}-{stop}.")
        plan["candidates"] = {"depth": depth, "columns": [start, stop], "dev_test": f"extra columns {start + 1}-{stop} of {args.prepared.name}, identical rule for DEV and test",
                              "train_negatives": template["candidates"]["train_negatives"]}
        plan["trials"][0]["id"] = f"ce_x{gpu}_q256"
        if args.init_checkpoint:
            pattern, digest = args.init_checkpoint.rsplit(":", 1)
            plan["trials"][0]["init_checkpoint"].update({"glob": pattern, "sha256": digest, "source": "local rehearsal checkpoint, not trained"})
        validate_plan(plan)
        name = f"cx_columns_{start:03d}_{stop:03d}.json"
        plans[name] = (json.dumps(plan, indent=2) + "\n").encode()
        jobs.append({"name": f"kaggle_cx_{args.name.replace('-', '_')}_g{gpu}", "plan": name, "gpu": gpu, "smoke": args.smoke})

    fingerprint = source_fingerprint()
    members = [(ROOT / name, "final_project/" + name) for name in sorted(fingerprint["files"]) if (ROOT / name).is_file()]
    members += [(path, "ce_inputs/" + path.name) for path in sorted(args.prepared.iterdir()) if path.is_file()]
    files = {name: sha256_bytes(path.read_bytes()) for path, name in members}
    files.update({"plans/" + name: sha256_bytes(data) for name, data in plans.items()})
    manifest = {"kind": "reviewmatch_ce_extra_overlay", "source_fingerprint_sha256": fingerprint["sha256"],
                "privacy": "DEV-label-derived index arrays: private Kaggle dataset only; never public, never sent to an LLM", "files": files}
    manifest_bytes = (json.dumps(manifest, indent=2, sort_keys=True) + "\n").encode()
    overlay = args.output / "overlay"
    overlay.mkdir(parents=True, exist_ok=False)
    archive = overlay / "reviewmatch_ce_extra_overlay.tar"
    with tarfile.open(archive, "x", format=tarfile.PAX_FORMAT) as tar:
        for path, name in members:
            tar.add(path, f"{ROOT_NAME}/{name}", recursive=False, filter=normalized)
        for name, data in [("plans/" + key, value) for key, value in sorted(plans.items())] + [("OVERLAY.json", manifest_bytes)]:
            info = normalized(tarfile.TarInfo(f"{ROOT_NAME}/{name}"))
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
    overlay_slug = f"reviewmatch-cx-overlay-{args.name}"
    (overlay / "dataset-metadata.json").write_text(json.dumps({"title": overlay_slug, "id": f"{args.owner}/{overlay_slug}", "licenses": [{"name": "unknown"}]}, indent=2) + "\n")
    session = {"name": args.name, "jobs": jobs, "overlay_sha256": sha256_bytes(archive.read_bytes()), "overlay_manifest_sha256": sha256_bytes(manifest_bytes),
               "source_fingerprint_sha256": fingerprint["sha256"], "token_cache_identity": tokens["cache_identity"], "model_revision": model["revision"]}
    text = (ROOT / "operations" / "kaggle_ce_extra_session.py").read_text()
    if text.count("\nSESSION = {}\n") != 1:
        raise ValueError("Session template marker missing")
    kernel = args.output / "kernel"
    kernel.mkdir()
    (kernel / "kaggle_ce_extra_session.py").write_text(text.replace("\nSESSION = {}\n", f"\nSESSION = json.loads({json.dumps(json.dumps(session))})\n"))
    slug = f"reviewmatch-cx-{args.name}"
    metadata = {"id": f"{args.owner}/{slug}", "title": slug, "code_file": "kaggle_ce_extra_session.py", "language": "python", "kernel_type": "script",
                "is_private": "true", "enable_gpu": "true", "enable_tpu": "false", "enable_internet": "true", "machine_shape": "",
                "dataset_sources": [args.base_dataset, f"{args.owner}/{overlay_slug}"], "competition_sources": [], "kernel_sources": [args.checkpoint_kernel], "model_sources": []}
    (kernel / "kernel-metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    pairs = {key: prepped["counts"][f"{key}_candidate_rows"][0] * depth for key in ("dev", "test")}
    receipt = {**session, "overlay_bytes": archive.stat().st_size, "overlay_members": len(files) + 1, "overlay_dataset": f"{args.owner}/{overlay_slug}",
               "base_dataset": args.base_dataset, "base_bundle_sha256": base["sha256"], "checkpoint_kernel": args.checkpoint_kernel, "kernel": metadata["id"],
               "prepared": args.prepared.name, "preparation_manifest_sha256": files["ce_inputs/preparation_manifest.json"], "pairs": pairs,
               "init_checkpoint_sha256": json.loads(next(iter(plans.values())))["trials"][0]["init_checkpoint"]["sha256"]}
    (args.output / "receipt.json").write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n")
    print(json.dumps({key: receipt[key] for key in ("kernel", "overlay_dataset", "overlay_bytes", "overlay_members", "pairs", "jobs")}, indent=2))


if __name__ == "__main__":
    main()
