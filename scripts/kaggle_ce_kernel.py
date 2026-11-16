"""Write a private Kaggle kernel folder (kernel-metadata.json + the filled-in session script) for one cross-encoder session.

Example (first session: q128 trains and scores DEV and test on GPU 0, q256 trains and scores DEV on GPU 1):
  python scripts/kaggle_ce_kernel.py --name s1-20261106 --dataset min536/reviewmatch-ce-inputs-20261106 \
    --receipt dist/kaggle_ce_inputs_20261106.receipt.json --output dist/kaggle_kernel_s1 \
    --job kaggle_ce_q128_20261106:0:configs/kaggle_ce_q128.json --job kaggle_ce_q256_20261106:1:configs/kaggle_ce_q256.json:dev_only
A later session that finishes a deferred job adds new_session,restore and --kernel-source owner/<first kernel slug>.
Push with: kaggle kernels push -p <output> --accelerator NvidiaTeslaT4
"""

import argparse
import json
from pathlib import Path
import re

FLAGS = {"dev_only", "new_session", "restore"}
BUNDLE_FIELDS = ("source_fingerprint_sha256", "preparation_manifest_sha256", "token_cache_identity", "model_revision", "candidate_depth")


def parse_job(text):
    name, gpu, plan, *flags = text.split(":")
    gpu = int(gpu)
    if not re.fullmatch(r"[a-z][a-z0-9_-]*", name) or gpu < 0:
        raise ValueError("Job needs a safe name and a nonnegative GPU index")
    flags = set(",".join(flags).split(",")) - {""}
    smoke = [flag for flag in flags if flag.startswith("smoke=")]
    if len(smoke) > 1 or (smoke and int(smoke[0].split("=")[1]) < 1):
        raise ValueError("Use at most one positive smoke size")
    if flags - FLAGS - set(smoke):
        raise ValueError(f"Unknown job flags: {flags - FLAGS - set(smoke)}")
    return {"name": name, "gpu": gpu, "plan": plan, "dev_only": "dev_only" in flags, "new_session": "new_session" in flags, "restore_from": "restore" in flags,
            "smoke": int(smoke[0].split("=")[1]) if smoke else 0}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", required=True)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--receipt", type=Path, required=True)
    parser.add_argument("--job", action="append", required=True, help="name:gpu:plan[:dev_only,new_session,restore,smoke=N]")
    parser.add_argument("--kernel-source", action="append", default=[])
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    receipt = json.loads(args.receipt.read_text())
    if not re.fullmatch(r"[a-z][a-z0-9-]*", args.name):
        parser.error("--name must be a safe Kaggle session slug")
    jobs = [parse_job(text) for text in args.job]
    if len({job["name"] for job in jobs}) != len(jobs):
        parser.error("Job output names must be unique")
    owner = args.dataset.split("/")[0]
    slug = f"reviewmatch-ce-{args.name}"
    session = {"name": args.name, "bundle_sha256": receipt["sha256"], "source_fingerprint_sha256": receipt["source_fingerprint_sha256"],
               "bundle_binding": {name: receipt[name] for name in BUNDLE_FIELDS}, "jobs": jobs}
    template = (Path(__file__).resolve().parent / "kaggle_ce_session.py").read_text()
    if template.count("\nSESSION = {}\n") != 1:
        raise ValueError("Session template marker missing")
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "kaggle_ce_session.py").write_text(template.replace("\nSESSION = {}\n", f"\nSESSION = json.loads({json.dumps(json.dumps(session))})\n"))
    metadata = {"id": f"{owner}/{slug}", "title": slug, "code_file": "kaggle_ce_session.py", "language": "python", "kernel_type": "script",
                "is_private": "true", "enable_gpu": "true", "enable_tpu": "false", "enable_internet": "true", "machine_shape": "",
                "dataset_sources": [args.dataset], "competition_sources": [], "kernel_sources": args.kernel_source, "model_sources": []}
    (args.output / "kernel-metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(json.dumps({"kernel": metadata["id"], "jobs": session["jobs"]}, indent=2))


if __name__ == "__main__":
    main()
