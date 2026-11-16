"""Private Kaggle overlay dataset and kernel folder for the review-view cross-encoder session (operations/kaggle_ce_views_session.py).

The overlay tar holds the current source (final_project/), the view token supplement (token_supplement/), the training
inputs with views (ce_inputs_views/), the two unchanged candidate folders (ce_inputs_base/, ce_inputs_extra/) and three
plans: the training plan and two score-only plans whose checkpoint the session fills in after training. The token cache
and the pinned BERT come from the cross-encoder bundle already on Kaggle. Token IDs and index arrays are review- and
DEV-label-derived: the dataset is created private and is never made public.

  PYTHONPATH=src .venv-neural/bin/python operations/package_kaggle_ce_views.py --name s1-20261116 --owner <owner> \
      --base-dataset <owner>/reviewmatch-ce-inputs-20261106 --base-receipt dist/kaggle_ce_inputs_20261107_v4.receipt.json --output dist/kaggle_cv_s1_20261116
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

from reviewmatch.artifacts import read_json, source_fingerprint
from reviewmatch.aws_queue import preparation_binding
from reviewmatch.ce_queue import query_supplement, validate_plan
from reviewmatch.data import sha256_file
from reviewmatch.token_cache import validate_model, verify_tokens

ROOT = Path(__file__).resolve().parents[1]
ROOT_NAME = "ce_views_overlay"
PLACEHOLDER = {"glob": "filled in by the session after training", "sha256": "", "step": 0}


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
    parser.add_argument("--train-plan", type=Path, default=Path("configs/kaggle_ce_q256_views3.json"))
    parser.add_argument("--base-plan", type=Path, default=Path("configs/kaggle_ce_q256.json"))
    parser.add_argument("--extra-plan", type=Path, default=Path("configs/kaggle_ce_q256_extra_a.json"))
    parser.add_argument("--views", type=Path, default=Path("prepared/ce_20261116_views3"))
    parser.add_argument("--base", type=Path, default=Path("prepared/ce_20261106_d100"))
    parser.add_argument("--extra", type=Path, default=Path("prepared/ce_20261107_bert_extra100"))
    parser.add_argument("--tokens", type=Path, default=Path("prepared/tokens_20261102_clean"))
    parser.add_argument("--model-dir", type=Path, default=Path("caches/bert_base_86b5e093"))
    parser.add_argument("--smoke", type=int, default=0)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not re.fullmatch(r"[a-z][a-z0-9-]*", args.name):
        parser.error("--name must be a safe Kaggle slug")
    tokens, model, bundle = verify_tokens(args.tokens), validate_model(args.model_dir), read_json(args.base_receipt)
    views, base, extra = (preparation_binding(path) for path in (args.views, args.base, args.extra))
    if len({tokens["cache_identity"], bundle["token_cache_identity"], views["token_cache_identity"], base["token_cache_identity"], extra["token_cache_identity"]}) != 1 or bundle["model_revision"] != model["revision"]:
        raise ValueError("Inputs do not share one token cache and model")
    base_sha = sha256_file(args.base / "preparation_manifest.json")
    if views["sources"]["base_preparation_manifest_sha256"] != base_sha or extra["sources"]["base_preparation_manifest_sha256"] != base_sha:
        raise ValueError("View inputs and extra candidates must be built on the base candidate folder")
    train_plan = read_json(args.train_plan)
    variant = train_plan["input"]["query_variant"]
    supplement = query_supplement(args.tokens, train_plan["input"], tokens)
    if views["query_variant"] != variant or views["supplement_sha256"] != sha256_file(args.tokens / variant / "supplement.json"):
        raise ValueError("Training inputs were built for a different view supplement")
    trial = validate_plan(train_plan)[0]
    rows = views["counts"]["train_query_rows"][0]
    updates = -(-rows // trial["queries_per_update"]) * trial["epochs"]
    base_plan, extra_plan = read_json(args.base_plan), read_json(args.extra_plan)
    reference = base_plan["trials"][0]
    if any(trial[key] != reference[key] for key in ("learning_rate", "negatives", "queries_per_update", "warmup_fraction", "weight_decay", "dropout")) or train_plan["seed"] != base_plan["seed"]:
        raise ValueError("Training settings must equal the q256 run")
    if updates != -(-base["counts"]["train_query_rows"][0] // reference["queries_per_update"]) * reference["epochs"]:
        raise ValueError("The view run must have the same number of updates as the q256 run")
    slug = args.name.replace("-", "_")
    score_base = copy.deepcopy(base_plan)
    score_base["stage"] = "6_cross_encoder_kaggle_review_views3_score"
    score_base["question"] = f"Scores {trial['id']} gives the unchanged S5-dense top-{base['candidate_depth']} DEV candidates of {args.base.name}."
    score_base["trials"][0].update({"id": "ce_v3_base", "init_checkpoint": dict(PLACEHOLDER)})
    score_extra = copy.deepcopy(extra_plan)
    score_extra["stage"] = "6_cross_encoder_kaggle_review_views3_score"
    score_extra["question"] = f"Scores {trial['id']} gives the {extra['candidate_depth']} extra DEV candidates per query of {args.extra.name}."
    score_extra["candidates"] = {"depth": extra["candidate_depth"], "columns": [0, extra["candidate_depth"]], "dev_test": f"all extra columns of {args.extra.name}",
                                 "train_negatives": extra_plan["candidates"]["train_negatives"]}
    score_extra["trials"][0].update({"id": "ce_v3_extra", "init_checkpoint": dict(PLACEHOLDER)})
    plans = {"train.json": train_plan, "score_base.json": score_base, "score_extra.json": score_extra}
    for plan in plans.values():
        validate_plan(plan)
    plans = {name: (json.dumps(plan, indent=2) + "\n").encode() for name, plan in plans.items()}

    fingerprint = source_fingerprint()
    members = [(ROOT / name, "final_project/" + name) for name in sorted(fingerprint["files"]) if (ROOT / name).is_file()]
    for folder, target in ((args.tokens / variant, "token_supplement"), (args.views, "ce_inputs_views"), (args.base, "ce_inputs_base"), (args.extra, "ce_inputs_extra")):
        members += [(path, f"{target}/{path.name}") for path in sorted(folder.iterdir()) if path.is_file()]
    files = {name: sha256_file(path) for path, name in members}
    files.update({"plans/" + name: hashlib.sha256(data).hexdigest() for name, data in plans.items()})
    manifest = {"kind": "reviewmatch_ce_views_overlay", "source_fingerprint_sha256": fingerprint["sha256"],
                "privacy": "Review-derived token IDs and DEV-label-derived index arrays: private Kaggle dataset only; never public, never sent to an LLM", "files": files}
    manifest_bytes = (json.dumps(manifest, indent=2, sort_keys=True) + "\n").encode()
    overlay = args.output / "overlay"
    overlay.mkdir(parents=True, exist_ok=False)
    archive = overlay / "reviewmatch_ce_views_overlay.tar"
    with tarfile.open(archive, "x", format=tarfile.PAX_FORMAT) as tar:
        for path, name in members:
            tar.add(path, f"{ROOT_NAME}/{name}", recursive=False, filter=normalized)
        for name, data in [("plans/" + key, value) for key, value in sorted(plans.items())] + [("OVERLAY.json", manifest_bytes)]:
            info = normalized(tarfile.TarInfo(f"{ROOT_NAME}/{name}"))
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
    overlay_slug = f"reviewmatch-cv-overlay-{args.name}"
    (overlay / "dataset-metadata.json").write_text(json.dumps({"title": overlay_slug, "id": f"{args.owner}/{overlay_slug}", "licenses": [{"name": "unknown"}]}, indent=2) + "\n")
    job = lambda kind, plan, prepared, gpu: {"name": f"kaggle_cv_{slug}_{kind}", "plan": plan, "prepared": prepared, "gpu": gpu, "smoke": args.smoke}
    session = {"name": args.name, "query_variant": variant, "train": {**job("train", "train.json", "ce_inputs_views", 0), "trial": trial["id"]},
               "scorers": [job("base", "score_base.json", "ce_inputs_base", 0), job("extra", "score_extra.json", "ce_inputs_extra", 1)],
               "overlay_sha256": sha256_file(archive), "overlay_manifest_sha256": hashlib.sha256(manifest_bytes).hexdigest(),
               "source_fingerprint_sha256": fingerprint["sha256"], "token_cache_identity": tokens["cache_identity"], "model_revision": model["revision"]}
    text = (ROOT / "operations" / "kaggle_ce_views_session.py").read_text()
    if text.count("\nSESSION = {}\n") != 1:
        raise ValueError("Session template marker missing")
    kernel = args.output / "kernel"
    kernel.mkdir()
    (kernel / "kaggle_ce_views_session.py").write_text(text.replace("\nSESSION = {}\n", f"\nSESSION = json.loads({json.dumps(json.dumps(session))})\n"))
    kernel_slug = f"reviewmatch-cv-{args.name}"
    metadata = {"id": f"{args.owner}/{kernel_slug}", "title": kernel_slug, "code_file": "kaggle_ce_views_session.py", "language": "python", "kernel_type": "script",
                "is_private": "true", "enable_gpu": "true", "enable_tpu": "false", "enable_internet": "true", "machine_shape": "",
                "dataset_sources": [args.base_dataset, f"{args.owner}/{overlay_slug}"], "competition_sources": [], "kernel_sources": [], "model_sources": []}
    (kernel / "kernel-metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    dev = base["counts"]["dev_candidate_rows"][0]
    receipt = {**session, "overlay_bytes": archive.stat().st_size, "overlay_members": len(files) + 1, "overlay_dataset": f"{args.owner}/{overlay_slug}",
               "base_dataset": args.base_dataset, "base_bundle_sha256": bundle["sha256"], "kernel": metadata["id"], "training_rows": rows, "updates": updates,
               "supplement_files": supplement["files"], "dev_pairs": {"base": dev * base["candidate_depth"], "extra": dev * extra["candidate_depth"]}}
    (args.output / "receipt.json").write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n")
    print(json.dumps({key: receipt[key] for key in ("kernel", "overlay_dataset", "overlay_bytes", "overlay_members", "training_rows", "updates", "dev_pairs")}, indent=2))


if __name__ == "__main__":
    main()
