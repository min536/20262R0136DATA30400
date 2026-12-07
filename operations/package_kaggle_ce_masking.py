"""Private Kaggle overlay dataset and kernel folder for the masking-augmentation session (operations/kaggle_ce_masking_session.py).

The overlay tar holds the current source (final_project/), the two token supplements (masked query rows, title-less
product rows), the training inputs (ce_inputs_masked/), the two unchanged candidate folders (ce_inputs_base/,
ce_inputs_extra/) and the plans: one training plan per model and two score-only plans per model whose checkpoint the
session fills in after training. Token IDs and index arrays are review- and DEV-label-derived: private dataset only.

  PYTHONPATH=src .venv-neural/bin/python operations/package_kaggle_ce_masking.py --name s1-20261117 --owner <owner> \
      --base-dataset <owner>/reviewmatch-ce-inputs-20261106 --base-receipt dist/kaggle_ce_inputs_20261107_v4.receipt.json --output dist/kaggle_cm_s1_20261117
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
from reviewmatch.token_cache import TOKENIZER_FILES, validate_model, verify_tokens

ROOT = Path(__file__).resolve().parents[1]
ROOT_NAME = "ce_masking_overlay"
PLACEHOLDER = {"glob": "filled in by the session after training", "sha256": "", "step": 0}
# tag, training plan, supplement key, probability key, training inputs, their name inside the overlay
MODEL_SETS = {"masking": (("tm", "configs/kaggle_ce_q256_titlemask.json", "query_variant", "query_alt_probability", "prepared/ce_20261117_masked", "ce_inputs_masked"),
                          ("nt", "configs/kaggle_ce_q256_notitle.json", "product_variant", "product_alt_probability", "prepared/ce_20261117_masked", "ce_inputs_masked")),
              "wordedit": (("ws", "configs/kaggle_ce_q256_wordswap.json", "query_variant", "query_alt_probability", "prepared/ce_20261117_wordswap", "ce_inputs_wordswap"),
                           ("wi", "configs/kaggle_ce_q256_wordinsert.json", "query_variant", "query_alt_probability", "prepared/ce_20261117_wordinsert", "ce_inputs_wordinsert")),
              # One model with another reviewed encoder and no augmentation: it trains on the base folder, its weights travel in the overlay
              # (--model-dir), and its two score jobs run side by side on the two GPUs.
              "large": (("lg", "configs/kaggle_ce_q256_large.json", None, "microbatch_queries", "prepared/ce_20261106_d100", "ce_inputs_base"),),
              # The same model again with seed 7 (the only other change from "large").
              "large_s7": (("l7", "configs/kaggle_ce_q256_large_seed7.json", None, "microbatch_queries", "prepared/ce_20261106_d100", "ce_inputs_base"),)}
SEED_SETS = {"large_s7"}  # sets whose training plan may use another seed than the q256 run
MODEL_FILES = ("config.json", "tokenizer.json", "tokenizer_config.json", "vocab.txt", "model.safetensors", "provenance.json")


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
    parser.add_argument("--base-plan", type=Path, default=Path("configs/kaggle_ce_q256.json"))
    parser.add_argument("--extra-plan", type=Path, default=Path("configs/kaggle_ce_q256_extra_a.json"))
    parser.add_argument("--set", choices=sorted(MODEL_SETS), default="masking", help="Which pair of augmented models the session trains")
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
    models = MODEL_SETS[args.set]
    training_inputs = {target: Path(folder) for _, _, _, _, folder, target in models}
    base, extra = (preparation_binding(path) for path in (args.base, args.extra))
    augmented = {target: preparation_binding(folder) for target, folder in training_inputs.items() if folder != args.base}
    own_model = bundle["model_revision"] != model["revision"]  # the session's model is not the bundle's: ship it in the overlay
    if own_model and any(model["files"][name] != tokens["model"]["files"][name] for name in TOKENIZER_FILES):
        raise ValueError("The model's tokenizer differs from the token cache's")
    if len({tokens["cache_identity"], bundle["token_cache_identity"], base["token_cache_identity"], extra["token_cache_identity"],
            *(binding["token_cache_identity"] for binding in augmented.values())}) != 1:
        raise ValueError("Inputs do not share one token cache and model")
    base_sha = sha256_file(args.base / "preparation_manifest.json")
    if extra["sources"]["base_preparation_manifest_sha256"] != base_sha or any(binding["sources"]["base_preparation_manifest_sha256"] != base_sha for binding in augmented.values()):
        raise ValueError("Augmented inputs and extra candidates must be built on the base candidate folder")
    for binding in augmented.values():
        for name in ("train_query_rows.npy", "train_gold_rows.npy", "train_negative_pool.npy"):
            if binding["artifact_sha256"][name] != base["artifact_sha256"][name]:
                raise ValueError("The augmented folder must keep the base training rows")
    base_plan, extra_plan = read_json(args.base_plan), read_json(args.extra_plan)
    reference = base_plan["trials"][0]
    slug = args.name.replace("-", "_")
    job = lambda kind, plan, prepared, gpu: {"name": f"kaggle_cm_{slug}_{kind}", "plan": plan, "prepared": prepared, "gpu": gpu, "smoke": args.smoke}
    plans, trains, supplements = {}, [], {}
    for gpu, (tag, path, key, probability, _, target) in enumerate(models):
        plan = read_json(path)
        trial = validate_plan(plan)[0]
        if (plan["model_id"], plan["revision"]) != (model["model_id"], model["revision"]):
            raise ValueError("--model-dir is not the training plan's model")
        if key is not None:
            masked = augmented[target]
            variant = plan["input"][key]
            query_supplement(args.tokens, plan["input"], tokens, key)
            if masked[key] != variant or masked["supplement_sha256"][variant] != sha256_file(args.tokens / variant / "supplement.json"):
                raise ValueError("Training inputs were built for a different supplement")
        changed = {k for k in set(trial) | set(reference) if trial.get(k) != reference.get(k)}
        if changed != {"id", probability} or (plan["seed"] != base_plan["seed"] and args.set not in SEED_SETS) or {k for k in plan["input"] if plan["input"][k] != base_plan["input"].get(k)} != ({key} - {None}):
            raise ValueError("A training plan may differ from the q256 run only by its ID, its supplement and its masking probability (large: its ID and microbatch)")
        plans[f"train_{tag}.json"] = plan
        scorers = []
        for kind, template, prepared, manifest in (("base", base_plan, "ce_inputs_base", base), ("extra", extra_plan, "ce_inputs_extra", extra)):
            score = copy.deepcopy(template)
            score["stage"] = f"6_cross_encoder_kaggle_masking_{tag}_score"
            score["question"] = f"Scores {trial['id']} gives the unchanged DEV candidates of {prepared} (depth {manifest['candidate_depth']})."
            if kind == "extra":
                score["candidates"] = {"depth": extra["candidate_depth"], "columns": [0, extra["candidate_depth"]], "dev_test": f"all extra columns of {args.extra.name}",
                                       "train_negatives": extra_plan["candidates"]["train_negatives"]}
            score["model_id"], score["revision"] = plan["model_id"], plan["revision"]
            score["trials"][0].update({"id": f"ce_{tag}_{kind}", "init_checkpoint": dict(PLACEHOLDER)})
            validate_plan(score)
            plans[f"score_{tag}_{kind}.json"] = score
            scorers.append(job(f"{tag}_{kind}", f"score_{tag}_{kind}.json", prepared, len(scorers) if len(models) == 1 else gpu))
        trains.append({**job(f"{tag}_train", f"train_{tag}.json", target, gpu), "trial": trial["id"], "scorers": scorers})
        if key is not None:
            supplements[variant] = f"token_supplement_{tag}"
    plans = {name: (json.dumps(plan, indent=2) + "\n").encode() for name, plan in plans.items()}

    fingerprint = source_fingerprint()
    members = [(ROOT / name, "final_project/" + name) for name in sorted(fingerprint["files"]) if (ROOT / name).is_file()]
    folders = [(args.tokens / variant, target) for variant, target in supplements.items()] + [(folder, target) for target, folder in training_inputs.items() if folder != args.base] + [(args.base, "ce_inputs_base"), (args.extra, "ce_inputs_extra")]
    for folder, target in folders:
        members += [(path, f"{target}/{path.name}") for path in sorted(folder.iterdir()) if path.is_file()]
    if own_model:
        members += [(args.model_dir / name, f"model/{name}") for name in MODEL_FILES]
    files = {name: sha256_file(path) for path, name in members}
    files.update({"plans/" + name: hashlib.sha256(data).hexdigest() for name, data in plans.items()})
    manifest = {"kind": "reviewmatch_ce_masking_overlay", "source_fingerprint_sha256": fingerprint["sha256"],
                "privacy": "Review-derived token IDs and DEV-label-derived index arrays: private Kaggle dataset only; never public, never sent to an LLM", "files": files}
    manifest_bytes = (json.dumps(manifest, indent=2, sort_keys=True) + "\n").encode()
    overlay = args.output / "overlay"
    overlay.mkdir(parents=True, exist_ok=False)
    archive = overlay / "reviewmatch_ce_masking_overlay.tar"
    with tarfile.open(archive, "x", format=tarfile.PAX_FORMAT) as tar:
        for path, name in members:
            tar.add(path, f"{ROOT_NAME}/{name}", recursive=False, filter=normalized)
        for name, data in [("plans/" + key, value) for key, value in sorted(plans.items())] + [("OVERLAY.json", manifest_bytes)]:
            info = normalized(tarfile.TarInfo(f"{ROOT_NAME}/{name}"))
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
    overlay_slug = f"reviewmatch-cm-overlay-{args.name}"
    (overlay / "dataset-metadata.json").write_text(json.dumps({"title": overlay_slug, "id": f"{args.owner}/{overlay_slug}", "licenses": [{"name": "unknown"}]}, indent=2) + "\n")
    session = {"name": args.name, "supplements": supplements, "trains": trains, "overlay_sha256": sha256_file(archive),
               "overlay_manifest_sha256": hashlib.sha256(manifest_bytes).hexdigest(), "source_fingerprint_sha256": fingerprint["sha256"],
               "token_cache_identity": tokens["cache_identity"], "model_revision": bundle["model_revision"],
               "model_folder": "model" if own_model else None, "parallel_scorers": len(models) == 1}
    text = (ROOT / "operations" / "kaggle_ce_masking_session.py").read_text()
    if text.count("\nSESSION = {}\n") != 1:
        raise ValueError("Session template marker missing")
    kernel = args.output / "kernel"
    kernel.mkdir()
    (kernel / "kaggle_ce_masking_session.py").write_text(text.replace("\nSESSION = {}\n", f"\nSESSION = json.loads({json.dumps(json.dumps(session))})\n"))
    kernel_slug = f"reviewmatch-cm-{args.name}"
    metadata = {"id": f"{args.owner}/{kernel_slug}", "title": kernel_slug, "code_file": "kaggle_ce_masking_session.py", "language": "python", "kernel_type": "script",
                "is_private": "true", "enable_gpu": "true", "enable_tpu": "false", "enable_internet": "true", "machine_shape": "",
                "dataset_sources": [args.base_dataset, f"{args.owner}/{overlay_slug}"], "competition_sources": [], "kernel_sources": [], "model_sources": []}
    (kernel / "kernel-metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    dev = base["counts"]["dev_candidate_rows"][0]
    receipt = {**session, "overlay_bytes": archive.stat().st_size, "overlay_members": len(files) + 1, "overlay_dataset": f"{args.owner}/{overlay_slug}",
               "base_dataset": args.base_dataset, "base_bundle_sha256": bundle["sha256"], "kernel": metadata["id"],
               "updates_per_model": -(-base["counts"]["train_query_rows"][0] // reference["queries_per_update"]) * reference["epochs"],
               "dev_pairs_per_model": dev * (base["candidate_depth"] + extra["candidate_depth"])}
    (args.output / "receipt.json").write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n")
    print(json.dumps({key: receipt[key] for key in ("kernel", "overlay_dataset", "overlay_bytes", "overlay_members", "updates_per_model", "dev_pairs_per_model")}, indent=2))


if __name__ == "__main__":
    main()
