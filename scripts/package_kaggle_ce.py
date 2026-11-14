"""Private Kaggle Dataset folder for the cross-encoder runs.

One uncompressed tar holds the project source (final_project/), the index inputs (ce_inputs/), the token cache (tokens/)
and the pinned BERT (model/). The token cache is derived from the reviews: the dataset is created private and is never
made public. `kaggle datasets create` keeps a new dataset private unless --public is passed.
"""

import argparse
import hashlib
import io
import json
from pathlib import Path
import sys
import tarfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from reviewmatch.artifacts import source_fingerprint  # noqa: E402
from reviewmatch.aws_queue import preparation_binding  # noqa: E402
from reviewmatch.token_cache import validate_model, verify_tokens  # noqa: E402


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def normalized(info):
    info.uid = info.gid = 0
    info.uname = info.gname = ""
    info.mtime = 0
    return info


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--tokens", type=Path, required=True)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--dataset-id", required=True, help="owner/slug of the private Kaggle dataset")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    prepared = preparation_binding(args.inputs)
    tokens = verify_tokens(args.tokens)
    model = validate_model(args.model_dir)
    if prepared["token_cache_identity"] != tokens["cache_identity"] or model["files"] != tokens["model"]["files"]:
        raise ValueError("Inputs, token cache and model do not belong together")
    fingerprint = source_fingerprint()
    files = [root / name for name in fingerprint["files"] if (root / name).is_file()]
    files.extend(path for path in (root / name for name in ("README.md", ".gitignore")) if path.is_file())
    members = [(path, "final_project/" + path.relative_to(root).as_posix()) for path in sorted(set(files))]
    members += [(path, "ce_inputs/" + path.name) for path in sorted(args.inputs.iterdir()) if path.is_file()]
    members += [(path, "tokens/" + path.relative_to(args.tokens).as_posix()) for path in sorted(args.tokens.rglob("*")) if path.is_file()]
    members += [(path, "model/" + path.relative_to(args.model_dir).as_posix()) for path in sorted(args.model_dir.iterdir()) if path.is_file()]
    marker = {"kind": "reviewmatch_ce_kaggle_bundle", "source_fingerprint_sha256": fingerprint["sha256"],
              "preparation_manifest_sha256": sha256(args.inputs / "preparation_manifest.json"), "token_cache_identity": tokens["cache_identity"],
              "model_revision": model["revision"], "candidate_depth": prepared["candidate_depth"],
              "privacy": "Review-derived token IDs and DEV-label-derived indices: private Kaggle dataset only; never public, never sent to an LLM"}
    args.output.mkdir(parents=True, exist_ok=False)
    archive = args.output / "reviewmatch_ce_bundle.tar"
    with tarfile.open(archive, "x", format=tarfile.PAX_FORMAT) as tar:
        for path, name in members:
            tar.add(path, "bundle/" + name, recursive=False, filter=normalized)
        data = json.dumps(marker, indent=2, sort_keys=True).encode()
        info = normalized(tarfile.TarInfo("bundle/BUNDLE.json"))
        info.size = len(data)
        tar.addfile(info, io.BytesIO(data))
    receipt = {**marker, "archive": archive.name, "bytes": archive.stat().st_size, "sha256": sha256(archive), "members": len(members) + 1}
    owner, slug = args.dataset_id.split("/")
    (args.output / "dataset-metadata.json").write_text(json.dumps({"title": slug, "id": args.dataset_id, "licenses": [{"name": "unknown"}]}, indent=2) + "\n")
    (args.output.parent / f"{args.output.name}.receipt.json").write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n")
    print(json.dumps({k: receipt[k] for k in ("archive", "bytes", "sha256", "members", "source_fingerprint_sha256")}, indent=2))


if __name__ == "__main__":
    main()
