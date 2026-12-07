"""Package a lean private AWS P3 deploy ZIP: source + ce_inputs (d150) + balanced256 token cache (~55MB).

Model weights are NOT stuffed into the upload ZIP; run_aws_p3_ce.sh stages the pinned model revision directly on AWS
us-east-1 (~12s) and verifies exact SHA-256 and tokenizer parity before training.
"""

import argparse
import hashlib
import json
from pathlib import Path
import sys
import zipfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from reviewmatch.artifacts import source_fingerprint  # noqa: E402
from reviewmatch.token_cache import verify_tokens  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--tokens", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    root = Path(__file__).resolve().parents[1]
    tok_manifest = verify_tokens(args.tokens)
    prep_manifest = json.loads((args.inputs / "preparation_manifest.json").read_text(encoding="utf-8"))
    if prep_manifest["token_cache_identity"] != tok_manifest["cache_identity"]:
        raise ValueError("Prepared inputs and token cache identities do not match")
    for name, digest in prep_manifest["artifact_sha256"].items():
        if hashlib.sha256((args.inputs / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Prepared input changed: {name}")

    files = []
    for folder in ("src", "scripts", "configs", "tests"):
        files.extend(path for path in (root / folder).rglob("*") if path.is_file() and "__pycache__" not in path.parts and path.suffix in {".py", ".sh", ".json"})
    files.extend(root / name for name in ("README.md", "pyproject.toml", ".gitignore"))
    files.extend(root.glob("requirements-*.txt"))

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(args.output, "x", compression=zipfile.ZIP_DEFLATED) as archive:
        for path in sorted(files):
            archive.write(path, "final_project/" + path.relative_to(root).as_posix())
        for path in sorted(args.inputs.iterdir()):
            if path.is_file():
                archive.write(path, "ce_inputs/" + path.name)
        for path in sorted(args.tokens.rglob("*")):
            if path.is_file():
                archive.write(path, "tokens/" + path.relative_to(args.tokens).as_posix())

    receipt = {
        "bytes": args.output.stat().st_size,
        "mb": round(args.output.stat().st_size / (1024 * 1024), 2),
        "sha256": hashlib.sha256(args.output.read_bytes()).hexdigest(),
        "source_files": len(files),
        "source_fingerprint_sha256": source_fingerprint()["sha256"],
        "token_cache_identity": tok_manifest["cache_identity"],
        "model_id": tok_manifest["model"]["model_id"],
        "revision": tok_manifest["model"]["revision"],
        "ce_inputs_manifest_sha256": hashlib.sha256((args.inputs / "preparation_manifest.json").read_bytes()).hexdigest(),
        "private": True,
    }
    args.output.with_suffix(".receipt.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    main()
