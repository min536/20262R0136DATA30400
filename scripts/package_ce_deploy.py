"""Private cross-encoder deploy ZIP: project source under final_project/ plus the index inputs under ce_inputs/.

Token caches and the staged model are not included; the run reuses the verified aws_inputs/ already on the notebook disk.
"""

import argparse
import hashlib
import json
from pathlib import Path
import sys
import zipfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from reviewmatch.artifacts import source_fingerprint  # noqa: E402


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    manifest = json.loads((args.inputs / "preparation_manifest.json").read_text(encoding="utf-8"))
    for name, digest in manifest["artifact_sha256"].items():
        if hashlib.sha256((args.inputs / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Prepared input changed: {name}")
    files = []
    for folder in ("src", "scripts", "configs", "tests", "docs"):
        files.extend(path for path in (root / folder).rglob("*") if path.is_file() and "__pycache__" not in path.parts and path.suffix in {".py", ".sh", ".json", ".md"})
    files.extend(root / name for name in ("README.md", "pyproject.toml", ".gitignore"))
    files.extend(root.glob("requirements-*.txt"))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(args.output, "x", compression=zipfile.ZIP_DEFLATED) as archive:
        for path in sorted(files):
            archive.write(path, "final_project/" + path.relative_to(root).as_posix())
        for path in sorted(args.inputs.iterdir()):
            archive.write(path, "ce_inputs/" + path.name)
    receipt = {"bytes": args.output.stat().st_size, "sha256": hashlib.sha256(args.output.read_bytes()).hexdigest(), "source_files": len(files),
               "source_fingerprint_sha256": source_fingerprint()["sha256"], "ce_inputs_manifest_sha256": hashlib.sha256((args.inputs / "preparation_manifest.json").read_bytes()).hexdigest(),
               "private": True}
    args.output.with_suffix(".receipt.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    main()
