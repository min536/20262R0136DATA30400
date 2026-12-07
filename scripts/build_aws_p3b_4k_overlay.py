"""Build AWS overlay zip for P3-B 4k full-DEV continuation (CPU only, includes pyproject.toml & preflight_aws.py)."""

import argparse
from pathlib import Path
import sys
import zipfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from reviewmatch.data import sha256_file  # noqa: E402

REQUIRED_SINGLE_FILES = [
    "pyproject.toml",
    "configs/aws_ce_p3b_deberta_4k.json",
    "scripts/run_aws_p3_ce.sh",
    "scripts/preflight_aws.py",
    "scripts/launch_aws_p3b_4k_remote.sh",
]


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--prepared", type=Path, default=ROOT / "prepared/ce_20261206_p3b_4k")
    parser.add_argument("--output", type=Path, default=ROOT / "prepared/deploy_aws_p3b_4k_overlay_20261206.zip")
    args = parser.parse_args()

    if not (args.prepared / "preparation_manifest.json").exists():
        raise FileNotFoundError(f"Missing prepared manifest: {args.prepared / 'preparation_manifest.json'}")

    entries = []
    for rel in REQUIRED_SINGLE_FILES:
        src = ROOT / rel
        if not src.exists():
            raise FileNotFoundError(f"Missing required overlay file: {src}")
        entries.append((src, f"final_project/{rel}"))

    for src in sorted((ROOT / "src/reviewmatch").rglob("*.py")):
        rel = src.relative_to(ROOT).as_posix()
        entries.append((src, f"final_project/{rel}"))

    # Place prepared inputs at top-level ce_inputs/ (matching run_aws_p3_ce.sh --prepared ../ce_inputs)
    for src in sorted(args.prepared.iterdir()):
        if src.is_file():
            entries.append((src, f"ce_inputs/{src.name}"))

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(args.output, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for src, arcname in entries:
            zf.write(src, arcname)

    # Verify required entries inside written zip
    with zipfile.ZipFile(args.output, "r") as zf:
        names = set(zf.namelist())
        for rel in REQUIRED_SINGLE_FILES:
            assert f"final_project/{rel}" in names, f"Missing {rel} in zip!"
        assert "ce_inputs/preparation_manifest.json" in names
        assert "ce_inputs/train_negative_pool.npy" in names
        assert "ce_inputs/dev_candidate_rows.npy" in names

    sha = sha256_file(args.output)
    size_mb = args.output.stat().st_size / (1024 * 1024)
    print(f"Built {args.output}: {len(entries)} files, {size_mb:.2f} MiB, sha256={sha}", flush=True)


if __name__ == "__main__":
    main()
