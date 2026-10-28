import argparse
import hashlib
import json
from pathlib import Path
import zipfile


def digest(stream):
    value = hashlib.sha256()
    for block in iter(lambda: stream.read(1024 * 1024), b""):
        value.update(block)
    return value.hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = {"zip_crc_valid": False, "archive_files": {}, "other_files": {}}
    with zipfile.ZipFile(args.archive) as archive:
        result["zip_crc_valid"] = archive.testzip() is None
        for info in archive.infolist():
            if info.is_dir():
                continue
            name = Path(info.filename).name
            with archive.open(info) as stream:
                original_hash = digest(stream)
            with (args.data_dir / name).open("rb") as stream:
                current_hash = digest(stream)
            result["archive_files"][name] = {"archive_sha256": original_hash, "current_sha256": current_hash, "equal": original_hash == current_hash}
        for path in args.data_dir.iterdir():
            if path.is_file() and path.name not in result["archive_files"]:
                with path.open("rb") as stream:
                    result["other_files"][path.name] = {"sha256": digest(stream), "bytes": path.stat().st_size}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2, sort_keys=True)
        stream.write("\n")
    valid = result["zip_crc_valid"] and all(row["equal"] for row in result["archive_files"].values())
    print(json.dumps({"valid": valid, "matched_files": len(result["archive_files"])}))
    return 0 if valid else 1


if __name__ == "__main__":
    raise SystemExit(main())
