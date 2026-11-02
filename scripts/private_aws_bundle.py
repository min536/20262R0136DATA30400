import argparse
import hashlib
import io
import json
from pathlib import Path, PurePosixPath
import tarfile
import zipfile


def digest_stream(stream):
    digest = hashlib.sha256()
    for block in iter(lambda: stream.read(1024 * 1024), b""):
        digest.update(block)
    return digest.hexdigest()


def pack(args):
    files = {}
    for label, root in (("preparation", args.prepared), ("tokens", args.tokens), ("model", args.model)):
        for path in root.rglob("*"):
            if path.is_file() and ".cache" not in path.parts:
                if path.is_symlink():
                    raise ValueError("Bundle inputs must not be symlinks")
                files[f"aws_inputs/{label}/{path.relative_to(root).as_posix()}"] = path
    entries = {}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.output.exists():
        raise FileExistsError("Transfer archive exists")
    with tarfile.open(args.output, "w:gz", compresslevel=1) as archive:
        with zipfile.ZipFile(args.source) as source:
            for name in source.namelist():
                value = source.read(name)
                info = tarfile.TarInfo(name)
                info.size = len(value)
                archive.addfile(info, io.BytesIO(value))
                entries[name] = {"bytes": len(value), "sha256": hashlib.sha256(value).hexdigest()}
        for name, path in sorted(files.items()):
            with path.open("rb") as stream:
                digest = digest_stream(stream)
            archive.add(path, arcname=name, recursive=False)
            entries[name] = {"bytes": path.stat().st_size, "sha256": digest}
        manifest = json.dumps({"private": True, "review_derived_token_ids_present": True, "entries": entries}, sort_keys=True, indent=2).encode()
        info = tarfile.TarInfo("TRANSFER_MANIFEST.json")
        info.size = len(manifest)
        archive.addfile(info, io.BytesIO(manifest))
    with args.output.open("rb") as stream:
        receipt = {"archive_sha256": digest_stream(stream), "bytes": args.output.stat().st_size, "private": True, "files": len(entries)}
    args.output.with_suffix(".receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(json.dumps(receipt, sort_keys=True))


def verify(args):
    observed = {}
    manifest = None
    seen = set()
    receipt_path = args.archive.with_suffix(".receipt.json")
    if receipt_path.exists():
        receipt = json.loads(receipt_path.read_text())
        with args.archive.open("rb") as stream:
            if digest_stream(stream) != receipt["archive_sha256"]:
                raise ValueError("Whole transfer archive checksum mismatch")
    with tarfile.open(args.archive, "r|gz") as archive:
        for member in archive:
            name = member.name
            parts = PurePosixPath(name)
            if parts.is_absolute() or ".." in parts.parts or not member.isfile() or name in seen:
                raise ValueError("Unsafe or duplicate transfer archive member")
            seen.add(name)
            stream = archive.extractfile(member)
            if name == "TRANSFER_MANIFEST.json":
                manifest = json.load(stream)
                continue
            observed[name] = {"bytes": member.size, "sha256": digest_stream(stream)}
    if manifest is None or observed != manifest["entries"]:
        raise ValueError("Transfer contents do not match manifest")
    print(json.dumps({"valid": True, "private": True, "verified_files": len(observed)}))


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    command = sub.add_parser("pack")
    for name in ("source", "prepared", "tokens", "model", "output"):
        command.add_argument("--" + name, type=Path, required=True)
    command = sub.add_parser("verify")
    command.add_argument("--archive", type=Path, required=True)
    args = parser.parse_args()
    pack(args) if args.command == "pack" else verify(args)


if __name__ == "__main__":
    main()
