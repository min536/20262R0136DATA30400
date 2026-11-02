import argparse
import hashlib
from pathlib import Path
import zipfile


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    files = []
    for folder in ("src", "scripts", "configs", "tests", "docs"):
        files.extend(path for path in (root / folder).rglob("*") if path.is_file() and "__pycache__" not in path.parts and path.suffix in {".py", ".sh", ".json", ".md"})
    files.extend(root / name for name in ("README.md", "pyproject.toml", ".gitignore"))
    files.extend(root.glob("requirements-*.txt"))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(args.output, "x", compression=zipfile.ZIP_DEFLATED) as archive:
        for path in sorted(files):
            archive.write(path, "final_project/" + path.relative_to(root).as_posix())
    print("Packaged source files:", len(files))
    print("SHA256:", hashlib.sha256(args.output.read_bytes()).hexdigest())


if __name__ == "__main__":
    main()
