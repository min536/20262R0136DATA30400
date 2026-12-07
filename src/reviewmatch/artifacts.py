from datetime import datetime, timezone
import hashlib
import importlib.metadata
import importlib.util
import json
import os
from pathlib import Path
import platform
import random
import tempfile

import numpy as np

from .data import sha256_file


PROJECT_ROOT = Path(__file__).resolve().parents[2]


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=path.parent, delete=False) as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")
        temporary = stream.name
    os.replace(temporary, path)


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def source_fingerprint():
    files = {}
    for folder, extensions in (("src", {".py"}), ("scripts", {".py", ".sh"}), ("configs", {".json"}), ("tests", {".py"})):
        for path in sorted((PROJECT_ROOT / folder).rglob("*")):
            if path.suffix in extensions and "__pycache__" not in path.parts:
                files[path.relative_to(PROJECT_ROOT).as_posix()] = sha256_file(path)
    for path in [PROJECT_ROOT / "pyproject.toml", *sorted(PROJECT_ROOT.glob("requirements-*.txt"))]:
        files[path.name] = sha256_file(path)
    digest = hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()
    return {"sha256": digest, "files": files}


def environment_snapshot():
    versions = {}
    for package in ("numpy", "scipy", "torch", "transformers", "tokenizers", "huggingface-hub", "safetensors"):
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = None
    return {
        "python": platform.python_version(),
        "system": platform.system(),
        "machine": platform.machine(),
        "packages": versions,
        "utc_time": datetime.now(timezone.utc).isoformat(),
    }


def seed_everything(seed, warn_only=False, deterministic=True):
    random.seed(seed)
    np.random.seed(seed)
    torch_seeded = False
    det = bool(deterministic)
    if importlib.util.find_spec("torch") is not None:
        import torch
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = det
        if det:
            torch.use_deterministic_algorithms(True, warn_only=bool(warn_only))
        else:
            torch.use_deterministic_algorithms(False)
        torch_seeded = True
    return {
        "python_seed": seed,
        "numpy_seed": seed,
        "torch_seeded": torch_seeded,
        "deterministic": det,
        "deterministic_warn_only": bool(warn_only) if det else False,
    }
