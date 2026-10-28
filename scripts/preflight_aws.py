import argparse
from datetime import datetime, timezone
import importlib.metadata
import importlib.util
import json
from pathlib import Path
import platform


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--require-cuda", action="store_true")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = {
        "observed_utc": datetime.now(timezone.utc).isoformat(),
        "python": platform.python_version(),
        "system": platform.system(),
        "machine": platform.machine(),
        "torch_installed": importlib.util.find_spec("torch") is not None,
        "cuda_available": False,
        "cuda_devices": [],
        "training_executed": False,
    }
    for package in ("torch", "numpy", "scipy", "transformers"):
        try:
            result[package + "_version"] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            result[package + "_version"] = None
    if result["torch_installed"]:
        import torch
        result["cuda_available"] = bool(torch.cuda.is_available())
        result["torch_cuda_build"] = torch.version.cuda
        if result["cuda_available"]:
            result["cuda_devices"] = [
                {"name": torch.cuda.get_device_properties(i).name, "memory_bytes": torch.cuda.get_device_properties(i).total_memory}
                for i in range(torch.cuda.device_count())
            ]
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x", encoding="utf-8") as stream:
            json.dump(result, stream, indent=2, sort_keys=True)
            stream.write("\n")
    print(json.dumps(result, sort_keys=True))
    return 1 if args.require_cuda and not result["cuda_available"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
