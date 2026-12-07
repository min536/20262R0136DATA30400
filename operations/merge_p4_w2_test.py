"""Merge & strictly verify Method B Test window-2 outputs:
  - Kaggle T4x2 cols 0..15  (runs/kaggle_p4_w2_test_cols0_15_20261204_retrieved/)
  - Colab T4    cols 15..30 (runs/colab_p4_w2_test_cols15_30_20261204_retrieved/)
Produces p2_test_w2_top30_scores_19858x30.npy + merge_summary.json after verifying all SHAs,
disjoint column coverage, exact active/inactive NaN mask parity, and DEV vs Test score distribution.
"""

import argparse
import hashlib
import json
from pathlib import Path
import numpy as np


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--kaggle-dir", type=Path, required=True)
    parser.add_argument("--colab-dir", type=Path, required=True)
    parser.add_argument("--w2-dataset", type=Path, default=Path("dist/kaggle_p4_w2_test_cols0_15_20261204/dataset"))
    parser.add_argument("--dev-w2", type=Path, default=Path("runs/kaggle_p4_dev_gates_20261204_retrieved/p2_dev_w2_top30_scores_4000x30.npy"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    ks = json.loads((args.kaggle_dir / "session_summary.json").read_text(encoding="utf-8"))
    cs = json.loads((args.colab_dir / "colab_summary.json").read_text(encoding="utf-8"))
    assert ks.get("complete") and cs.get("complete")
    assert ks["col_range"] == [0, 15] and cs["col_range"] == [15, 30]
    assert ks["w2_manifest_sha256"] == cs["w2_manifest_sha256"]
    assert ks["weights_sha256"] == cs["weights_sha256"]

    k_full_p = args.kaggle_dir / "p2_test_w2_cols_0_15.npy"
    k_act_p = args.kaggle_dir / "p2_test_w2_active_cols_0_15.npy"
    c_full_p = args.colab_dir / "p2_test_w2_cols_15_30.npy"
    c_act_p = args.colab_dir / "p2_test_w2_active_cols_15_30.npy"
    assert sha(k_full_p) == ks["full_sha256"]
    assert sha(k_act_p) == ks["active_sha256"]
    assert sha(c_full_p) == cs["full_sha256"]
    assert sha(c_act_p) == cs["active_sha256"]

    active_idx = np.load(args.w2_dataset / "test_w2_active_idx.npy", allow_pickle=False).astype(np.int64)
    inact = np.ones(19858, dtype=bool)
    inact[active_idx] = False

    k_full = np.load(k_full_p, allow_pickle=False)
    k_act = np.load(k_act_p, allow_pickle=False)
    c_full = np.load(c_full_p, allow_pickle=False)
    c_act = np.load(c_act_p, allow_pickle=False)

    assert k_full.shape == (19858, 15) and c_full.shape == (19858, 15)
    assert np.array_equal(k_full[active_idx], k_act) and np.isfinite(k_act).all() and np.isnan(k_full[inact]).all()
    assert np.array_equal(c_full[active_idx], c_act) and np.isfinite(c_act).all() and np.isnan(c_full[inact]).all()

    merged = np.concatenate([k_full, c_full], axis=1).astype(np.float32)
    merged_act = merged[active_idx]
    assert merged.shape == (19858, 30)
    assert int(np.isfinite(merged).sum()) == len(active_idx) * 30
    assert int(np.isnan(merged).sum()) == (19858 - len(active_idx)) * 30
    assert int(np.isinf(merged).sum()) == 0

    dev_w2 = np.load(args.dev_w2, allow_pickle=False)
    dev_fin = dev_w2[np.isfinite(dev_w2)]
    dev_0_15 = dev_w2[:, :15][np.isfinite(dev_w2[:, :15])]
    dev_15_30 = dev_w2[:, 15:][np.isfinite(dev_w2[:, 15:])]

    args.output.mkdir(parents=True, exist_ok=True)
    out_npy = args.output / "p2_test_w2_top30_scores_19858x30.npy"
    np.save(out_npy, merged, allow_pickle=False)

    summary = {
        "complete": True,
        "output_path": str(out_npy),
        "output_sha256": sha(out_npy),
        "shape": list(merged.shape),
        "active_queries": int(len(active_idx)),
        "finite_cells": int(np.isfinite(merged).sum()),
        "nan_cells": int(np.isnan(merged).sum()),
        "inf_cells": 0,
        "kaggle_cols_0_15": {"sha256": ks["full_sha256"], "mean": float(k_act.mean()), "std": float(k_act.std())},
        "colab_cols_15_30": {"sha256": cs["full_sha256"], "mean": float(c_act.mean()), "std": float(c_act.std())},
        "test_all_30": {"mean": float(merged_act.mean()), "std": float(merged_act.std()), "min": float(merged_act.min()), "max": float(merged_act.max())},
        "dev_reference": {
            "all_30": {"mean": float(dev_fin.mean()), "std": float(dev_fin.std())},
            "cols_0_15": {"mean": float(dev_0_15.mean()), "std": float(dev_0_15.std())},
            "cols_15_30": {"mean": float(dev_15_30.mean()), "std": float(dev_15_30.std())},
        },
        "w2_manifest_sha256": ks["w2_manifest_sha256"],
        "weights_sha256": ks["weights_sha256"],
    }
    (args.output / "merge_summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
