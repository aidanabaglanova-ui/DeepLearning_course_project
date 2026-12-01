#!/usr/bin/env python3
"""Build ``results/lcc_fasd/released_metrics.{csv,md}`` from the released model cards.

The final LCC-FASD models are published as ONNX files with metadata in
``website/models/lcc_*.json`` (test metrics, threshold, best epoch, ONNX/PyTorch
parity check). This script turns those files into the results table, so the
reported numbers can be regenerated without the dataset or a GPU.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

ORDER = ["custom_cnn", "resnet18", "efficientnet_b0", "mobilenet_v3_large", "deit_tiny"]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--models-dir", type=Path, default=Path("website/models"))
    p.add_argument("--out", type=Path, default=Path("results/lcc_fasd"))
    a = p.parse_args()

    rows = []
    for meta_file in sorted(a.models_dir.glob("lcc_*.json")):
        meta = json.loads(meta_file.read_text())
        m = meta["test_metrics"]
        onnx = meta_file.with_suffix(".onnx")
        rows.append(
            {
                "model": meta["architecture"],
                "roc_auc": round(m["roc_auc"], 4),
                "apcer_%": round(100 * m["apcer"], 2),
                "bpcer_%": round(100 * m["bpcer"], 2),
                "acer_%": round(100 * m["acer"], 2),
                "accuracy_%": round(100 * m["accuracy"], 2),
                "n_test": m["n"],
                "threshold": round(meta["threshold"], 4),
                "best_epoch": meta["best_epoch"],
                "onnx_MB": round(onnx.stat().st_size / 1e6, 1) if onnx.exists() else None,
                "onnx_max_score_error": meta["max_score_error"],
            }
        )
    if not rows:
        raise SystemExit(f"No lcc_*.json files in {a.models_dir}")
    df = pd.DataFrame(rows)
    df["model"] = pd.Categorical(df["model"], ORDER, ordered=True)
    df = df.sort_values("model")
    a.out.mkdir(parents=True, exist_ok=True)
    df.to_csv(a.out / "released_metrics.csv", index=False)

    header = "| " + " | ".join(df.columns) + " |\n|" + "---|" * len(df.columns) + "\n"
    body = "".join(
        "| " + " | ".join(str(v) for v in r) + " |\n" for r in df.itertuples(index=False)
    )
    (a.out / "released_metrics.md").write_text(header + body)
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
