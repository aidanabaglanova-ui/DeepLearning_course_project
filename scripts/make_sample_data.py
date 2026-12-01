#!/usr/bin/env python3
"""Create a tiny *synthetic* dataset with the LCC-FASD folder layout.

The images are random textures, not faces: "real" images are smooth and
"spoof" images carry a periodic moire-like pattern, so a model can learn
something in a few seconds. Use it to check that the pipeline runs end to end
(``make smoke``) and in the unit tests. It says nothing about real performance.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from PIL import Image

SPLITS = {"LCC_FASD_training": 24, "LCC_FASD_development": 12, "LCC_FASD_evaluation": 12}


def synthetic_image(rng: np.random.Generator, spoof: bool, size: int = 96) -> Image.Image:
    """Return one RGB image; spoof images contain a high-frequency stripe pattern."""
    base = rng.normal(128, 20, (size, size, 3))
    if spoof:
        yy, xx = np.mgrid[0:size, 0:size]
        period = rng.uniform(3, 6)
        base += 40 * np.sin(2 * np.pi * (xx + yy) / period)[..., None]
    return Image.fromarray(np.clip(base, 0, 255).astype(np.uint8))


def make_sample_dataset(out: Path, seed: int = 42, spoof_ratio: float = 0.75) -> Path:
    """Write ``real_*.png`` / ``spoof_*.png`` files into the three split folders."""
    rng = np.random.default_rng(seed)
    for folder, n in SPLITS.items():
        split_dir = out / folder
        split_dir.mkdir(parents=True, exist_ok=True)
        n_spoof = round(n * spoof_ratio)
        for i in range(n):
            spoof = i < n_spoof
            name = f"{'spoof' if spoof else 'real'}_{i:03d}.png"
            synthetic_image(rng, spoof).save(split_dir / name)
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=Path("data/sample_lcc_fasd"))
    p.add_argument("--seed", type=int, default=42)
    a = p.parse_args()
    make_sample_dataset(a.out, a.seed)
    print(f"Synthetic sample dataset written to {a.out}")


if __name__ == "__main__":
    main()
