#!/usr/bin/env python3
"""Download and/or unpack LCC-FASD into ``data/LCC_FASD`` and check its layout.

LCC-FASD is not redistributed in this repository. Get the archive from the
dataset authors (Timoshenko et al., 2019) and then use one of:

    python scripts/download_data.py --zip /path/to/LCC_FASD.zip
    python scripts/download_data.py --url "https://<direct link to LCC_FASD.zip>"
    LCC_FASD_URL="https://..." python scripts/download_data.py

After extraction the script prints the number of real and spoof images per split.
"""

from __future__ import annotations

import argparse
import os
import shutil
import sys
import urllib.request
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from lcc_fas.data import collect_splits, find_dataset_root, split_counts  # noqa: E402


def safe_extract(archive: Path, dest: Path) -> None:
    """Extract a ZIP file, refusing entries that would be written outside ``dest``."""
    dest = dest.resolve()
    with zipfile.ZipFile(archive) as zf:
        for info in zf.infolist():
            target = (dest / info.filename).resolve()
            if not target.is_relative_to(dest):
                raise ValueError(f"Unsafe path in archive: {info.filename}")
        zf.extractall(dest)


def download(url: str, target: Path) -> Path:
    print(f"Downloading {url} -> {target}")
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(".part")
    with urllib.request.urlopen(url) as response, tmp.open("wb") as fh:
        shutil.copyfileobj(response, fh)
    tmp.replace(target)
    return target


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--zip", type=Path, help="local LCC_FASD.zip")
    p.add_argument("--url", default=os.environ.get("LCC_FASD_URL"), help="direct download URL")
    p.add_argument("--out", type=Path, default=Path("data/LCC_FASD"))
    a = p.parse_args()

    if a.out.exists() and any(a.out.iterdir()):
        print(f"{a.out} already exists; checking it")
    else:
        archive = a.zip
        if archive is None:
            if not a.url:
                p.error(
                    "LCC-FASD is not public in this repo: pass --zip, --url or set LCC_FASD_URL"
                )
            archive = download(a.url, Path("data/LCC_FASD.zip"))
        if not archive.is_file():
            p.error(f"Archive not found: {archive}")
        a.out.mkdir(parents=True, exist_ok=True)
        print(f"Extracting {archive} -> {a.out}")
        safe_extract(archive, a.out)

    root = find_dataset_root(a.out)
    for row in split_counts(collect_splits(root)):
        print(
            f"{row['split']:>5}: real={row['real']:>5} spoof={row['spoof']:>5} total={row['total']}"
        )
    print(f"Dataset ready. Use data_root: {root}")


if __name__ == "__main__":
    main()
