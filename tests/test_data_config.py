from pathlib import Path

import pytest
import torch

from lcc_fas import REAL, SPOOF
from lcc_fas.config import Config, load_config
from lcc_fas.data import (
    FASImages,
    collect_split,
    collect_splits,
    find_dataset_root,
    label_from_filename,
    split_counts,
)

ROOT = Path(__file__).resolve().parents[1]


def test_label_from_filename():
    assert label_from_filename("real_001.png") == REAL
    assert label_from_filename("SPOOF_x.jpg") == SPOOF
    assert label_from_filename("other.jpg") is None


def test_find_root_from_parent_folder(sample_root: Path):
    assert find_dataset_root(sample_root.parent) == sample_root


def test_collect_splits_counts(sample_root: Path):
    counts = {r["split"]: r for r in split_counts(collect_splits(sample_root))}
    assert counts["train"]["total"] == 24
    assert counts["train"]["spoof"] == 18 and counts["train"]["real"] == 6


def test_class_subfolders_are_supported(tmp_path: Path, sample_root: Path):
    split = tmp_path / "LCC_FASD_training"
    for cls in ("real", "spoof"):
        (split / cls).mkdir(parents=True)
    src = sample_root / "LCC_FASD_training"
    (split / "real" / "a.png").write_bytes((src / "real_023.png").read_bytes())
    (split / "spoof" / "b.png").write_bytes((src / "spoof_000.png").read_bytes())
    rows = collect_split(tmp_path, "train")
    assert sorted(label for _, label in rows) == [REAL, SPOOF]


def test_unlabelled_file_raises(sample_root: Path):
    (sample_root / "LCC_FASD_training" / "unknown.png").write_bytes(b"")
    with pytest.raises(ValueError, match="Cannot infer"):
        collect_split(sample_root, "train")


def test_dataset_item(sample_root: Path):
    rows = collect_split(sample_root, "val")
    x, y = FASImages(rows, image_size=64)[0]
    assert x.shape == (3, 64, 64)
    assert y.dtype == torch.float32


def test_config_files_load_and_hash_is_stable():
    cfg = load_config(ROOT / "configs" / "lcc_fasd.yaml")
    assert cfg.seed == 42 and cfg.learning_rate == 2e-4 and cfg.epochs == 15
    assert cfg.config_id() == load_config(ROOT / "configs" / "lcc_fasd.yaml").config_id()
    assert cfg.config_id() != load_config(ROOT / "configs" / "lcc_fasd.yaml", seed=1).config_id()
    load_config(ROOT / "configs" / "smoke.yaml")


def test_config_validation():
    with pytest.raises(ValueError):
        Config(models=["vgg16"])
    with pytest.raises(ValueError):
        Config(loss="mse")
