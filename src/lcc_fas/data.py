"""LCC-FASD split discovery, dataset and data loaders."""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from . import REAL, SPOOF

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
SPLIT_FOLDERS = {
    "train": "LCC_FASD_training",
    "val": "LCC_FASD_development",
    "test": "LCC_FASD_evaluation",
}
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

Sample = tuple[Path, int]


def find_dataset_root(base: str | Path) -> Path:
    """Return the folder that contains the three official LCC-FASD split folders.

    ``base`` may be that folder itself or any parent of it (for example the
    directory a ZIP archive was extracted into).
    """
    base = Path(base)
    if not base.exists():
        raise FileNotFoundError(f"Dataset folder does not exist: {base}")
    candidates = [base] + [p.parent for p in base.rglob(SPLIT_FOLDERS["train"]) if p.is_dir()]
    for root in candidates:
        if all((root / folder).is_dir() for folder in SPLIT_FOLDERS.values()):
            return root
    raise FileNotFoundError(
        f"Expected folders {sorted(SPLIT_FOLDERS.values())} below {base}. "
        "See README.md, section 'Data'."
    )


def _image_files(folder: Path) -> list[Path]:
    return sorted(
        p for p in folder.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    )


def label_from_filename(name: str) -> int | None:
    """Infer the label from an LCC-FASD file name (``real_*``/``spoof_*``)."""
    lowered = name.lower()
    if lowered.startswith("real"):
        return REAL
    if lowered.startswith("spoof"):
        return SPOOF
    return None


def collect_split(root: str | Path, split: str) -> list[Sample]:
    """List ``(path, label)`` pairs of one split.

    Images are read from ``real/`` and ``spoof/`` sub-folders, and image files
    placed directly in the split folder are labelled from their file name.
    """
    if split not in SPLIT_FOLDERS:
        raise ValueError(f"split must be one of {list(SPLIT_FOLDERS)}")
    folder = Path(root) / SPLIT_FOLDERS[split]
    if not folder.is_dir():
        raise FileNotFoundError(f"Missing {split} directory: {folder}")
    rows: list[Sample] = []
    for class_name, label in (("real", REAL), ("spoof", SPOOF)):
        class_dir = folder / class_name
        if class_dir.is_dir():
            rows.extend((p, label) for p in _image_files(class_dir))
    for path in sorted(folder.iterdir()):
        if not path.is_file() or path.suffix.lower() not in IMAGE_EXTENSIONS:
            continue
        label = label_from_filename(path.name)
        if label is None:
            raise ValueError(f"Cannot infer {split} label from file name: {path.name}")
        rows.append((path, label))
    counts = Counter(label for _, label in rows)
    if counts[REAL] == 0 or counts[SPOOF] == 0:
        raise ValueError(f"{split}: both real and spoof images are required, found {dict(counts)}")
    return rows


def collect_splits(root: str | Path) -> dict[str, list[Sample]]:
    """Collect all three splits and check that no file appears in two of them."""
    splits = {name: collect_split(root, name) for name in SPLIT_FOLDERS}
    paths = [str(p.resolve()) for rows in splits.values() for p, _ in rows]
    if len(paths) != len(set(paths)):
        raise ValueError("The same image file appears in more than one split")
    return splits


def split_counts(splits: dict[str, list[Sample]]) -> list[dict[str, int | str]]:
    """Return one row per split with real/spoof/total counts."""
    table = []
    for name, rows in splits.items():
        counts = Counter(label for _, label in rows)
        table.append(
            {"split": name, "real": counts[REAL], "spoof": counts[SPOOF], "total": len(rows)}
        )
    return table


def build_transform(image_size: int = 224, train: bool = False) -> transforms.Compose:
    """Resize the full image, optionally augment, and apply ImageNet normalisation."""
    ops: list[object] = [transforms.Resize((image_size, image_size))]
    if train:
        ops += [
            transforms.RandomHorizontalFlip(),
            transforms.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.1),
        ]
    ops += [transforms.ToTensor(), transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD)]
    return transforms.Compose(ops)


class FASImages(Dataset):
    """Images with binary labels (0 = real, 1 = spoof)."""

    def __init__(self, rows: Sequence[Sample], image_size: int = 224, train: bool = False):
        self.rows = list(rows)
        self.transform = build_transform(image_size, train)

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        path, label = self.rows[index]
        with Image.open(path) as image:
            x = self.transform(image.convert("RGB"))
        return x, torch.tensor(label, dtype=torch.float32)


def make_loaders(
    splits: dict[str, list[Sample]],
    batch_size: int,
    image_size: int = 224,
    num_workers: int = 2,
    seed: int = 42,
) -> dict[str, DataLoader]:
    """Create loaders; only the training loader is shuffled (with a seeded generator)."""
    from .utils import seed_worker

    loaders = {}
    for name, rows in splits.items():
        train = name == "train"
        generator = torch.Generator().manual_seed(seed)
        loaders[name] = DataLoader(
            FASImages(rows, image_size, train=train),
            batch_size=batch_size,
            shuffle=train,
            num_workers=num_workers,
            pin_memory=torch.cuda.is_available(),
            persistent_workers=num_workers > 0,
            worker_init_fn=seed_worker,
            generator=generator,
        )
    return loaders
