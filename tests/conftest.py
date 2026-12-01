import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))


@pytest.fixture
def sample_root(tmp_path: Path) -> Path:
    """A synthetic dataset with the LCC-FASD folder layout."""
    from make_sample_data import make_sample_dataset

    return make_sample_dataset(tmp_path / "sample")
