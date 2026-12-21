import pathlib
import sys

import numpy as np
import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


@pytest.fixture(scope="session")
def tables():
    return np.load(ROOT / "data/equity_matrix.npy"), np.load(ROOT / "data/combo_weights.npy")
