"""Step 1 (optional, about 1 minute on 4 cores): Monte Carlo equity tables, cached in data/.
The repo ships the cached .npy files, so you only need this to regenerate them."""
import pathlib
import sys
import time

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from poker_quant.equity import combo_weight_matrix, equity_matrix, multiway_vs_random  # noqa: E402

if __name__ == "__main__":
    t = time.time()
    np.save(ROOT / "data/equity_matrix.npy", equity_matrix(iters=20000))
    np.save(ROOT / "data/combo_weights.npy", combo_weight_matrix())
    np.save(ROOT / "data/multiway_random.npy", np.stack([multiway_vs_random(n, iters=20000) for n in (1, 2, 3, 5)]))
    print(f"done in {time.time() - t:.0f} s")
