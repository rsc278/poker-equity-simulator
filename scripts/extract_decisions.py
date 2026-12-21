"""Turn the Pluribus hand histories into one row per preflop decision -> data/pluribus_decisions.csv.

Also fixes the train/test split once, by session, so every later step uses the same held-out hands.
"""
import pathlib
import sys

import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from poker_quant.handhistory import load_dir  # noqa: E402

TEST_SHARE, SEED = 0.3, 0

if __name__ == "__main__":
    df = pd.DataFrame(load_dir(ROOT / "data/handhistories/phh-dataset/data/pluribus"))
    df["session"] = df.hand_id.str.split("/").str[0]
    sessions = sorted(df.session.unique())
    rng = np.random.default_rng(SEED)
    test = set(rng.choice(sessions, size=round(len(sessions) * TEST_SHARE), replace=False))
    df["split"] = np.where(df.session.isin(test), "test", "train")
    df.to_csv(ROOT / "data/pluribus_decisions.csv", index=False)
    print(df.groupby(["split", "kind"]).size())
    print(f"{df.hand_id.nunique()} hands, {len(sessions)} sessions ({len(test)} held out)")
