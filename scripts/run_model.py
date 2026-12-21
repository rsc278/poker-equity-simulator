"""Run the EV model with the base-case assumptions (v1) and a few what-ifs.

Writes results/opening_ranges.csv (per hand and seat: EV at the recommended size, open or fold, the
hand's own best size, the reply to a big-blind 3-bet, and all-in equity vs 1/2/3/5 random hands),
results/sensitivity.csv and results/model.md."""
import dataclasses as dc
import pathlib
import sys

import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from poker_quant.config import OPENERS, Config  # noqa: E402
from poker_quant.hands import CLASSES, n_combos  # noqa: E402
from poker_quant.model import hand_ranking, optimise  # noqa: E402

E = np.load(ROOT / "data/equity_matrix.npy")
W = np.load(ROOT / "data/combo_weights.npy")
MW = np.load(ROOT / "data/multiway_random.npy")  # rows: equity vs 1, 2, 3, 5 random hands

SCENARIOS = {
    "Base case (v1)": {},
    "No rake": {"rake": 0.0},
    "Opponents defend 30% wider": "calls x1.3",
    "Opponents defend 30% tighter": "calls x0.7",
    "Worse postflop player (R -0.10)": {"realize_ip": 0.85, "realize_oop": 0.65},
}


def scenario_cfg(base, change):
    if isinstance(change, str):
        k = float(change.split("x")[1])
        return dc.replace(base, responses={o: {r: (t, c * k) for r, (t, c) in d.items()} for o, d in base.responses.items()})
    return dc.replace(base, **change)


if __name__ == "__main__":
    base = Config()
    res = optimise(base, E, W)
    ranking = hand_ranking(base, E, W)
    rows = []
    for k, h in enumerate(CLASSES):
        row = {"hand": h, "combos": n_combos(h), "strength_rank": ranking.index(h) + 1,
               **{f"eq_vs{n}": round(float(MW[i, k]), 4) for i, n in enumerate((1, 2, 3, 5))}}
        for p in OPENERS:
            r = res[p]
            row[f"{p}_ev_bb"] = round(float(r["ev"][k]), 3)
            row[f"{p}_open"] = int(r["range"][h])
            row[f"{p}_best_size_bb"] = max(r["evs"], key=lambda s: r["evs"][s][0][k])
            row[f"{p}_vs_bb_3bet"] = str(r["evs"][r["size"]][2]["BB"]["vs3bet"][k])
        rows.append(row)
    pd.DataFrame(rows).to_csv(ROOT / "results/opening_ranges.csv", index=False)

    lines = ["# Model output (base case)", "", "Model-internal values: bb/100 is the EV the model assigns to its own "
             "strategy under its own assumptions, not a measured win rate.", "",
             "| Scenario | " + " | ".join(OPENERS) + " |", "|---" * (len(OPENERS) + 1) + "|"]
    sens = []
    for name, change in SCENARIOS.items():
        r = optimise(scenario_cfg(base, change), E, W)
        lines.append(f"| {name} | " + " | ".join(f"{r[p]['open_pct']:.1f}% @ {r[p]['size']:g}bb" for p in OPENERS) + " |")
        sens += [{"scenario": name, "position": p, "open_pct": round(r[p]["open_pct"], 2), "size_bb": r[p]["size"],
                  "model_bb100": round(r[p]["score"][r[p]["size"]], 2)} for p in OPENERS]
    pd.DataFrame(sens).to_csv(ROOT / "results/sensitivity.csv", index=False)
    lines += ["", "Model bb/100 at the recommended size (base case): " +
              ", ".join(f"{p} {res[p]['score'][res[p]['size']]:.1f}" for p in OPENERS)]
    (ROOT / "results/model.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
