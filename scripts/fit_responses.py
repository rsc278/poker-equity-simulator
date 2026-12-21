"""Step 2: fit the opponent-response model on training sessions and score it on held-out sessions.

Writes data/fitted_responses.json (used by validate_ranges.py) and results/responses.md.
"""
import json
import pathlib
import sys

import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from poker_quant import responses as R  # noqa: E402
from poker_quant.config import V1_RESPONSES, Config  # noqa: E402
from poker_quant.hands import n_combos  # noqa: E402
from poker_quant.model import hand_ranking  # noqa: E402


def profile_ci(train, e_hat, ll_hat, grid):
    """95% profile-likelihood interval for the shared elasticity e (LR statistic < 3.84)."""
    inside = [e for e in grid if 2 * (ll_hat - R.fit(train, elasticity=e)[2]) < 3.84]
    return (min(inside), max(inside)) if inside else (e_hat, e_hat)


def percentile_in_ranking(ranking):
    """Class -> % of combos ranked at or above it (0 = best hand)."""
    out, acc = {}, 0.0
    for h in ranking:
        acc += n_combos(h)
        out[h] = 100 * acc / 1326
    return out


if __name__ == "__main__":
    df = pd.read_csv(ROOT / "data/pluribus_decisions.csv")
    resp = df[df.kind == "response"]
    train, test = resp[resp.split == "train"], resp[resp.split == "test"]

    table, e, ll = R.fit(train)
    table0, _, _ = R.fit(train, elasticity=0.0)
    lo, hi = profile_ci(train, e, ll, np.round(np.arange(0.0, 2.51, 0.1), 2))
    models = {
        "Pooled rates (no position info)": (R.pooled_table(train), 0.0),
        "v1 hand-set guesses": (V1_RESPONSES, 1.0),
        "Fitted per seat pair, no size effect": (table0, 0.0),
        "Fitted per seat pair + call elasticity": (table, e),
    }
    scores = {k: {"train": R.log_loss(train, R.predict(train, t, x)), "test": R.log_loss(test, R.predict(test, t, x))}
              for k, (t, x) in models.items()}

    # Calibration on held-out sessions, per cell.
    p = R.predict(test, table, e)
    calib = []
    for (o, r), g in test.assign(pf=p[:, 0], pc=p[:, 1], p3=p[:, 2]).groupby(["opener", "pos"]):
        calib.append({"opener": o, "responder": r, "n": len(g),
                      "pred_3bet": g.p3.mean(), "obs_3bet": (g.action == "3bet").mean(),
                      "pred_call": g.pc.mean(), "obs_call": (g.action == "call").mean()})
    calib = pd.DataFrame(calib)

    # Range-shape check (all sessions, hole cards are known): the EV model assumes 3-bets are
    # 75% the very best hands and flats sit just below them. Where do the observed hands fall?
    E, W = np.load(ROOT / "data/equity_matrix.npy"), np.load(ROOT / "data/combo_weights.npy")
    pct = percentile_in_ranking(hand_ranking(Config(), E, W))
    shape = []
    for (o, r), g in resp.groupby(["opener", "pos"]):
        t = (g.action == "3bet").mean() * 100
        c = (g.action == "call").mean() * 100
        p3 = g[g.action == "3bet"].cls.map(pct)
        pc = g[g.action == "call"].cls.map(pct)
        shape.append({"cell": f"{o} vs {r}", "3bet_in_top_t": float((p3 <= t).mean()),
                      "call_in_band": float(((pc > 0.75 * t) & (pc <= 0.75 * t + c)).mean())})
    shape = pd.DataFrame(shape)

    out = {"responses": table, "call_elasticity": e, "elasticity_ci95": [lo, hi],
           "log_loss": scores, "n_train": len(train), "n_test": len(test),
           "calibration": calib.round(4).to_dict("records"), "range_shape": shape.round(3).to_dict("records")}
    json.dump(out, open(ROOT / "data/fitted_responses.json", "w"), indent=1)

    lines = ["# Opponent responses fitted from hand histories", "",
             f"Data: 10,000 Pluribus hands (6-max, 100bb, no rake). {len(train):,} train / {len(test):,} held-out "
             "response decisions, split by session.", "",
             "## Held-out log loss (nats per decision, lower is better)", "",
             "| Model | Train | Held-out |", "|---|---|---|"]
    lines += [f"| {k} | {v['train']:.4f} | {v['test']:.4f} |" for k, v in scores.items()]
    lines += ["", f"Fitted call elasticity e = {e:.2f} (95% profile CI {lo:.1f} to {hi:.1f}).", "",
              "## Fitted rates at the reference size (% of decisions: 3-bet / flat)", "",
              "| Opener | " + " | ".join(["HJ", "CO", "BTN", "SB", "BB"]) + " |", "|---" * 6 + "|"]
    for o, row in table.items():
        cells = [f"{row[r][0]:.1f} / {row[r][1]:.1f}" if r in row else "" for r in ["HJ", "CO", "BTN", "SB", "BB"]]
        lines.append(f"| {o} | " + " | ".join(cells) + " |")
    lines += ["", "## Held-out calibration (fitted model)", "", calib.round(3).to_markdown(index=False), "",
              "## Range shape vs the model's assumption", "",
              "Share of observed 3-bets that are inside the top t% of hands (t = that seat's 3-bet rate; the model "
              "assumes 75%), and share of flats inside the model's calling band.", "",
              shape.round(3).to_markdown(index=False),
              "", f"Mean: 3-bets in top t% = {shape['3bet_in_top_t'].mean():.2f}, "
              f"flats in band = {shape['call_in_band'].mean():.2f}."]
    (ROOT / "results/responses.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
