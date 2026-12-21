"""Figures for the README: range grids, the agreement summary and the sensitivity of range width.
Reads results/validation.json and results/sensitivity.csv, so run validate_ranges.py and run_model.py first."""
import json
import pathlib
import sys

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from poker_quant import validate as V  # noqa: E402
from poker_quant.config import OPENERS, Config  # noqa: E402
from poker_quant.hands import CLASSES, grid_pos  # noqa: E402
from poker_quant.model import optimise  # noqa: E402

INK, INK2, SURFACE = "#191919", "#666666", "#ffffff"
BLUE = LinearSegmentedColormap.from_list("seq", ["#f4f8fd", "#9dc8f7", "#257de0", "#0f4a96"])
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "text.color": INK,
                     "axes.edgecolor": INK2, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2})


def grid(ax, rng, title):
    M = np.zeros((13, 13))
    for h in CLASSES:
        M[grid_pos(h)] = rng[h]
    ax.imshow(M, cmap=BLUE, vmin=0, vmax=1)
    for h in CLASSES:
        r, c = grid_pos(h)
        ax.text(c, r, h, ha="center", va="center", fontsize=5.2, color=SURFACE if M[r, c] > 0.55 else INK)
    ax.set_xticks(np.arange(-.5, 13), minor=True)
    ax.set_yticks(np.arange(-.5, 13), minor=True)
    ax.grid(which="minor", color=SURFACE, linewidth=1)
    ax.tick_params(which="both", length=0, labelbottom=False, labelleft=False)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_title(title, fontsize=8.5, loc="left")


if __name__ == "__main__":
    E, W = np.load(ROOT / "data/equity_matrix.npy"), np.load(ROOT / "data/combo_weights.npy")
    model = optimise(Config(), E, W)
    charts = V.load_charts(ROOT / "data/benchmarks/charts.json")
    df = pd.read_csv(ROOT / "data/pluribus_decisions.csv")
    rfi = df[(df.kind == "rfi") & (df.split == "test")]
    fig, axes = plt.subplots(2, 3, figsize=(9, 6.4))
    for row, pos in enumerate(["UTG", "BTN"]):
        meas = V.empirical_rfi(rfi[rfi.pos == pos])[0]
        for ax, (name, rng) in zip(axes[row], [("Model (v1)", model[pos]["range"]), ("Chart (gtomax)", charts["gtomax"][pos]),
                                               ("Measured (held-out)", meas)]):
            grid(ax, rng, f"{pos}: {name}, {V.width(rng):.0f}% of hands")
    fig.text(0.01, 0.005, "Shade = how often the hand is opened (white never, dark blue always). "
             "Suited hands above the diagonal, offsuit below.", color=INK2, fontsize=8)
    fig.tight_layout(rect=(0, 0.02, 1, 1))
    fig.savefig(ROOT / "docs/img/ranges.png", dpi=170)

    v = json.load(open(ROOT / "results/validation.json"))
    mean = lambda t: np.mean([t[p]["jaccard"] for p in OPENERS])  # noqa: E731
    panels = [
        ("A. vs published chart (gtomax)", [
            ("Equity vs random, told true width", v["A"]["baseline_equity_rank_at_true_width_vs_gtomax"]),
            ("Model, held-out seat (LOPO refit)", v["A"]["lopo_refit_vs_gtomax"]),
            ("Model v1 (in-sample)", v["A"]["v1_vs_gtomax (in-sample)"]),
            ("Model order only, told true width", v["A"]["v1_order_only_vs_gtomax"]),
            ("Second chart vs gtomax (reference)", v["A"]["chart_vs_chart (gtomax vs rangedrill)"])]),
        ("B. vs measured play, held-out sessions", [
            ("Equity vs random, told true width", v["B"]["baseline_equity_rank_at_true_width"]),
            ("Model, frozen, fitted opponents", v["B"]["B1_frozen_vs_heldout_all_players"]),
            ("Model order only, told true width", v["B"]["B1_order_only_vs_heldout_all_players"]),
            ("Train vs test sessions (noise ceiling)", v["B"]["noise_ceiling_train_vs_test_sessions"])]),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.2), sharex=True)
    for ax, (title, items) in zip(axes, panels):
        labels = [k for k, _ in items]
        vals = [mean(t) for _, t in items]
        colors = ["#b6d5f8" if ("reference" in k or "ceiling" in k or "Equity" in k) else "#257de0" for k in labels]
        ax.barh(range(len(vals)), vals, color=colors, height=0.6)
        for i, x in enumerate(vals):
            ax.text(x + 0.01, i, f"{x:.2f}", va="center", fontsize=8, color=INK)
        ax.set_yticks(range(len(vals)), labels, fontsize=8)
        ax.invert_yaxis()
        ax.set_xlim(0, 1.05)
        ax.set_title(title, fontsize=9, loc="left")
        ax.xaxis.grid(True, color="#e6e6e6")
        ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    axes[0].set_xlabel("Mean weighted Jaccard over 5 seats (1 = identical ranges)")
    axes[1].set_xlabel("Mean weighted Jaccard over 5 seats")
    fig.tight_layout()
    fig.savefig(ROOT / "docs/img/agreement.png", dpi=170)

    sens = pd.read_csv(ROOT / "results/sensitivity.csv")
    series = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"]  # validated categorical order
    markers = ["o", "s", "^", "D", "v"]
    fig, ax = plt.subplots(figsize=(8.5, 4))
    for i, (name, g) in enumerate(sens.groupby("scenario", sort=False)):
        g = g.set_index("position").loc[OPENERS]
        ax.plot(range(len(OPENERS)), g.open_pct, color=series[i], lw=2, marker=markers[i], ms=6,
                markeredgecolor=SURFACE, label=name)
        ax.text(len(OPENERS) - 1 + 0.12, g.open_pct.iloc[-1], name, va="center", fontsize=8, color=INK)
    ax.set_xticks(range(len(OPENERS)), OPENERS)
    ax.set_xlim(-0.2, len(OPENERS) + 1.6)
    ax.set_ylim(0, 105)
    ax.set_ylabel("Hands opened (% of combos)")
    ax.set_title("Model range width under one changed assumption at a time", fontsize=9, loc="left")
    ax.yaxis.grid(True, color="#e6e6e6")
    ax.set_axisbelow(True)
    for s_ in ("top", "right"):
        ax.spines[s_].set_visible(False)
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    fig.tight_layout()
    fig.savefig(ROOT / "docs/img/sensitivity.png", dpi=170)
    print("ok")
