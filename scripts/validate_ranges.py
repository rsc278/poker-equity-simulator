"""Step 3: how well do the model's opening ranges agree with independent benchmarks?

Two benchmark families, each with an honest out-of-sample protocol:

A. Published charts (raked games). The v1 realization parameters were hand-tuned while looking at
   published solver ranges, so v1-vs-charts is IN-SAMPLE. The held-out test is leave-one-position-out:
   refit the three realization parameters on four seats (against the gtomax chart), score the fifth.

B. Pluribus's measured play (10,000 hands, no rake). The model is run in the matching environment:
   rake 0 and opponent responses fitted on TRAINING sessions. It is then scored against opening
   frequencies measured on HELD-OUT sessions. B1 changes nothing else (no tuning on Pluribus ranges);
   B2 also refits realization leave-one-position-out on training sessions.

Each comparison is also split into WIDTH (how many hands to open: the EV > 0 cut-off) and ORDER (which
hands first): "order only" opens the model's top hands by EV, cut at the benchmark's true width.

Writes results/validation.json and results/validation.md.
"""
import dataclasses as dc
import itertools
import json
import pathlib
import sys

import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from poker_quant import validate as V  # noqa: E402
from poker_quant.config import OPENERS, Config  # noqa: E402
from poker_quant.model import optimise  # noqa: E402

GRID = {"realize_ip": np.arange(0.60, 1.151, 0.05), "realize_oop": np.arange(0.45, 0.951, 0.05),
        "realize_equity_slope": np.arange(0.0, 0.801, 0.2)}

E = np.load(ROOT / "data/equity_matrix.npy")
W = np.load(ROOT / "data/combo_weights.npy")


def ranges(cfg, with_ev=False):
    res = optimise(cfg, E, W)
    out = ({p: res[p]["range"] for p in OPENERS}, {p: res[p]["size"] for p in OPENERS})
    return out + ({p: res[p]["ev"] for p in OPENERS},) if with_ev else out


def grid_ranges(base):
    """Model ranges at every realization setting on the grid (in-position R >= out-of-position R)."""
    out = []
    for vals in itertools.product(*GRID.values()):
        params = {k: float(round(v, 3)) for k, v in zip(GRID, vals)}
        if params["realize_ip"] >= params["realize_oop"]:
            out.append((params, ranges(dc.replace(base, **params))[0]))
    return out


def lopo(base, fit_targets, test_targets):
    """Leave-one-position-out: for each seat, pick the grid point that best matches the other four
    seats' fit_targets, then score that seat against test_targets."""
    grid = grid_ranges(base)
    held, params = {}, {}
    for p in OPENERS:
        others = [q for q in OPENERS if q != p]
        best_params, best_r = max(grid, key=lambda g: np.mean([V.jaccard(g[1][q], fit_targets[q]) for q in others]))
        held[p] = best_r[p]
        params[p] = best_params
    return held, params


def order_only(evs, targets):
    """Model's own hand order (EV at the recommended size), cut at each target's true width."""
    return {p: V.top_by_score(evs[p], V.width(targets[p])) for p in OPENERS}


def score_table(model, targets, positions=OPENERS):
    return {p: {"jaccard": V.jaccard(model[p], targets[p]), "agree": V.combo_agreement(model[p], targets[p]),
                "model_pct": V.width(model[p]), "target_pct": V.width(targets[p])} for p in positions}


def equity_baseline(targets):
    """Naive baseline: rank hands by equity vs a random hand, open exactly the target's width."""
    eq = E.mean(axis=1)
    return {p: V.top_by_score(eq, V.width(targets[p])) for p in targets}


if __name__ == "__main__":
    charts = V.load_charts(ROOT / "data/benchmarks/charts.json")
    fitted = json.load(open(ROOT / "data/fitted_responses.json"))
    v1 = Config()
    out = {}

    # ---------- A. Published charts ----------
    gto, rd = charts["gtomax"], charts["rangedrill"]
    v1_r, v1_s, v1_ev = ranges(v1, with_ev=True)
    a2_r, a2_params = lopo(v1, gto, gto)
    out["A"] = {
        "v1_vs_gtomax (in-sample)": score_table(v1_r, gto),
        "v1_vs_rangedrill (in-sample)": score_table(v1_r, rd),
        "v1_order_only_vs_gtomax": score_table(order_only(v1_ev, gto), gto),
        "lopo_refit_vs_gtomax": score_table(a2_r, gto),
        "lopo_refit_vs_rangedrill": score_table(a2_r, rd),
        "baseline_equity_rank_at_true_width_vs_gtomax": score_table(equity_baseline(gto), gto),
        "chart_vs_chart (gtomax vs rangedrill)": score_table(rd, gto),
        "lopo_params": a2_params, "sizes": {"v1": v1_s},
    }

    # ---------- B. Pluribus, measured ----------
    df = pd.read_csv(ROOT / "data/pluribus_decisions.csv")
    rfi = df[df.kind == "rfi"]
    meas = {s: {p: V.empirical_rfi(rfi[(rfi.split == s) & (rfi.pos == p)])[0] for p in OPENERS} for s in ("train", "test")}
    plur = {p: V.empirical_rfi(rfi[(rfi.split == "test") & (rfi.pos == p) & (rfi.player == "Pluribus")])[0]
            for p in OPENERS}
    env = dc.replace(v1, rake=0.0, responses={o: {r: tuple(x) for r, x in d.items()} for o, d in fitted["responses"].items()},
                     call_elasticity=fitted["call_elasticity"])
    b1_r, b1_s, b1_ev = ranges(env, with_ev=True)
    b2_r, b2_params = lopo(env, meas["train"], meas["test"])
    test_rfi = rfi[rfi.split == "test"]

    def acc(model):
        return {p: V.decision_accuracy(model[p], test_rfi[test_rfi.pos == p]) for p in OPENERS}

    always_fold = {p: {h: 0.0 for h in model} for p, model in b1_r.items()}
    out["B"] = {
        "B1_frozen_vs_heldout_all_players": score_table(b1_r, meas["test"]),
        "B1_frozen_vs_heldout_pluribus_only": score_table(b1_r, plur),
        "B1_order_only_vs_heldout_all_players": score_table(order_only(b1_ev, meas["test"]), meas["test"]),
        "B2_lopo_refit_vs_heldout_all_players": score_table(b2_r, meas["test"]),
        "baseline_equity_rank_at_true_width": score_table(equity_baseline(meas["test"]), meas["test"]),
        "noise_ceiling_train_vs_test_sessions": score_table(meas["train"], meas["test"]),
        "v1_as_shipped_vs_heldout": score_table(v1_r, meas["test"]),
        "accuracy": {"always fold": acc(always_fold), "v1 as shipped": acc(v1_r), "B1 frozen": acc(b1_r),
                     "B2 refit": acc(b2_r), "gtomax chart": acc(gto), "train-session frequencies": acc(meas["train"])},
        "lopo_params": b2_params, "sizes": {"B1": b1_s},
        "n_test_rfi": {p: int((test_rfi.pos == p).sum()) for p in OPENERS},
    }

    # Fragility check: fitted (no-rake, elite) responses dropped into the raked game with v1 realization.
    frag_r, frag_s = ranges(dc.replace(env, rake=v1.rake))
    out["fragility_fitted_responses_with_rake_vs_gtomax"] = {"scores": score_table(frag_r, gto), "sizes": frag_s}

    json.dump(out, open(ROOT / "results/validation.json", "w"), indent=1, default=float)

    # ---------- Markdown report ----------
    def row(name, tab, key="jaccard", pos=OPENERS, width=False):
        cells = [f"{tab[p][key]:.2f}" + (f" ({tab[p]['model_pct']:.0f}%)" if width else "") if p in tab else "" for p in pos]
        mean = np.mean([tab[p][key] for p in pos if p in tab])
        return f"| {name} | " + " | ".join(cells) + f" | {mean:.2f} |"

    head = "| | " + " | ".join(OPENERS) + " | Mean |\n|---" + "|---" * (len(OPENERS) + 1) + "|"
    A, B = out["A"], out["B"]
    L = ["# Validation of opening ranges", "",
         "Metric: weighted Jaccard overlap of opening ranges (combos in both / combos in either; 1 = identical). "
         "Model width (% of hands opened) in brackets. 'Refit (LOPO)' rows are leave-one-position-out: each "
         "seat's number comes from parameters fitted on the other four seats.", "",
         "## A. Published charts (raked games)", "",
         "Target widths, gtomax: " + ", ".join(f"{p} {A['chart_vs_chart (gtomax vs rangedrill)'][p]['target_pct']:.1f}%" for p in OPENERS), "",
         head,
         row("v1 as shipped vs gtomax (in-sample: tuned with charts in view)", A["v1_vs_gtomax (in-sample)"], width=True),
         row("v1 as shipped vs rangedrill (in-sample)", A["v1_vs_rangedrill (in-sample)"]),
         row("v1 order only (told the true width) vs gtomax", A["v1_order_only_vs_gtomax"]),
         row("Refit (LOPO) vs gtomax", A["lopo_refit_vs_gtomax"], width=True),
         row("Refit (LOPO) vs rangedrill", A["lopo_refit_vs_rangedrill"]),
         row("Baseline: equity-vs-random order, told the true width", A["baseline_equity_rank_at_true_width_vs_gtomax"]),
         row("Reference: rangedrill chart vs gtomax chart", A["chart_vs_chart (gtomax vs rangedrill)"]), "",
         f"LOPO parameters chosen per held-out seat: {A['lopo_params']}", "",
         "## B. Pluribus's measured opening play (no rake), held-out sessions", "",
         f"Held-out RFI decisions per seat: {B['n_test_rfi']}.", "",
         head,
         row("B1: frozen v1 realization + fitted responses, rake 0", B["B1_frozen_vs_heldout_all_players"], width=True),
         row("B1 vs Pluribus's own decisions only", B["B1_frozen_vs_heldout_pluribus_only"]),
         row("B1 order only (told the true width)", B["B1_order_only_vs_heldout_all_players"]),
         row("B2: realization refit (LOPO, train sessions)", B["B2_lopo_refit_vs_heldout_all_players"], width=True),
         row("v1 as shipped (raked game, guessed responses)", B["v1_as_shipped_vs_heldout"]),
         row("Baseline: equity-vs-random order, told the true width", B["baseline_equity_rank_at_true_width"]),
         row("Noise ceiling: train-session vs test-session frequencies", B["noise_ceiling_train_vs_test_sessions"]), "",
         "Measured target widths: " + ", ".join(f"{p} {B['noise_ceiling_train_vs_test_sessions'][p]['target_pct']:.1f}%" for p in OPENERS), "",
         "### Decision accuracy on held-out hands (share of real open/fold decisions the strategy matches)", "",
         head]
    for name, a in B["accuracy"].items():
        L.append(f"| {name} | " + " | ".join(f"{a[p]:.3f}" for p in OPENERS) + f" | {np.mean(list(a.values())):.3f} |")
    F = out["fragility_fitted_responses_with_rake_vs_gtomax"]
    L += ["", "## Fragility check", "",
          "Fitted (elite, no-rake) responses inserted into the raked game with v1 realization, vs gtomax:", "",
          head, row("Fitted responses + rake", F["scores"], width=True), "",
          f"Sizes chosen: {F['sizes']}"]
    (ROOT / "results/validation.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))
