"""Agreement metrics between opening ranges, and helpers to build benchmark ranges.

A range is a dict {class: frequency in [0, 1]}. Every metric weights a class by its number of combos
(pairs 6, suited 4, offsuit 12), so it is a statement about the 1326 starting combos.
"""
import json

import numpy as np

from .hands import CLASSES, n_combos, parse_range, range_pct, top_range

COMBOS = np.array([n_combos(h) for h in CLASSES], dtype=float)


def _vec(r):
    return np.array([r[h] for h in CLASSES], dtype=float)


def jaccard(a, b):
    """Weighted Jaccard overlap: combos in both / combos in either. 1 = identical, 0 = disjoint."""
    a, b = _vec(a), _vec(b)
    den = (COMBOS * np.maximum(a, b)).sum()
    return float((COMBOS * np.minimum(a, b)).sum() / den) if den else 1.0


def combo_agreement(a, b):
    """Share of all 1326 combos on which the two ranges take the same action (raise vs fold)."""
    a, b = _vec(a), _vec(b)
    return float(1 - (COMBOS * np.abs(a - b)).sum() / 1326)


def width(r):
    """% of all combos opened."""
    return 100 * range_pct(r)


def top_by_score(score, pct):
    """Open the best `pct` % of combos by a per-class score (higher = open first)."""
    return top_range([CLASSES[k] for k in np.argsort(-np.asarray(score))], pct / 100)


def load_charts(path):
    """{source: {position: range}} from data/benchmarks/charts.json."""
    d = json.load(open(path))
    return {k: {p: parse_range(s) for p, s in v["ranges"].items()} for k, v in d.items() if not k.startswith("_")}


def empirical_rfi(rfi):
    """Measured opening frequency per class from RFI decisions (DataFrame with cls, action).
    Returns (freq range, opportunities per class). Limps count as not raising."""
    n = rfi.groupby("cls").size()
    k = rfi[rfi.action == "raise"].groupby("cls").size()
    freq = {h: float(k.get(h, 0) / n[h]) if n.get(h, 0) else 0.0 for h in CLASSES}
    return freq, {h: int(n.get(h, 0)) for h in CLASSES}


def decision_accuracy(model_range, rfi):
    """Share of observed RFI decisions where the model's raise/fold matches what the player did.
    model_range frequencies are treated as P(raise); the expected match rate is reported."""
    p = np.array([model_range[c] for c in rfi.cls])
    raised = (rfi.action == "raise").to_numpy()
    return float(np.where(raised, p, 1 - p).mean())
