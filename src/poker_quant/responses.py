"""Fit the opponent-response model to observed hand histories, and score it on held-out hands.

Model (the same one the EV code uses), for a player in seat r facing a first-in open from seat o to size s:

    P(3-bet)        = t[o, r]
    P(flat | s)     = c[o, r] * (ref / s) ** e
    P(fold | s)     = 1 - P(3-bet) - P(flat | s)

t and c are per (opener, responder) cell; e (call elasticity) is shared. Parameters are fitted by
maximum likelihood. Rates are per decision, which is what the EV model's `responses` table means
(it is stated in % of combos; card removal makes the two differ by well under 1%).
"""
import math

import numpy as np

from .config import Config

EPS = 1e-9


def _golden_max(f, lo, hi, iters=40):
    """Maximise a unimodal function on [lo, hi]."""
    g = (math.sqrt(5) - 1) / 2
    a, b = lo, hi
    c, d = b - g * (b - a), a + g * (b - a)
    fc, fd = f(c), f(d)
    for _ in range(iters):
        if fc > fd:
            b, d, fd = d, c, fc
            c = b - g * (b - a)
            fc = f(c)
        else:
            a, c, fc = c, d, fd
            d = a + g * (b - a)
            fd = f(d)
    return (a + b) / 2


def cell_loglik(t, c, x, n3, call_mask, fold_mask):
    """Log-likelihood of one cell. x[i] = (ref / size_i) ** e for each decision."""
    pc = c * x
    pf = 1 - t - pc
    if t <= 0 or np.any(pf <= 0) or c <= 0:
        return -np.inf
    return n3 * math.log(t) + np.log(pc[call_mask]).sum() + np.log(pf[fold_mask]).sum()


def fit_cell(sizes, actions, ref, e):
    """MLE of (t, c) for one cell at fixed elasticity e, by alternating 1-D searches (the
    log-likelihood is concave in (t, c))."""
    x = (ref / sizes) ** e
    n3 = int((actions == "3bet").sum())
    call, fold = actions == "call", actions == "fold"
    t = max(n3 / len(actions), 1e-4)
    c = max(call.mean(), 1e-4) / x.mean()
    for _ in range(12):
        t = _golden_max(lambda z: cell_loglik(z, c, x, n3, call, fold), 1e-6, 1 - c * x.max() - 1e-6)
        c = _golden_max(lambda z: cell_loglik(t, z, x, n3, call, fold), 1e-6, (1 - t - 1e-6) / x.max())
    return t, c, cell_loglik(t, c, x, n3, call, fold)


def fit(df, cfg=Config(), elasticity=None, e_range=(0.0, 3.0)):
    """Fit responses on a DataFrame of response decisions (columns opener, pos, size, action).
    elasticity=None fits e (shared across cells); a number holds it fixed.
    Returns (responses table in the Config format, e, total log-likelihood)."""
    groups = {k: (g["size"].to_numpy(float), g["action"].to_numpy()) for k, g in df.groupby(["opener", "pos"])}

    def total(e):
        out, ll = {}, 0.0
        for (o, r), (s, a) in groups.items():
            t, c, l = fit_cell(s, a, cfg.ref(o), e)
            out.setdefault(o, {})[r] = (100 * t, 100 * c)
            ll += l
        return out, ll

    e = elasticity if elasticity is not None else _golden_max(lambda z: total(z)[1], *e_range, iters=30)
    table, ll = total(e)
    return table, e, ll


def predict(df, responses, e, cfg=Config()):
    """Predicted (P_fold, P_call, P_3bet) for each response decision in df."""
    t = np.array([responses[o][r][0] / 100 for o, r in zip(df.opener, df.pos)])
    c = np.array([responses[o][r][1] / 100 for o, r in zip(df.opener, df.pos)])
    ref = np.array([cfg.ref(o) for o in df.opener])
    pc = c * (ref / df["size"].to_numpy(float)) ** e
    pc = np.minimum(pc, 0.95 - t)  # the EV model applies the same cap
    return np.column_stack([1 - t - pc, pc, t])


def log_loss(df, probs):
    """Mean negative log-likelihood per decision (nats). Lower is better."""
    idx = df["action"].map({"fold": 0, "call": 1, "3bet": 2}).to_numpy()
    p = np.clip(probs[np.arange(len(df)), idx], EPS, 1)
    return float(-np.log(p).mean())


def pooled_table(df, cfg=Config()):
    """Baseline: one fold/call/3-bet distribution for every cell (no position information)."""
    t = 100 * (df.action == "3bet").mean()
    c = 100 * (df.action == "call").mean()
    return {o: {r: (t, c) for r in cfg.responses[o]} for o in cfg.responses}
