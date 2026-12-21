"""Monte Carlo all-in equity: a 169x169 class-vs-class matrix and multiway equity vs random hands."""
import random
from multiprocessing import Pool

import eval7
import numpy as np

from .hands import CLASSES, INDEX, blocked_combo_count, representative


def _row(args):
    hero, iters = args
    hc = [eval7.Card(c) for c in representative(hero)]
    return [eval7.py_hand_vs_range_monte_carlo(hc, eval7.HandRange(v), [], iters) for v in CLASSES]


def equity_matrix(iters=20000, processes=4):
    """E[i, j] = all-in preflop equity of class i vs class j (ties count half)."""
    with Pool(processes) as p:
        rows = p.map(_row, [(h, iters) for h in CLASSES])
    E = np.array(rows)
    # Symmetrise to cut Monte Carlo noise: E[i,j] + E[j,i] should equal 1.
    return (E + (1 - E.T)) / 2


def combo_weight_matrix():
    """W[i, j] = live combos of class j given a combo of class i (card removal)."""
    W = np.zeros((169, 169))
    for i, h in enumerate(CLASSES):
        for j, v in enumerate(CLASSES):
            W[i, j] = blocked_combo_count(h, v)
    return W


def equity_vs_range(E, W, weights):
    """Equity of every hero class vs a weighted villain range (dict class->0..1).
    Returns (equity array, live-combo mass array)."""
    w = np.array([weights[h] for h in CLASSES])
    mass = W @ w
    eq = np.divide((E * W) @ w, mass, out=np.full(169, 0.5), where=mass > 0)
    return eq, mass


def _multi(args):
    hero, n_opp, iters, seed = args
    rng = random.Random(seed)
    hc = [eval7.Card(c) for c in representative(hero)]
    deck = [c for c in eval7.Deck().cards if c not in hc]
    won = 0.0
    for _ in range(iters):
        draw = rng.sample(deck, 5 + 2 * n_opp)
        board = draw[:5]
        me = eval7.evaluate(hc + board)
        best, ties = me, 1
        for k in range(n_opp):
            v = eval7.evaluate(draw[5 + 2 * k: 7 + 2 * k] + board)
            if v > best:
                best, ties = v, 0
                break
            if v == best:
                ties += 1
        if best == me and ties:
            won += 1.0 / ties
    return won / iters


def multiway_vs_random(n_opp, iters=20000, processes=4):
    with Pool(processes) as p:
        return np.array(p.map(_multi, [(h, n_opp, iters, 1000 * n_opp + INDEX[h]) for h in CLASSES]))
