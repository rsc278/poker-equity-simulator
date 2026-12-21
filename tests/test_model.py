import dataclasses as dc

import numpy as np

from poker_quant.config import Config, behind
from poker_quant.hands import INDEX
from poker_quant.model import hand_ranking, open_ev, optimise, realization


def test_if_everyone_folds_every_hand_wins_the_blinds(tables):
    E, W = tables
    cfg = Config()
    nobody = {o: {r: (0.0, 0.0) for r in behind(o)} for o in cfg.responses}
    ev, reach, _ = open_ev(dc.replace(cfg, responses=nobody), "CO", 2.5, hand_ranking(cfg, E, W), E, W)
    assert np.allclose(ev, 1.5) and np.allclose(reach, 1.0)


def test_strong_hands_beat_weak_hands(tables):
    E, W = tables
    res = optimise(Config(), E, W)
    for pos, r in res.items():
        assert r["ev"][INDEX["AA"]] > r["ev"][INDEX["AKs"]] > r["ev"][INDEX["72o"]], pos
        assert r["range"]["AA"] == 1.0 and r["range"]["72o"] == 0.0


def test_ranges_widen_towards_the_button(tables):
    E, W = tables
    res = optimise(Config(), E, W)
    widths = [res[p]["open_pct"] for p in ["UTG", "HJ", "CO", "BTN"]]
    assert widths == sorted(widths)


def test_removing_rake_never_lowers_ev(tables):
    E, W = tables
    cfg = Config()
    rk = hand_ranking(cfg, E, W)
    with_rake = open_ev(cfg, "BTN", 2.5, rk, E, W)[0]
    no_rake = open_ev(dc.replace(cfg, rake=0.0), "BTN", 2.5, rk, E, W)[0]
    assert np.all(no_rake >= with_rake - 1e-12)


def test_realization_is_clipped():
    r = realization(Config(), np.linspace(0, 1, 169), True)
    assert r.min() >= 0.3 and r.max() <= 1.3


def test_v1_base_case_is_reproduced(tables):
    """Regression guard: the published v1 numbers."""
    E, W = tables
    res = optimise(Config(), E, W)
    got = {p: (r["size"], round(r["open_pct"], 1)) for p, r in res.items()}
    assert got == {"UTG": (2.0, 15.8), "HJ": (2.0, 20.8), "CO": (2.0, 29.4), "BTN": (2.0, 47.2), "SB": (2.5, 66.8)}
