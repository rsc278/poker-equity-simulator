"""EV model for first-in preflop opens: which hands to open, at what size, and what to do vs a 3-bet.

The derivation of every formula here is in docs/DERIVATIONS.md.
"""
import numpy as np

from .config import BLINDS, OPENERS, behind
from .equity import equity_vs_range
from .hands import CLASSES, INDEX, band_range, hand_features, n_combos, top_range

LIVE = 1225.0  # villain combos left after hero's two cards: C(50, 2)
COMBO_SHARE = np.array([n_combos(h) for h in CLASSES]) / 1326
TIE_BB100 = 0.5  # sizes within this many bb/100 of the best are treated as ties


def realization_adjust(cfg):
    """Per-hand additive playability adjustment to realization."""
    adj = np.zeros(169)
    b = cfg.realize_bonus
    for k, h in enumerate(CLASSES):
        f = hand_features(h)
        if f["pair"]:
            continue
        if f["suited"]:
            adj[k] += b["suited"]
        if f["gap"] == 0:
            adj[k] += b["connector"]
        elif f["gap"] == 1:
            adj[k] += b["one_gap"]
        if not f["suited"] and f["gap"] >= 2 and f["lo"] < 8:  # offsuit, gapped, not both broadway
            adj[k] += b["offsuit_junk"]
    return adj


def realization(cfg, eq, in_position, threebet_pot=False):
    """R(hand) = base(position) + playability + slope x (equity - 0.5), clipped to [0.3, 1.3]."""
    base = cfg.realize_ip if in_position else cfg.realize_oop
    r = base + realization_adjust(cfg) + cfg.realize_equity_slope * (eq - 0.5)
    if threebet_pot:
        r = cfg.realize_3bet_pot_blend * r + (1 - cfg.realize_3bet_pot_blend)
    return np.clip(r, 0.3, 1.3)


def raked(cfg, pot):
    """Pot after rake, for a pot that sees a flop with `pot` in it."""
    return pot - np.minimum(cfg.rake * pot * cfg.rake_pot_growth, cfg.rake_cap)


def raked_allin(cfg, pot):
    return pot - np.minimum(cfg.rake * pot, cfg.rake_cap)


def hand_ranking(cfg, E, W, rounds=4):
    """Order classes by realized equity vs a top-20% range, iterated to a fixed point.
    Villain ranges (calls, 3-bets) are cut from the top of this ordering."""
    ranking = sorted(CLASSES, key=lambda h: -E[INDEX[h]].mean())
    for _ in range(rounds):
        eq, _ = equity_vs_range(E, W, top_range(ranking, 0.20))
        score = eq * realization(cfg, eq, True)
        ranking = [CLASSES[k] for k in np.argsort(-score)]
    return ranking


def response_rates(cfg, hero_pos, villain, size):
    """(3-bet share, flat-call share) of all combos for `villain` facing an open to `size`."""
    t, c = cfg.responses[hero_pos][villain]
    c = c * (cfg.ref(hero_pos) / size) ** cfg.call_elasticity
    t = t / 100
    return t, min(c / 100, 0.95 - t)


class Villain:
    """One player behind the opener: ranges for 3-betting, flatting and calling a 4-bet jam."""

    def __init__(self, cfg, name, hero_pos, size, ranking, E, W):
        self.name = name
        t, c = response_rates(cfg, hero_pos, name, size)
        v = t * cfg.threebet_value_share
        self.r_3bet = top_range(ranking, v)
        bluff = band_range(ranking, v + c, v + c + (t - v))
        for h in CLASSES:
            self.r_3bet[h] += bluff[h]
        self.r_call = band_range(ranking, v, v + c)
        self.r_calljam = top_range(ranking, min(max(cfg.call_jam_min_pct / 100, cfg.jam_call_share * t), v))
        self.blind = BLINDS.get(name, 0.0)
        # Hero is in position unless villain acts after hero postflop (a non-blind seat, or BB vs SB).
        self.hero_ip = name in BLINDS and not (hero_pos == "SB" and name == "BB")
        mult = cfg.threebet_mult_oop if name in BLINDS else cfg.threebet_mult_ip
        self.threebet_to = min(size * mult, cfg.stack)
        # Equity of every hero hand vs each range, and the live-combo mass (-> card-removal-aware probs).
        self.eq_call, m_call = equity_vs_range(E, W, self.r_call)
        self.eq_3bet, m_3bet = equity_vs_range(E, W, self.r_3bet)
        self.eq_jam, m_jam = equity_vs_range(E, W, self.r_calljam)
        self.p_call, self.p_3bet = m_call / LIVE, m_3bet / LIVE
        self.p_fold = 1 - self.p_call - self.p_3bet
        # Jam-call range sits inside the value part of the 3-bet range: q = share of 3-bets that call a jam.
        self.q_calljam = np.divide(m_jam, m_3bet, out=np.zeros(169), where=m_3bet > 0)


def open_ev(cfg, hero_pos, size, ranking, E, W):
    """EV (bb, relative to folding) of opening every class to `size`, plus vs-3-bet decisions.

    EV = sum over players behind of P(all before folded) x [P(call) EV_called + P(3-bet) EV_vs_3bet]
         + P(all fold) x blinds.
    """
    hb = BLINDS.get(hero_pos, 0.0)
    reach = np.ones(169)
    ev = np.zeros(169)
    detail = {}
    for name in behind(hero_pos):
        v = Villain(cfg, name, hero_pos, size, ranking, E, W)
        dead = 1.5 - hb - v.blind  # blind money in the pot that neither hero nor this villain put in
        # Villain flats: heads-up pot, hero realizes R x equity of the raked pot.
        pot = 2 * size + dead
        ev_call = realization(cfg, v.eq_call, v.hero_ip) * v.eq_call * raked(cfg, pot) - (size - hb)
        # Villain 3-bets: hero picks the best of fold / call / 4-bet jam.
        T = v.threebet_to
        ev_fold = -(size - hb) * np.ones(169)
        r3 = realization(cfg, v.eq_3bet, v.hero_ip, threebet_pot=True)
        ev_flat3 = r3 * v.eq_3bet * raked(cfg, 2 * T + dead) - (T - hb)
        ev_jam = (1 - v.q_calljam) * (T + 1.5 - v.blind) + v.q_calljam * (
            v.eq_jam * raked_allin(cfg, 2 * cfg.stack + dead) - (cfg.stack - hb))
        options = np.stack([ev_fold, ev_flat3, ev_jam])
        best3 = options.max(axis=0)
        choice = np.array(["fold", "call", "4-bet jam"])[options.argmax(axis=0)]
        ev += reach * (v.p_call * ev_call + v.p_3bet * best3)
        detail[name] = {"vs3bet": choice, "ev_vs3bet": best3, "p_3bet": v.p_3bet, "p_call": v.p_call}
        reach = reach * v.p_fold
    ev += reach * 1.5  # everyone folds: hero wins the blinds (relative to folding, hero's own blind is sunk)
    return ev, reach, detail


def bb100(ev):
    """Value of opening every +EV hand, per 100 times the spot comes up."""
    return float((np.maximum(ev, 0) * COMBO_SHARE).sum() * 100)


def recommend_size(score):
    """Smallest size whose bb/100 is within TIE_BB100 of the best (smaller opens break ties)."""
    best = max(score.values())
    return min(s for s, v in score.items() if v >= best - TIE_BB100)


def optimise(cfg, E, W, ranking=None):
    """For each opening seat: per-hand EV at every size, bb/100 per size, recommended size and range."""
    ranking = ranking or hand_ranking(cfg, E, W)
    out = {}
    for pos in OPENERS:
        evs = {s: open_ev(cfg, pos, s, ranking, E, W) for s in cfg.sizes(pos)}
        score = {s: bb100(evs[s][0]) for s in evs}
        rec = recommend_size(score)
        ev = evs[rec][0]
        out[pos] = {"evs": evs, "score": score, "size": rec, "ev": ev,
                    "range": {h: float(ev[INDEX[h]] > 0) for h in CLASSES},
                    "open_pct": float(COMBO_SHARE[ev > 0].sum() * 100)}
    return out
