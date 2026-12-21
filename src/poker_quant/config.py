"""Every modelling assumption in one place.

Game: 6-max No-Limit Hold'em cash, blinds 0.5/1 (all results are in big blinds), 100bb effective stacks,
no ante, rake taken only from pots that see a flop.

`Config()` gives the original hand-set assumptions ("v1"). Fitted values replace `responses` and
`call_elasticity` (see responses.py); the validation script swaps them in with `dataclasses.replace`.
"""
from dataclasses import dataclass, field

POSITIONS = ["UTG", "HJ", "CO", "BTN", "SB", "BB"]
OPENERS = POSITIONS[:-1]
BLINDS = {"SB": 0.5, "BB": 1.0}


def behind(pos):
    """Players left to act after a first-in open from `pos`."""
    return POSITIONS[POSITIONS.index(pos) + 1:]


# v1 guesses: villain responses to a first-in open at the reference size, in % of all 1326 combos,
# as (3-bet %, flat-call %). These are rough population estimates, not measured.
V1_RESPONSES = {
    "UTG": {"HJ": (5, 4), "CO": (6, 5), "BTN": (7, 8), "SB": (7, 2), "BB": (9, 24)},
    "HJ": {"CO": (6, 5), "BTN": (7, 9), "SB": (8, 2), "BB": (10, 27)},
    "CO": {"BTN": (8, 10), "SB": (9, 2), "BB": (11, 30)},
    "BTN": {"SB": (11, 3), "BB": (12, 36)},
    "SB": {"BB": (14, 38)},
}


@dataclass(frozen=True)
class Config:
    stack: float = 100.0
    # Open sizes (bb) the optimiser compares, and the size at which `responses` is specified.
    open_sizes: dict = field(default_factory=lambda: {"default": (2.0, 2.25, 2.5, 3.0, 3.5),
                                                      "SB": (2.5, 3.0, 3.5, 4.0)})
    ref_size: dict = field(default_factory=lambda: {"default": 2.5, "SB": 3.0})

    responses: dict = field(default_factory=lambda: V1_RESPONSES)
    # Flat-call width vs price: call% scales by (ref / size) ** call_elasticity. 3-bet % is held fixed.
    call_elasticity: float = 1.0

    # Villain 3-bet range: this share is linear value (best hands); the rest are bluffs taken from
    # just below the flat-calling band.
    threebet_value_share: float = 0.75
    threebet_mult_ip: float = 3.0   # 3-bet size as a multiple of the open, from a non-blind seat
    threebet_mult_oop: float = 4.0  # ... from the blinds
    # Facing hero's 4-bet jam, villain calls with the best jam_call_share of their 3-bet range,
    # and never with less than the top call_jam_min_pct % of hands (about QQ+, AK).
    jam_call_share: float = 0.45
    call_jam_min_pct: float = 2.6

    # Equity realization R: hero's postflop EV share = R x raw all-in equity. See docs/DERIVATIONS.md.
    realize_ip: float = 0.95
    realize_oop: float = 0.75
    realize_bonus: dict = field(default_factory=lambda: {"suited": 0.06, "connector": 0.04,
                                                         "one_gap": 0.02, "offsuit_junk": -0.10})
    realize_equity_slope: float = 0.40   # strong hands over-realize, weak hands under-realize
    realize_3bet_pot_blend: float = 0.5  # low stack-to-pot in 3-bet pots: R moves halfway to 1.0

    # Rake: charged on rake_pot_growth x the flop pot (pots grow postflop), capped. 0 = no rake.
    rake: float = 0.05
    rake_cap: float = 3.0
    rake_pot_growth: float = 2.0

    def sizes(self, pos):
        return self.open_sizes["SB" if pos == "SB" else "default"]

    def ref(self, pos):
        return self.ref_size["SB" if pos == "SB" else "default"]
