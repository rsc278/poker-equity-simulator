"""Read 6-max hand histories in PHH format (https://phh.readthedocs.io) and pull out the two preflop
decisions this project models:

1. Raise-first-in (RFI): a player is folded to (nobody has entered the pot) and raises, limps or folds.
2. Response to a first-in open: a player behind the opener, with everyone in between having folded,
   folds, flat-calls or 3-bets. Only these "clean" spots are kept, because the EV model stops at the
   first player who does not fold (no overcalls, no squeezes).

PHH is TOML. Seats p1..p6 are SB, BB, UTG, HJ, CO, BTN for a 6-handed hand with blinds [SB, BB, 0...].
"""
import pathlib
import tomllib

from .hands import card_class

SEAT_POS = ["SB", "BB", "UTG", "HJ", "CO", "BTN"]


def _cards(s):
    return [s[i:i + 2] for i in range(0, len(s), 2)]


def parse_hand(text):
    """One PHH hand -> dict with players, positions, hole classes and preflop actions in bb."""
    h = tomllib.loads(text)
    blinds = h["blinds_or_straddles"]
    if len(h["players"]) != 6 or blinds[:2] != [min(b for b in blinds if b), max(blinds)] or any(blinds[2:]):
        return None
    bb = float(blinds[1])
    hole, pre = {}, []
    for a in h["actions"]:
        parts = a.split()
        if parts[0] == "d" and parts[1] == "dh":
            cards = _cards(parts[3])
            if "??" not in parts[3]:
                hole[int(parts[2][1:]) - 1] = card_class(*cards)
        elif parts[0] == "d" and parts[1] == "db":
            break  # flop dealt: preflop over
        elif parts[0].startswith("p") and parts[1] in ("f", "cc", "cbr"):
            seat = int(parts[0][1:]) - 1
            amount = float(parts[2]) / bb if parts[1] == "cbr" else None
            pre.append((seat, parts[1], amount))
    return {"players": h["players"], "hole": hole, "preflop": pre,
            "stack_bb": min(h["starting_stacks"]) / bb}


def decisions(hand, hand_id=None):
    """Yield RFI and response records from one parsed hand."""
    if hand is None:
        return
    players, hole = hand["players"], hand["hole"]
    opener = None
    for seat, act, amount in hand["preflop"]:
        pos = SEAT_POS[seat]
        base = {"hand_id": hand_id, "player": players[seat], "pos": pos, "cls": hole.get(seat)}
        if opener is None:
            action = {"f": "fold", "cc": "limp", "cbr": "raise"}[act]
            yield {**base, "kind": "rfi", "action": action, "size": amount}
            if action == "limp":
                return  # limped pots are outside the model
            if action == "raise":
                opener = (pos, amount)
        else:
            action = {"f": "fold", "cc": "call", "cbr": "3bet"}[act]
            yield {**base, "kind": "response", "opener": opener[0], "size": opener[1], "action": action}
            if action != "fold":
                return


def load_dir(path):
    """All .phh files under `path` -> list of decision records. hand_id = 'session/hand'."""
    path = pathlib.Path(path)
    out = []
    for f in sorted(path.rglob("*.phh")):
        hid = f"{f.parent.name}/{f.stem}"
        out.extend(decisions(parse_hand(f.read_text()), hid))
    return out
