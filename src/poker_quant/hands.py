"""The 169 starting-hand classes, their combos, and range construction."""
from itertools import combinations

RANKS = "AKQJT98765432"  # high to low
SUITS = "cdhs"


def hand_classes():
    """All 169 classes in grid order: pairs on the diagonal, suited above, offsuit below."""
    out = []
    for i, r1 in enumerate(RANKS):
        for j, r2 in enumerate(RANKS):
            if i == j:
                out.append(r1 + r2)
            elif i < j:
                out.append(r1 + r2 + "s")
            else:
                out.append(r2 + r1 + "o")
    return out


CLASSES = hand_classes()
INDEX = {h: k for k, h in enumerate(CLASSES)}


def grid_pos(h):
    """(row, col) of a class in the standard 13x13 chart."""
    k = INDEX[h]
    return divmod(k, 13)


def n_combos(h):
    if len(h) == 2:
        return 6
    return 4 if h[2] == "s" else 12


def combos(h):
    """Every concrete two-card combo of a class, e.g. 'AKs' -> [('Ac','Kc'), ...]."""
    r1, r2 = h[0], h[1]
    if len(h) == 2:
        return [(r1 + a, r1 + b) for a, b in combinations(SUITS, 2)]
    if h[2] == "s":
        return [(r1 + s, r2 + s) for s in SUITS]
    return [(r1 + a, r2 + b) for a in SUITS for b in SUITS if a != b]


def representative(h):
    return combos(h)[0]


def blocked_combo_count(hero, villain):
    """Average number of villain-class combos still live given a hero-class combo."""
    hc = combos(hero)
    vc = combos(villain)
    total = 0
    for a in hc:
        s = set(a)
        total += sum(1 for v in vc if not (s & set(v)))
    return total / len(hc)


def hand_features(h):
    """Simple playability descriptors used for equity realization."""
    hi, lo = RANKS.index(h[0]), RANKS.index(h[1])
    pair = len(h) == 2
    suited = (not pair) and h[2] == "s"
    gap = abs(lo - hi) - 1 if not pair else -1
    return {"pair": pair, "suited": suited, "gap": gap, "hi": 12 - hi, "lo": 12 - lo}


def top_range(ranking, pct):
    """Weights for the top `pct` (0-1) of combos by `ranking` (list of classes, best first).
    The marginal class gets a fractional weight so range width is continuous."""
    target = pct * 1326
    w = {h: 0.0 for h in CLASSES}
    acc = 0.0
    for h in ranking:
        n = n_combos(h)
        if acc + n <= target:
            w[h] = 1.0
            acc += n
        else:
            w[h] = max(0.0, (target - acc) / n)
            break
    return w


def band_range(ranking, lo_pct, hi_pct):
    """Weights for combos ranked between lo_pct and hi_pct (e.g. a calling band below a 3-bet range)."""
    a = top_range(ranking, hi_pct)
    b = top_range(ranking, lo_pct)
    return {h: max(0.0, a[h] - b[h]) for h in CLASSES}


def _expand_token(tok):
    """Expand one token of standard range notation: 'QQ', '22+', '99-66', 'AKs', 'ATs+', 'A5s-A2s', 'KQ', 'AJo+'."""
    tok = tok.strip()
    rv = RANKS.index  # 0 = Ace (strongest)
    if "-" in tok:
        a, b = tok.split("-")
        if a[0] == a[1]:  # pair span, e.g. 99-66
            hi, lo = sorted((rv(a[0]), rv(b[0])))
            return [RANKS[k] * 2 for k in range(hi, lo + 1)]
        suffix = a[2:]
        hi, lo = sorted((rv(a[1]), rv(b[1])))
        return [h for k in range(hi, lo + 1) for h in _expand_token(a[0] + RANKS[k] + suffix)]
    plus = tok.endswith("+")
    tok = tok.rstrip("+")
    r1, r2, suffix = tok[0], tok[1], tok[2:]
    if r1 == r2:
        return [RANKS[k] * 2 for k in range(0, rv(r1) + 1)] if plus else [tok]
    if rv(r1) > rv(r2):
        r1, r2 = r2, r1
    seconds = range(rv(r1) + 1, rv(r2) + 1) if plus else [rv(r2)]
    kinds = [suffix] if suffix else ["s", "o"]
    return [r1 + RANKS[k] + s for k in seconds for s in kinds]


def parse_range(text):
    """Standard range notation -> {class: 1.0 for included classes, 0.0 otherwise}."""
    w = {h: 0.0 for h in CLASSES}
    for tok in text.split(","):
        if tok.strip():
            for h in _expand_token(tok):
                w[h] = 1.0
    return w


def range_pct(weights):
    """Share of all 1326 combos in a weighted range."""
    return sum(n_combos(h) * x for h, x in weights.items()) / 1326


def card_class(c1, c2):
    """Concrete cards ('Ah', 'Kd') -> class ('AKo')."""
    r1, r2 = c1[0], c2[0]
    if RANKS.index(r1) > RANKS.index(r2):
        r1, r2 = r2, r1
    if r1 == r2:
        return r1 + r2
    return r1 + r2 + ("s" if c1[1] == c2[1] else "o")
