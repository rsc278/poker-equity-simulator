from poker_quant.hands import parse_range
from poker_quant.validate import combo_agreement, jaccard, top_by_score, width


def test_jaccard_identities():
    a, b = parse_range("22+"), parse_range("AK")
    assert jaccard(a, a) == 1.0
    assert jaccard(a, b) == 0.0
    assert abs(jaccard(parse_range("QQ+"), parse_range("KK+")) - 12 / 18) < 1e-12


def test_combo_agreement_and_width():
    a = parse_range("AA")
    assert abs(combo_agreement(a, parse_range("KK")) - (1 - 12 / 1326)) < 1e-12
    assert abs(width(parse_range("22+")) - 100 * 78 / 1326) < 1e-9


def test_top_by_score_hits_the_requested_width():
    import numpy as np
    r = top_by_score(np.arange(169)[::-1], 20.0)
    assert abs(width(r) - 20.0) < 1e-9
