from poker_quant.hands import CLASSES, card_class, combos, n_combos, parse_range, range_pct


def test_169_classes_cover_1326_combos():
    assert len(CLASSES) == 169
    assert sum(n_combos(h) for h in CLASSES) == 1326
    assert all(len(combos(h)) == n_combos(h) for h in CLASSES)


def test_card_class():
    assert card_class("Ah", "Kh") == "AKs"
    assert card_class("2c", "Ad") == "A2o"
    assert card_class("Ts", "Td") == "TT"


def test_parse_range_notation():
    r = parse_range("TT+, A5s-A3s, KJo+, 76s")
    on = {h for h, x in r.items() if x}
    assert on == {"TT", "JJ", "QQ", "KK", "AA", "A5s", "A4s", "A3s", "KJo", "KQo", "76s"}


def test_plus_on_unpaired_runs_up_to_the_top_card():
    on = {h for h, x in parse_range("K9s+").items() if x}
    assert on == {"K9s", "KTs", "KJs", "KQs"}


def test_range_pct():
    assert abs(range_pct(parse_range("22+")) - 78 / 1326) < 1e-12
    assert abs(range_pct(parse_range("AK")) - 16 / 1326) < 1e-12
