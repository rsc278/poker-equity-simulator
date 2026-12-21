from poker_quant.handhistory import decisions, parse_hand

HAND = """
variant = 'NT'
antes = [0, 0, 0, 0, 0, 0]
blinds_or_straddles = [50, 100, 0, 0, 0, 0]
min_bet = 100
starting_stacks = [10000, 10000, 10000, 10000, 10000, 10000]
players = ['a', 'b', 'c', 'd', 'e', 'f']
actions = ['d dh p1 6s8h', 'd dh p2 Ah8s', 'd dh p3 4h3d', 'd dh p4 AsKs', 'd dh p5 6cQd', 'd dh p6 TcTh',
           'p3 f', 'p4 cbr 225', 'p5 f', 'p6 cbr 700', 'p1 f', 'p2 f', 'p4 cc', 'd db JcQh3s']
"""


def test_rfi_and_responses_are_extracted():
    recs = list(decisions(parse_hand(HAND), "s/1"))
    rfi = [(r["pos"], r["action"], r["cls"]) for r in recs if r["kind"] == "rfi"]
    assert rfi == [("UTG", "fold", "43o"), ("HJ", "raise", "AKs")]
    resp = [(r["pos"], r["action"], r["opener"], r["size"]) for r in recs if r["kind"] == "response"]
    # Stops at the first non-fold (the 3-bet): later players face a 3-bet, which the model does not cover.
    assert resp == [("CO", "fold", "HJ", 2.25), ("BTN", "3bet", "HJ", 2.25)]


def test_limped_pot_stops_collection():
    limp = HAND.replace("'p4 cbr 225'", "'p4 cc'")
    recs = list(decisions(parse_hand(limp)))
    assert recs[-1]["action"] == "limp" and all(r["kind"] == "rfi" for r in recs)
