import numpy as np
import pandas as pd

from poker_quant import responses as R


def simulate(n, t, c, e, ref=2.5, seed=1):
    rng = np.random.default_rng(seed)
    size = rng.choice([2.0, 2.25, 2.5, 3.0, 3.5], n)
    pc = c * (ref / size) ** e
    u = rng.random(n)
    action = np.where(u < t, "3bet", np.where(u < t + pc, "call", "fold"))
    return pd.DataFrame({"opener": "CO", "pos": "BTN", "size": size, "action": action})


def test_fit_recovers_known_parameters():
    df = simulate(40000, t=0.08, c=0.12, e=1.2)
    table, e, _ = R.fit(df)
    t_hat, c_hat = table["CO"]["BTN"]
    assert abs(t_hat - 8) < 0.5 and abs(c_hat - 12) < 0.7 and abs(e - 1.2) < 0.2


def test_true_model_beats_pooled_on_fresh_data():
    train, test = simulate(20000, 0.08, 0.12, 1.2, seed=2), simulate(20000, 0.08, 0.12, 1.2, seed=3)
    table, e, _ = R.fit(train)
    fitted = R.log_loss(test, R.predict(test, table, e))
    flat = R.log_loss(test, R.predict(test, table, 0.0))
    assert fitted < flat
