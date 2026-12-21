# Opponent responses fitted from hand histories

Data: 10,000 Pluribus hands (6-max, 100bb, no rake). 15,083 train / 6,802 held-out response decisions, split by session.

## Held-out log loss (nats per decision, lower is better)

| Model | Train | Held-out |
|---|---|---|
| Pooled rates (no position info) | 0.7361 | 0.7341 |
| v1 hand-set guesses | 0.6462 | 0.6509 |
| Fitted per seat pair, no size effect | 0.6202 | 0.6283 |
| Fitted per seat pair + call elasticity | 0.6192 | 0.6264 |

Fitted call elasticity e = 0.77 (95% profile CI 0.6 to 1.0).

## Fitted rates at the reference size (% of decisions: 3-bet / flat)

| Opener | HJ | CO | BTN | SB | BB |
|---|---|---|---|---|---|
| BTN |  |  |  | 15.3 / 6.6 | 12.7 / 47.4 |
| CO |  |  | 9.3 / 8.0 | 12.2 / 7.1 | 7.0 / 42.1 |
| HJ |  | 8.9 / 4.4 | 6.6 / 8.2 | 6.9 / 7.5 | 4.8 / 42.2 |
| SB |  |  |  |  | 14.4 / 55.7 |
| UTG | 4.7 / 3.9 | 4.9 / 5.1 | 4.1 / 8.8 | 4.4 / 7.3 | 2.5 / 36.5 |

## Held-out calibration (fitted model)

| opener   | responder   |   n |   pred_3bet |   obs_3bet |   pred_call |   obs_call |
|:---------|:------------|----:|------------:|-----------:|------------:|-----------:|
| BTN      | BB          | 465 |       0.127 |      0.112 |       0.501 |      0.503 |
| BTN      | SB          | 576 |       0.153 |      0.115 |       0.07  |      0.078 |
| CO       | BB          | 432 |       0.07  |      0.069 |       0.464 |      0.516 |
| CO       | BTN         | 631 |       0.093 |      0.078 |       0.088 |      0.087 |
| CO       | SB          | 527 |       0.122 |      0.099 |       0.078 |      0.082 |
| HJ       | BB          | 327 |       0.048 |      0.043 |       0.469 |      0.459 |
| HJ       | BTN         | 473 |       0.066 |      0.074 |       0.092 |      0.108 |
| HJ       | CO          | 556 |       0.089 |      0.09  |       0.049 |      0.059 |
| HJ       | SB          | 387 |       0.069 |      0.057 |       0.083 |      0.098 |
| SB       | BB          | 262 |       0.144 |      0.141 |       0.58  |      0.542 |
| UTG      | BB          | 319 |       0.025 |      0.041 |       0.407 |      0.392 |
| UTG      | BTN         | 439 |       0.041 |      0.064 |       0.099 |      0.107 |
| UTG      | CO          | 499 |       0.049 |      0.06  |       0.057 |      0.06  |
| UTG      | HJ          | 545 |       0.047 |      0.051 |       0.043 |      0.033 |
| UTG      | SB          | 364 |       0.044 |      0.038 |       0.081 |      0.085 |

## Range shape vs the model's assumption

Share of observed 3-bets that are inside the top t% of hands (t = that seat's 3-bet rate; the model assumes 75%), and share of flats inside the model's calling band.

| cell       |   3bet_in_top_t |   call_in_band |
|:-----------|----------------:|---------------:|
| BTN vs BB  |           0.634 |          0.824 |
| BTN vs SB  |           0.747 |          0.317 |
| CO vs BB   |           0.511 |          0.806 |
| CO vs BTN  |           0.494 |          0.427 |
| CO vs SB   |           0.661 |          0.52  |
| HJ vs BB   |           0.51  |          0.817 |
| HJ vs BTN  |           0.563 |          0.6   |
| HJ vs CO   |           0.59  |          0.242 |
| HJ vs SB   |           0.671 |          0.482 |
| SB vs BB   |           0.445 |          0.844 |
| UTG vs BB  |           0.531 |          0.759 |
| UTG vs BTN |           0.371 |          0.626 |
| UTG vs CO  |           0.372 |          0.432 |
| UTG vs HJ  |           0.395 |          0.278 |
| UTG vs SB  |           0.519 |          0.441 |

Mean: 3-bets in top t% = 0.53, flats in band = 0.56.
