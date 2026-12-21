# Validation of opening ranges

Metric: weighted Jaccard overlap of opening ranges (combos in both / combos in either; 1 = identical). Model width (% of hands opened) in brackets. 'Refit (LOPO)' rows are leave-one-position-out: each seat's number comes from parameters fitted on the other four seats.

## A. Published charts (raked games)

Target widths, gtomax: UTG 14.3%, HJ 18.9%, CO 25.5%, BTN 43.3%, SB 44.2%

| | UTG | HJ | CO | BTN | SB | Mean |
|---|---|---|---|---|---|---|
| v1 as shipped vs gtomax (in-sample: tuned with charts in view) | 0.65 (16%) | 0.68 (21%) | 0.73 (29%) | 0.85 (47%) | 0.65 (67%) | 0.71 |
| v1 as shipped vs rangedrill (in-sample) | 0.76 | 0.75 | 0.77 | 0.83 | 0.56 | 0.74 |
| v1 order only (told the true width) vs gtomax | 0.71 | 0.74 | 0.75 | 0.89 | 0.86 | 0.79 |
| Refit (LOPO) vs gtomax | 0.46 (7%) | 0.74 (19%) | 0.74 (27%) | 0.82 (50%) | 0.67 (64%) | 0.69 |
| Refit (LOPO) vs rangedrill | 0.46 | 0.81 | 0.79 | 0.79 | 0.59 | 0.68 |
| Baseline: equity-vs-random order, told the true width | 0.58 | 0.64 | 0.70 | 0.76 | 0.75 | 0.69 |
| Reference: rangedrill chart vs gtomax chart | 0.82 | 0.87 | 0.91 | 0.97 | 0.85 | 0.88 |

LOPO parameters chosen per held-out seat: {'UTG': {'realize_ip': 0.95, 'realize_oop': 0.65, 'realize_equity_slope': 0.8}, 'HJ': {'realize_ip': 1.0, 'realize_oop': 0.65, 'realize_equity_slope': 0.8}, 'CO': {'realize_ip': 1.0, 'realize_oop': 0.65, 'realize_equity_slope': 0.8}, 'BTN': {'realize_ip': 1.0, 'realize_oop': 0.65, 'realize_equity_slope': 0.8}, 'SB': {'realize_ip': 0.9, 'realize_oop': 0.75, 'realize_equity_slope': 0.8}}

## B. Pluribus's measured opening play (no rake), held-out sessions

Held-out RFI decisions per seat: {'UTG': 3101, 'HJ': 2548, 'CO': 1986, 'BTN': 1352, 'SB': 776}.

| | UTG | HJ | CO | BTN | SB | Mean |
|---|---|---|---|---|---|---|
| B1: frozen v1 realization + fitted responses, rake 0 | 0.52 (34%) | 0.72 (25%) | 0.76 (28%) | 0.48 (21%) | 0.46 (30%) | 0.59 |
| B1 vs Pluribus's own decisions only | 0.47 | 0.75 | 0.65 | 0.40 | 0.26 | 0.51 |
| B1 order only (told the true width) | 0.75 | 0.73 | 0.77 | 0.83 | 0.47 | 0.71 |
| B2: realization refit (LOPO, train sessions) | 0.44 (41%) | 0.56 (35%) | 0.71 (38%) | 0.35 (15%) | 0.12 (5%) | 0.44 |
| v1 as shipped (raked game, guessed responses) | 0.68 | 0.65 | 0.73 | 0.82 | 0.45 | 0.67 |
| Baseline: equity-vs-random order, told the true width | 0.60 | 0.66 | 0.66 | 0.69 | 0.50 | 0.62 |
| Noise ceiling: train-session vs test-session frequencies | 0.91 | 0.93 | 0.90 | 0.91 | 0.60 | 0.85 |

Measured target widths: UTG 18.5%, HJ 21.1%, CO 29.7%, BTN 43.0%, SB 30.8%

### Decision accuracy on held-out hands (share of real open/fold decisions the strategy matches)

| | UTG | HJ | CO | BTN | SB | Mean |
|---|---|---|---|---|---|---|
| always fold | 0.824 | 0.782 | 0.682 | 0.574 | 0.662 | 0.705 |
| v1 as shipped | 0.936 | 0.914 | 0.912 | 0.909 | 0.628 | 0.860 |
| B1 frozen | 0.825 | 0.928 | 0.931 | 0.772 | 0.760 | 0.843 |
| B2 refit | 0.760 | 0.837 | 0.889 | 0.713 | 0.686 | 0.777 |
| gtomax chart | 0.940 | 0.958 | 0.943 | 0.923 | 0.773 | 0.907 |
| train-session frequencies | 0.957 | 0.955 | 0.940 | 0.913 | 0.729 | 0.899 |

## Fragility check

Fitted (elite, no-rake) responses inserted into the raked game with v1 realization, vs gtomax:

| | UTG | HJ | CO | BTN | SB | Mean |
|---|---|---|---|---|---|---|
| Fitted responses + rake | 0.50 (24%) | 0.82 (15%) | 0.37 (9%) | 0.28 (12%) | 0.47 (21%) | 0.49 |

Sizes chosen: {'UTG': 2.0, 'HJ': 2.0, 'CO': 3.5, 'BTN': 3.5, 'SB': 3.5}
