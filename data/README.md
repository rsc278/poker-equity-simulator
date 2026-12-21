# Data

* `equity_matrix.npy` (169x169 all-in equity), `combo_weights.npy` (live combos after card removal),
  `multiway_random.npy` (equity vs 1, 2, 3, 5 random hands): cached outputs of `scripts/compute_equity.py`.
* `benchmarks/charts.json`: two published 6-max 100bb RFI charts as range strings, with sources and retrieval date.
* `pluribus_decisions.csv`: one row per preflop decision extracted from the 10,000 Pluribus hands
  (Brown & Sandholm 2019, Science; redistributed in PHH format by the PHH dataset, MIT licence,
  https://github.com/uoftcprg/phh-dataset). Column `split` is the fixed train/test split by session.
* `fitted_responses.json`: output of `scripts/fit_responses.py`.
* `handhistories/` (not committed): raw PHH files, downloaded by `scripts/get_handhistories.sh`.
