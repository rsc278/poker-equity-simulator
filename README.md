# Preflop opening strategy for 6-max No-Limit Hold'em: an EV model, fitted and validated

This repo works out **which hands to raise first-in from each seat, at what size, and what to do
facing a 3-bet**, by maximising expected value (in big blinds) under an explicit opponent model.
It then asks the questions a model like this should have to answer:

1. **Do its ranges agree with independent benchmarks** when it hasn't been tuned to them?
2. **Can the opponent assumptions be measured** instead of guessed, and do the measured values
   predict held-out hands better?

Short answer: the model's **ordering of hands generalizes** and beats a naive equity baseline on
held-out data. Its **range width** (how many hands to open) **does not**: it is a knife-edge
function of the opponent and realization assumptions. Measured opponent parameters predict held-out
decisions better than the hand-set ones (held-out log loss 0.651 → 0.626) but do not, on their own,
make the ranges more accurate. Details, numbers and caveats below.

Game: 6-max NLHE cash, 100bb stacks, 5% rake capped at 3bb, no ante. Every assumption is in
[`src/poker_quant/config.py`](src/poker_quant/config.py).

![Model, published chart and measured opening ranges at UTG and BTN](docs/img/ranges.png)

## Run it locally

Needs Python 3.11+ and git (the hand-history download is a `git clone`).

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
make all     # download hands -> extract decisions -> fit responses -> validate -> run model -> figures (~2 min)
make test    # 18 tests (~30 s)
```

Without `make`, run the same steps by hand:

```bash
bash scripts/get_handhistories.sh        # clones the public PHH dataset into data/handhistories/
python scripts/extract_decisions.py      # -> data/pluribus_decisions.csv (fixed train/test split)
python scripts/fit_responses.py          # -> data/fitted_responses.json, results/responses.md
python scripts/validate_ranges.py        # -> results/validation.md, results/validation.json
python scripts/run_model.py              # -> results/opening_ranges.csv, results/sensitivity.csv, results/model.md
python scripts/make_figures.py           # -> docs/img/*.png
python -m pytest -q
```

Every generated file (data, results, figures) is already included, so you can read the results without running anything.
The equity tables in `data/` are cached; `python scripts/compute_equity.py` regenerates them
(Monte Carlo, about 1 minute on 4 cores). eval7's sampler is not seeded, so regenerated equities differ
from the cached ones by Monte Carlo noise (mean absolute difference 0.003 in a test run), not bit for bit.

## How the model works

Whiteboard derivations are in **[docs/DERIVATIONS.md](docs/DERIVATIONS.md)**. In one paragraph:

* **Equity.** A 169×169 all-in equity matrix between hand classes (Monte Carlo, 20,000 deals per pair,
  [eval7](https://pypi.org/project/eval7/)), plus a card-removal matrix (live combos of class j given class i).
* **Opponents.** Each player behind 3-bets a share `t` and flats a share `c` of hands, cut from a
  strength ordering (3-bets: 75% best hands + 25% bluffs; flats: the band below). Flats shrink with
  open size: `c(s) = c_ref · (ref/s)^e`.
* **EV of an open** (relative to folding):
  `Σ_i reach_i · [c_i · EV_called + t_i · EV_vs_3bet] + P(all fold) · 1.5`,
  with `EV_called = R · equity · raked pot − cost`, where **R (realization)** is a heuristic for how
  much of its raw equity a hand converts postflop (position, suitedness, connectedness, strength).
  Facing a 3-bet, hero takes the best of fold / call / 4-bet jam.
* **Strategy.** Open every hand with EV > 0. Recommended size = the smallest size within 0.5 bb/100 of the best.

## Data

| Source | What | Used for | Licence |
|---|---|---|---|
| [PHH dataset](https://github.com/uoftcprg/phh-dataset), Pluribus subset ([Brown & Sandholm 2019](https://www.science.org/doi/10.1126/science.aay2400)) | 10,000 hands of 6-max 100bb NLHE, Pluribus vs professionals, **all hole cards shown**, no rake | Fitting opponent responses; measured opening frequencies | MIT |
| [GTO MAX AI free charts](https://gtomax.ai/free-poker-rta-charts/) | 5 RFI ranges, 6-max 100bb, raked | Benchmark | transcribed range strings, cited |
| [cpunk7385-sys/preflop-ranges](https://github.com/cpunk7385-sys/preflop-ranges) (RangeDrill) | 5 RFI ranges, 6-max 100bb, simplified | Second benchmark / chart-vs-chart reference | CC0 |

Both charts are published free charts whose solver settings are not stated, so I treat them as
"published charts", not verified solver output. The transcriptions match each source's stated
range widths exactly (checked in code). From the hand histories, `scripts/extract_decisions.py`
pulls out 31,615 raise-first-in decisions and 21,885 "facing a single open" decisions, and fixes
a **train/test split by session** (64 train sessions, 28 held out) used by every later step.

## Results

### 1. Opponent responses fitted from hand histories

Maximum likelihood per (opener, responder) seat pair plus one shared call elasticity, fitted on
train sessions and scored on held-out sessions ([full report](results/responses.md)):

| Model of how players respond to an open | Held-out log loss (nats/decision) |
|---|---|
| Pooled rates, no seat information | 0.734 |
| v1 hand-set guesses | 0.651 |
| Fitted per seat pair | 0.628 |
| **Fitted per seat pair + call elasticity** | **0.626** |

* Fitted call elasticity `e = 0.77` (95% profile-likelihood CI 0.6 to 1.0). The v1 guess of 1.0 is at the edge of the interval.
* The biggest miss in the guesses: the big blind defends far wider in this pool (flats 37% vs a UTG open
  and 47% vs a BTN open, against guesses of 24% and 36%). That is what you'd expect with no rake and elite players.
* Range-shape check (possible because hole cards are known): only **53%** of observed 3-bets are inside
  the top `t%` of hands, against the model's assumed 75%. Real 3-bet ranges are more mixed than the model assumes.

### 2. Do the opening ranges agree with independent benchmarks?

Metric: **weighted Jaccard overlap**, combos opened by both ÷ combos opened by either (1 = identical).
The analysis splits each comparison into **width** (how many hands) and **order** (which hands first):
"order only" opens the model's top hands by EV, cut at the benchmark's true width.

![Agreement summary](docs/img/agreement.png)

**A. Against the published charts** (raked game, like the model's base case):

| | UTG | HJ | CO | BTN | SB | Mean |
|---|---|---|---|---|---|---|
| Model v1 as shipped *(in-sample, see below)* | 0.65 | 0.68 | 0.73 | 0.85 | 0.65 | **0.71** |
| Model, held-out seat (leave-one-position-out refit) | 0.46 | 0.74 | 0.74 | 0.82 | 0.67 | **0.69** |
| Model order only, told the true width | 0.71 | 0.74 | 0.75 | 0.89 | 0.86 | **0.79** |
| Baseline: equity vs a random hand, told the true width | 0.58 | 0.64 | 0.70 | 0.76 | 0.75 | 0.69 |
| Reference: one chart vs the other | 0.82 | 0.87 | 0.91 | 0.97 | 0.85 | 0.88 |

**B. Against measured play in held-out Pluribus sessions.** Here the model is run in the matching
environment (rake 0, opponent responses fitted on the *training* sessions) **with nothing tuned to
these opening ranges**:

| | UTG | HJ | CO | BTN | SB | Mean |
|---|---|---|---|---|---|---|
| Model, frozen realization + fitted opponents | 0.52 | 0.72 | 0.76 | 0.48 | 0.46 | **0.59** |
| Model order only, told the true width | 0.75 | 0.73 | 0.77 | 0.83 | 0.47 | **0.71** |
| Baseline: equity vs a random hand, told the true width | 0.60 | 0.66 | 0.66 | 0.69 | 0.50 | 0.62 |
| Noise ceiling: train-session vs held-out-session frequencies | 0.91 | 0.93 | 0.90 | 0.91 | 0.60 | 0.85 |

The full tables, including decision accuracy on held-out hands and a refit variant, are in
[results/validation.md](results/validation.md).

**What this shows**

* **Ordering is the model's real contribution.** Cut at the right width, the model's hand order beats
  the equity baseline by about 0.10 Jaccard against the charts, and by 0.09 against held-out
  measured play, where nothing was tuned to the target. That closes 40 to 50% of the gap between the
  baseline and the reference (or noise ceiling).
* **Width is not robust.** With measured opponent behaviour, the frozen model opens 34% from UTG (measured: 18.5%)
  and 21% from the button (measured: 43%). In the base case, the hands between the 15th and 25th
  percentile at UTG are all within 0.1 bb of break-even, so ±30% in opponents' defence moves the UTG range
  from 32% to 7% of hands ([results/model.md](results/model.md), figure below). Refitting the three realization parameters
  does not fix this (leave-one-position-out refit: 0.69 vs charts, worse vs measured play), which points to
  model **structure** (heuristic realization, no multiway pots, the range-shape assumption above),
  not a bad parameter choice.
![Range width under changed assumptions](docs/img/sensitivity.png)

* **Small blind is the weakest seat.** Players in this pool limp a lot from the SB (650 of 2,538 decisions), and the model can't limp.

**Where the circularity is.** The v1 realization parameters were hand-tuned while looking at
published solver ranges, so the first row of table A (0.71) is an **in-sample** number, and its "order only" row is partly in-sample too. The leave-one-position-out
row (each seat scored with parameters fitted only on the other four seats) and everything in table B
are the honest out-of-sample numbers. The opponent fit uses only training sessions. Benchmark B is
measured from play, not from a solver, and its pool (an AI plus elite pros, no rake) is not "typical regulars".

## Limitations

* Realization is a heuristic, not a solved postflop game. This is the main reason the width is fragile.
* Heads-up postflop only: no multiway pots, squeezes or cold 4-bets. No limping.
* Opponents are a static population, with no adaptation or player-specific reads.
* The opponent fit comes from 10,000 hands of one unusual pool (Pluribus + pros, no rake). Open sizes
  in it only range from about 2 to 3bb, so the elasticity is weakly identified and may be confounded
  with who chooses which size.
* The published charts don't state their solver settings.
* **bb/100 figures are the model's EV under its own assumptions, not a measured win rate.**

## What I'd do next

1. Fit responses on a real-money population: the [HandHQ](https://zenodo.org/records/13997158) part of the
   PHH dataset has 21.6M hands from 25NL to 1000NL online games (CC BY 4.0, 1.9 GB). The parser here already reads PHH.
2. Replace the realization heuristic with values estimated from a postflop solver, or from showdown data.
3. Let villain ranges be fitted from hole cards (when shown) instead of a fixed 75/25 value/bluff shape.

## Repository layout

```
src/poker_quant/
  hands.py          169 hand classes, combos, range notation ("22+, A2s+, KQo")
  equity.py         Monte Carlo equity matrix, card-removal weights, multiway equity
  config.py         every modelling assumption (Config dataclass)
  model.py          EV of an open, realization, villain ranges, size choice
  handhistory.py    PHH parser -> raise-first-in and response decisions
  responses.py      maximum-likelihood fit of 3-bet / call rates and call elasticity
  validate.py       Jaccard, combo agreement, measured opening frequencies, decision accuracy
scripts/            the pipeline steps listed above
data/               cached equity tables, benchmark charts, extracted decisions, fitted responses
results/            responses.md, validation.md, model.md, opening_ranges.csv, sensitivity.csv, validation.json
docs/               DERIVATIONS.md and the figures
tests/              18 pytest tests: EV identities, v1 regression guard, parser, MLE recovery, metrics
```

`results/opening_ranges.csv` has, for every hand and seat: EV at the recommended size, open or fold,
the hand's own best size, the reply to a big-blind 3-bet (fold / call / 4-bet jam), and all-in
equity against 1, 2, 3 and 5 random hands.

## Resume bullet

> Built a Python model of 6-max No-Limit Hold'em opening strategy (Monte Carlo equity over 169×169 hand
> classes, card-removal-aware opponent ranges, rake). Fit opponent 3-bet/call rates by maximum likelihood on
> 21.9k decisions from 10,000 public hand histories (held-out log loss −3.8% vs hand-set priors). Validated the
> ranges against published charts and held-out play: the model's hand ordering beat an equity baseline
> out of sample (Jaccard 0.71 vs 0.62), while its range width proved sensitive to opponent assumptions.
