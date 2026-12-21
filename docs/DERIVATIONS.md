# Key derivations (whiteboard version)

Everything is in big blinds (bb) and measured **relative to folding**. Folding is the zero point.

Notation for one decision: hero opens to size `s` from a seat whose posted blind is `h`
(0 for UTG/HJ/CO/BTN, 0.5 for SB). `S` = effective stack (100). Blinds total 1.5.

---

## 1. EV of an open

Players behind act in order `1..n`. Each one, if everyone before them folded, folds, flats or 3-bets
with probabilities `f_i`, `c_i`, `t_i` (with `f_i + c_i + t_i = 1`).

The chance that the action reaches player `i` is the chance that everyone before them folded:

    reach_i = f_1 · f_2 · ... · f_(i-1)          (reach_1 = 1)

The open ends at the first player who doesn't fold, so the outcomes are disjoint:

    EV(open) = Σ_i reach_i · [ c_i · EV_called,i  +  t_i · EV_3bet,i ]  +  reach_(n+1) · 1.5

**Why "+1.5" when everyone folds?** If hero folds, hero loses `h`. If everyone folds to the open,
hero wins the blinds and gets their own blind back. Net change vs folding: `1.5 − h + h = 1.5`.
This is the same for every seat.

**Card removal.** `c_i` and `t_i` depend on hero's hand: holding an ace makes it less likely that a
villain has a hand containing an ace. The model counts the villain's range combos still live
given hero's two cards and divides by `C(50, 2) = 1225`.

## 2. EV when called: equity realization

When the villain flats, the pot heading to the flop is

    P = 2s + d,     d = 1.5 − h − b_v       (d = blind money from players no longer in the hand,
                                              b_v = villain's own blind)

If cards were simply dealt out with no more betting, hero would win `eq · P` on average
(`eq` = hero's all-in equity against the villain's calling range). Real postflop play is not
like that: being out of position, or holding a hand that can't stand pressure, means you
sometimes fold the best hand or get less value. **Realization** `R` is defined to absorb all of it:

    hero's expected share of the final pot  =  R · eq · P

`R > 1` means a hand earns more than its raw equity (in position, strong, playable);
`R < 1` means it earns less. Hero has already paid `s − h` more than folding would have cost:

    EV_called = R · eq · rake(P) − (s − h)

In this model `R` is a heuristic, not solved:

    R = base(in position? 0.95 : 0.75) + playability bonus (suited, connected, junk offsuit)
        + 0.40 · (eq − 0.5),    clipped to [0.3, 1.3]

In 3-bet pots the stack-to-pot ratio is low, so more hands go all-in and `R` moves halfway to 1.

**Rake**: `rake(P) = P − min(5% · 2P, 3bb)` (5%, 3bb cap, charged on a pot assumed to double after the
flop). Rake comes only from pots that see a flop.

## 3. EV when 3-bet to T: best of three replies

    fold :  −(s − h)
    call :  R₃ · eq₃ · rake(2T + d) − (T − h)
    jam  :  (1 − q) · (T + 1.5 − b_v)  +  q · [ eq_j · rake_allin(2S + d) − (S − h) ]

`q` = share of the villain's 3-bets that call a jam. When they fold, hero wins the villain's `T` plus
the dead blinds; vs folding that's `T + d + h = T + 1.5 − b_v`. When they call, it is a pure all-in:
hero gets `eq_j` of the final pot minus the full stack put in beyond the blind.

Hero takes `EV_3bet = max(fold, call, jam)` for each hand.

## 4. From per-hand EV to a strategy

* Open a hand iff `EV(open) > 0`.
* Score of a seat at size `s`: `bb/100 = 100 · Σ_h w_h · max(EV_h, 0)`, where `w_h` is the share
  of all 1326 combos in class `h` (6 for pairs, 4 suited, 12 offsuit). This is the model's own
  EV under its own assumptions, **not a win rate**.
* Recommended size: the smallest size within 0.5 bb/100 of the best (differences that small are
  inside the model's error).

## 5. Villain ranges

Villain ranges are cut from one ordering of the 169 hands (realized equity vs a top-20% range,
iterated to a fixed point). With 3-bet share `t` and flat share `c`:

* 3-bet range = top `0.75 t` (value) + a bluff slice of `0.25 t` taken from just below the flats
* flat range = the band from `0.75 t` to `0.75 t + c`

The hand histories let us check this shape (results/responses.md): only about 53% of observed 3-bets
fall inside the top `t%`, against the model's 75%, so real 3-bet ranges are more mixed than assumed.

## 6. Fitting opponent responses (maximum likelihood)

For a responder in seat `r` facing an open from seat `o` to size `s`:

    P(3-bet) = t_or
    P(flat)  = c_or · (ref / s)^e          (e = call elasticity, shared by all seat pairs)
    P(fold)  = 1 − P(3-bet) − P(flat)

Log-likelihood over the training decisions:

    ℓ = Σ_3bets log t  +  Σ_flats log(c · x)  +  Σ_folds log(1 − t − c · x),     x = (ref / s)^e

For fixed `e` this is concave in `(t, c)`, so each seat pair is solved by alternating 1-D searches;
`e` is then chosen by a 1-D search on the total. The 95% interval for `e` comes from the profile
likelihood ratio (`2·Δℓ < 3.84`). The score is mean held-out log loss per decision, `−(1/N) Σ log p(observed action)`.

## 7. Why the range *width* is fragile but the *order* is not

At UTG in the base case, the EV of the hand at the 15th percentile of all combos is 0.00 bb, and at
the 25th percentile it is −0.09 bb. A whole band of hands sits within a tenth of a big blind of
break-even, so small changes in assumed opponent behaviour or realization move the EV > 0 cut-off a
long way (±30% in opponents' defence moves the UTG range from 32% to 7% of hands). The *ranking* of
hands, in contrast, mostly comes from equity and playability, which are not in question. The
validation results show exactly this split.
