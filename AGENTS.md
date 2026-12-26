# monteloanco

**Goal:** represent each loan by a transition matrix, not a 1D credit score, so that simulating it reproduces long-term repayment and gives dollar profit with uncertainty.

**Now:** one Pyro model that predicts from interest rate and term (step 2 of the six below). It is trained on the 39,492 loans of our 100,000 sample issued before 2016, and checked on the 60,508 issued since.

## Design
One model covers reconstructing history, scoring applications and projecting the portfolio:
```
z       ~ Normal(f(origination data), 1)    # 3 numbers per loan. f is the scorecard, a small network
matrix  = hand-set matrix + decoder(z)      # decoder shared by all loans
age effect                                  # 6 numbers shared by all loans
outcomes ~ exact likelihood(matrix, age effect)
guide:  q(z | origination data, outcomes)   # one network shared by all loans
```

The age effect changes an up-to-date loan's chances of paying off and of falling into arrears. Each has a starting offset that fades out, plus a slope over the share of the term elapsed. Both parts are needed: among loans issued before 2016, arrears build up over the first months then level off, but payoffs keep rising to the end of the term (0.7% to 5% a month on 36-month loans).

| Question | Use |
|---|---|
| How will a new application perform? | `predict`: the model alone |
| What did a past loan's history look like? | `reconstruct`: the guide, then paths sampled to end in the known outcomes |
| How will an existing loan continue? | Not built: the guide, then simulate on from its current status and balance |

- The guide has seen the outcomes, so anything using it is a reconstruction. Only `predict` may be scored as a prediction.
- Don't overfit matrices or weight down the prior to reproduce outcomes. That exaggerates the matrices `f` would learn from, so predicted risks would not be calibrated. Sampling known histories reproduces outcomes instead.

## Steps
Each should beat the last on the temporal holdout.
1. **No inputs (done).** Learns the portfolio's average matrix.
2. **Interest rate and term, and the age effect (done).**
3. **Sub-grade and loan terms (next).** Add sub-grade and amount to `FEATURES`. Sub-grade is a good enough proxy for credit quality for now, so the full credit file can wait.
4. **Project existing loans to maturity (next).** Start from each loan's current status and balance, using the guide's embedding, and carry on to the end of the term. The snapshot has no later outcomes, so check projected payoff and charge-off rates at each age against older loans of the same term and sub-grade that have already reached that age. Don't test by projecting from a reconstructed earlier status, as that already contains the outcome.
5. **Simulate new loans to maturity** from their inputs alone (sub-grade, amount, rate, term).
6. **Full credit file (later).** Beat step 3, and sub-grade's AUC of 0.677 for charge-offs among 2016 loans. Use only fields known at origination.

Lending Club's grade and interest rate are allowed as inputs, as the first aim is to forecast profit on loans already priced. `train(features=...)` can leave them out, for a scorecard that approves or prices loans itself.

## Principles
- Judge the model on simulated vs actual **total payments** and **last payment**, not a good/bad classifier.
- Monthly "actual" traces are interpolated on demand in `plots.py`, not stored, so use them in charts only, never as test targets.
- Every prediction must beat the untrained, hand-set matrix, which already gets within about 13% of total payments.
- Tests are few, high-level, local and on CPU. No CI for now.
- Notebooks only import, comment and chart. Logic belongs in `src/monteloanco/`.

## Layout
- `transitions.py`: the 8 states' hand-set matrix, the decoder from embeddings to matrix offsets, and the age effect.
- `portfolio.py`: turns state transitions into payments, interest and balances. `payment_made` holds the payment rules, shared with the likelihood.
- `likelihood.py`: exact probability of a loan's four outcomes given its matrix, summed over every possible path, so training samples no states. `sample_known_path` samples from those same paths.
- `model.py`: the Pyro model and guide, with the full generative story in comments.
- `simulation.py`: `predict`, `reconstruct`, `simulate_prior` (untrained baseline), `simulate_matrix` (one fixed matrix), and comparison with actuals.
- `data.py`, `training.py`, `scoring.py`, `plots.py`: everything else the notebooks use.
- Notebooks: `01_dataprep`, `02_demo`, `03_model` (train), `04_inspect` (matrices and scores), `05_simulate` (portfolio vs actuals).
- Data and weights are not in git. `01` needs the Kaggle CSV in `../lendingclub/`; the tests need `training.jsonl.gz`. `param_store.pt` holds the scorecard, decoder, age effect and guide networks and the names of the features they use, and works on any loans in any order.

## Commands
- `uv run jupyter lab`
- `uv run pytest`: trains on 2,000 loans issued before 2016 and checks 2,000 issued since, about 25 seconds.
- Training on every loan issued before 2016 takes 600 steps, about 90 seconds on CPU.
- `uv run pytest -m slow -s`: checks `param_store.pt` on every holdout loan, about a minute. Never train those weights on loans issued since `HOLDOUT_START`. Failures are reported as they are, since they depend on those weights.

Checks the fast run is known to fail are listed in `KNOWN_FAILURES` in `tests/conftest.py`. They are strict: when a change makes one pass, remove it from the list. Don't loosen tolerances to make a check pass.

## Baseline (26 December 2026, rate, term and age effect, 60,508 holdout loans)
| | Untrained matrix | `predict` | Target | `reconstruct` |
|---|---|---|---|---|
| Total payments, simulated / actual | 1.18 | 1.002 | within 5% | 0.994 |
| Last payment, simulated / actual | 1.84 | 1.01 | within 10% | 1.10 |
| Total payments, error per loan (RMSE) | $5,285 | $4,745 | 5% below untrained | $879 |
| Last payment, error per loan (RMSE) | $6,471 | $5,607 | 5% below untrained | $2,179 |
| Last payment month, error per loan (RMSE) | 7.2 | 7.0 | 5% below untrained | 0.0 |
| Total payments, 90% interval coverage | 89% | 92% | 85-95% | 97% |
| Last payment, 90% interval coverage | 97% | 94% | 85-95% | 95% |
| Paid off, share of loans (actual 29.4%) | 44.2% | 28.1% | within 3 points | 29.4% |
| Charged off, share of loans (actual 8.4%) | 1.0% | 6.7% | within 3 points | 8.3% |
| Charge-offs, riskiest of 5 bands (actual 16.2%) | - | 12.7% | within 3 points | - |
| Profit, worst of 5 bands, share of amount lent | - | 5.1% | within 5% | - |
| Portfolio profit to the snapshot (actual -$346m) | - | -$347m to -$343m | - | - |

`predict` fails 4 of the slow checks: last payment month, profit by band (narrowly), charge-offs by risk band, and charge-off rates by age. The near-exact portfolio totals are partly luck: charge-offs and early payoffs are both too low on the holdout, and the errors offset.

**Gains so far**, error per loan in total payments on the same 20,000 holdout loans: no inputs $4,921, rate and term $4,822, age effect $4,758. Before the age effect, last payments were 34% too high.

Among 2016 loans, 12-month default probability ranks charge-offs with AUC 0.678, against 0.675 for interest rate and 0.677 for sub-grade.

Reconstructed histories end in the right status for 100% of payoffs and 98% of charge-offs. `reconstruct` uses each loan's outcomes, so never compare it with predictions.

Coverage includes the observation noise the model assumes (`observation_std`, $600 for a 36-month loan). Without it, loans that pay exactly on schedule count as misses over a few dollars.

## Known problems
- **Loans issued since 2016 behave differently from earlier ones.** They charge off more (8.4% against 6.7% simulated) and pay off faster in their first year (1.25% a month against 1.01%). On earlier loans the model fits both rates by age closely, so this is a change over time, not the shape of the age effect. The credit file may explain some of it. The rest needs a shock shared by vintage or calendar month, which would also give the portfolio profit range a realistic width. Loans are simulated independently, so it is now too narrow.
- **High-risk loans charge off too little:** 26% of grade G simulated against 34%, and 24% of F against 32%.
- **Outcomes say little about one loan.** With one snapshot per loan, letting loans differ without origination data improved the held-out log likelihood by only 0.0016 per loan. So nearly all differences between loans come from `f`, and the guide moves embeddings only slightly.
- **Reconstructed last payments are still 10% too high**, though the month is right. Likely a payment rule: borrowers who settle early may pay part of the balance beforehand.
- **Too many loans are late:** 3.4% simulated against 2.2%.
- The likelihood leaves out extra interest from earlier, cured arrears.

## Checks to add
- Default and prepayment rates by vintage, simulated vs actual (by age is done).
- For a true backtest, training outcomes must also be known before the holdout begins. For now they are taken from the 2019 snapshot, so training loans have seen the same years as the holdout.
