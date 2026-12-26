# monteloanco

**Goal:** represent each loan by a transition matrix, not a 1D credit score, so that simulating it reproduces long-term repayment and gives dollar profit with uncertainty.

**Now:** one Pyro model that simulates loans from sub-grade, term and amount, and projects open loans to maturity (steps 1-5 of the six below). It is trained on the 78,136 loans of our 100,000 sample issued before 2018, and checked on the 21,864 issued in 2018.

**No waiting for loans to mature:** there is no good/bad cut-off anywhere. Each loan is trained on and checked against wherever it had got to at the March 2019 snapshot, over exactly the months it was observed (3 or more). `HOLDOUT_START` sets the split and can move freely.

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
| How will an existing loan continue? | `project`: the guide, then simulate on from its known status and balance |
| How will a new loan end up? | `predict(to_maturity(loans))` |

- The guide has seen the outcomes, so anything using it is a reconstruction. Only `predict` may be scored as a prediction.
- Don't overfit matrices or weight down the prior to reproduce outcomes. That exaggerates the matrices `f` would learn from, so predicted risks would not be calibrated. Sampling known histories reproduces outcomes instead.

## Steps
Each should beat the last on the temporal holdout.
1. **No inputs (done).** Learns the portfolio's average matrix.
2. **Interest rate and term, and the age effect (done).**
3. **Sub-grade and loan terms (done).** Sub-grade is a good enough proxy for credit quality for now. Interest rate still drives payments, but is left out of `DEFAULT_FEATURES`: it nearly repeats sub-grade, and Lending Club changed the rate it charged each sub-grade, so using both understated high-risk losses.
4. **Project existing loans to maturity (done).** The snapshot has no later outcomes, so check projections against older loans that have already reached the same age. Don't test by projecting from a reconstructed earlier status, as that already contains the outcome.
5. **Simulate new loans to maturity (done)** from their inputs alone.
6. **Full credit file (later).** Beat step 3. Use only fields known at origination.

`train(features=...)` chooses the inputs, for example to leave sub-grade out of a scorecard that approves or prices loans itself.

**Next:** partial prepayments, then a shock shared by vintage or calendar month (see Known problems).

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
- `simulation.py`: `predict`, `reconstruct`, `project`, `to_maturity`, `simulate_prior` (untrained baseline), `simulate_matrix` (one fixed matrix), and comparison with actuals.
- `data.py`, `training.py`, `scoring.py`, `plots.py`: everything else the notebooks use.
- Notebooks: `01_dataprep`, `02_demo`, `03_model` (train), `04_inspect` (matrices and scores), `05_simulate` (portfolio vs actuals).
- Data and weights are not in git. `01` needs the Kaggle CSV in `../lendingclub/`; the tests need `training.jsonl.gz`. `param_store.pt` holds the scorecard, decoder, age effect and guide networks and the names of the features they use, and works on any loans in any order.

## Commands
- `uv run jupyter lab`
- `uv run pytest`: trains on 2,000 loans issued before 2018 and checks 2,000 issued since, about 25 seconds.
- Training on every loan issued before 2018 takes 600 steps, about 80 seconds on CPU. No GPU is needed: steps use random batches of 10,000 loans, so more loans hardly change this.
- `uv run pytest -m slow -s`: checks `param_store.pt` on every holdout loan, about 15 seconds. Never train those weights on loans issued since `HOLDOUT_START`. Failures are reported as they are, since they depend on those weights.

Checks the fast run is known to fail are listed in `KNOWN_FAILURES` in `tests/conftest.py`. They are strict: when a change makes one pass, remove it from the list. Don't loosen tolerances to make a check pass.

## How the snapshot reports status
Two rules matter for young loans. Getting them wrong hardly shows on mature ones.
- Loans are charged off after 5 months without a payment, so state 6 counts as charged off.
- About 6% of Current loans last paid the month before the snapshot. That payment is still to post, not missed, so `prepare_snapshot` ends what is known about them a month earlier.

## Baseline (26 December 2026, 21,864 loans issued in 2018, 3 to 14 months old)
| | Untrained matrix | `predict` | Target | `reconstruct` |
|---|---|---|---|---|
| Total payments, simulated / actual | 1.33 | 1.013 | within 5% | 0.982 |
| Last payment, simulated / actual | 2.30 | 1.15 | within 10% | 1.07 |
| Total payments, error per loan (RMSE) | $4,815 | $4,256 | 5% below untrained | $1,085 |
| Last payment, error per loan (RMSE) | $5,336 | $4,553 | 5% below untrained | $1,783 |
| Last payment month, error per loan (RMSE) | 2.02 | 1.92 | 5% below untrained | 0.0 |
| Total payments, 90% interval coverage | 94% | 93% | 85-95% | 95% |
| Last payment, 90% interval coverage | 98% | 96% | 85-95% | 98% |
| Paid off (actual 9.4%) | 21.7% | 9.8% | within 3 points | 9.4% |
| Current (actual 86.5%) | 75.9% | 86.4% | within 3 points | 86.6% |
| Late (actual 2.2%) | 1.8% | 2.5% | within 3 points | 2.3% |
| Charged off (actual 1.8%) | 0.6% | 1.2% | within 3 points | 1.8% |

`predict` fails 4 of the slow checks: last payment total, coverage (narrowly) and month, and charge-off rates by age. `reconstruct` fails 1, on total payments. Results on earlier commits used other holdouts, so are not comparable.

**Projection**, checked on 13,209 matured 36-month loans issued since 2015 and projected from month 12: later payments 22.0 installments against 21.8 actual, and charge-offs 10.0% against 11.9%. These loans were trained on.

**Forecast for all 100,000 loans:** the 40,290 still open owe $419m and are projected to pay $434m more, for a lifetime profit of about $125m on $1,504m lent, before recoveries. Lifetime charge-offs for 2018 loans are 5% for grade A, 20% for C and 37% for E, against 6%, 21% and 38% for 2015 loans, most of which have finished.

Coverage includes the observation noise the model assumes (`observation_std`, $600 for a 36-month loan). Without it, loans that pay exactly on schedule count as misses over a few dollars.

## Known problems
- **Partial prepayments are not modelled.** About 3% of current 2018 loans have paid 1.5 or more installments ahead of schedule. This makes reconstructed totals 2% low, and probably last payments too high, as what is left to settle is smaller.
- **Early charge-offs are too low:** 0.12% a month in months 1-3 against 0.20%, and 0.20% against 0.32% in months 4-6.
- **Portfolio ranges are far too narrow.** Loans are simulated independently, so a bad year that hits all of them is not represented. Don't present the ranges as the real uncertainty. Loans issued in 2016 also did worse than earlier ones of the same grade. Add a shock shared by vintage or calendar month.
- **Outcomes say little about one loan.** With one snapshot per loan, letting loans differ without origination data improved the held-out log likelihood by only 0.0016 per loan. So a projection depends mostly on a loan's inputs, status, balance and age.
- Recoveries after charge-off are left out of profit.
- The likelihood leaves out extra interest from earlier, cured arrears.

## Checks to add
- Payoff and charge-off rates by vintage, simulated vs actual (by age is done).
- Training outcomes come from the same snapshot as the holdout's, so training loans have seen the same months of 2018-19. This tests new loans, not a future economy.
