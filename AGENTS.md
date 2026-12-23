# monteloanco

**Goal:** represent each loan by a transition matrix, not a 1D credit score, so that simulating it reproduces long-term repayment and gives dollar profit with uncertainty.

**Now:** stage 1 of the three stages below, on the 100,000 loans we trained on. Each matrix is decoded from an embedding of 3 numbers per loan.

## Stages
1. **Reconstruct history.** The data is one snapshot per loan, with no monthly records. Fit a matrix to each loan, overfitting on purpose, so that simulating it shows what the portfolio looked like in every past month. Settled and defaulted loans should reproduce their known outcome. Young loans should stay close to the prior, as their outcome is not known yet. Start with the 100,000 sample, then use every loan.
2. **Predict from origination data.** Train a model (neural net or XGBoost) from credit-file and other origination data to the matrices or their embeddings. Because young loans count for what is known about them, originations right up to the snapshot can be used, unlike in a traditional scorecard. Validate on a temporal holdout.
3. **Simulate and project.** Simulate the holdout from predicted matrices up to the snapshot and compare with actuals, then carry on past it to project how the portfolio ends up.

## Principles
- Judge the model on simulated vs actual **total payments** and **last payment**, not a good/bad classifier.
- Monthly "actual" traces are interpolated on demand in `plots.py`, not stored, so use them in charts only, never as test targets.
- Every result must beat the untrained prior, which already gets within about 13% of total payments.
- Tests are few, high-level, local and on CPU. No CI for now.
- Notebooks only import, comment and chart. Logic belongs in `src/monteloanco/`.

## Layout
- `transitions.py`: the 8 states' prior matrix, and the decoder from embeddings to matrix offsets.
- `portfolio.py`: turns state transitions into payments, interest and balances. `payment_made` holds the payment rules, shared with the likelihood.
- `likelihood.py`: exact probability of a loan's four outcomes given its matrix, summed over every possible path, so training samples no states.
- `model.py`: the Pyro model and guide, with the full generative story in comments. `PRIOR_WEIGHT` sets how strongly loans are held to the prior.
- `simulation.py`: `simulate` (trained), `simulate_prior` (untrained baseline), `simulate_matrix` (one fixed matrix), and comparison with actuals.
- `data.py`, `training.py`, `scoring.py`, `plots.py`: everything else the notebooks use.
- Notebooks: `01_dataprep`, `02_demo`, `03_model` (train), `04_inspect` (matrices and scores), `05_simulate` (portfolio vs actuals).
- Data and weights are not in git. `01` needs the Kaggle CSV in `../lendingclub/`; the tests need `training.jsonl.gz`. `param_store.pt` holds everything needed to simulate, including the decoder.
- A loan's row number in `training.jsonl.gz` identifies its embedding, so after training never reorder the file, or reset the index of a subset you simulate.

## Commands
- `uv run jupyter lab`
- `uv run pytest`: trains on 2,000 loans for 300 steps, about 20 seconds.
- Training on all 100,000 loans takes about 0.7 seconds a step on CPU and settles in about 300 steps at a learning rate of 0.02.
- `uv run pytest -m slow -s`: checks `param_store.pt` on all 100,000 loans. This is the real measure of the model. Failures are reported as they are, since they depend on those weights.

Checks the fast run is known to fail are listed in `KNOWN_FAILURES` in `tests/conftest.py`. They are strict: when a change makes one pass, remove it from the list. Don't loosen tolerances to make a check pass.

## Baseline (23 December 2026, four-outcome likelihood)
| | Untrained prior | Fast suite: 2,000 loans, 300 steps | Full run: 100,000 loans, 600 steps | Target |
|---|---|---|---|---|
| Total payments, simulated / actual | 1.13 | 1.00 | 0.995 | within 5% |
| Last payment, simulated / actual | 1.82 | 1.27 | 1.25 | within 10% |
| Total payments, error per loan (RMSE) | $5,436 | $2,017 | $2,072 | 5% below prior |
| Last payment, error per loan (RMSE) | $6,704 | $2,796 | $2,892 | 5% below prior |
| Last payment month, error per loan (RMSE) | 10.3 | 3.8 | 4.1 | 5% below prior |
| Total payments, 90% interval coverage | 87% | 98% | 98% | 85-95% |
| Last payment, 90% interval coverage | 97% | 99% | 99% | 85-95% |
| Charged off, share of loans (actual 12%) | - | 8.4% | 8.4% | within 3 points |
| Profit, worst of 5 bands, share of amount lent | - | 7.0% | 5.4% | within 5% |

The prior column is for all loans. The full run uses `param_store.pt` as trained on CPU on that date, and passes 4 of the 9 slow checks. Its 12-month default score ranks unprofitable loans with AUC 0.98 on loans observed for 60 months and 0.95 on 36.

The previous model, trained on two outcomes for 50,000 steps, had 0.98 and $2,530 for total payments, and 1.07 and $2,025 for last payment. Last payment is not directly comparable, as it then meant the largest payment.

Coverage includes the observation noise the model assumes (`observation_std`, $600 for a 36-month loan). Without it, loans that pay exactly on schedule count as misses over a few dollars.

## Next: stage 1
**Sample known histories:** for historical reporting, sample paths given each loan's status and last payment month, not from the matrix alone, so settled and defaulted loans always end as they really did. From the matrix alone only 64% of charge-offs and 90% of payoffs do. `last_payment_paths` already has the probabilities needed.

**Let the matrix depend on loan age:** an offset that fades out over roughly the first 6-12 months, then a constant matrix.
- Parameterise it: a starting offset and a fade-out time, both learned. Share them across loans at first, as one snapshot per loan cannot identify an age effect for each.

**Hold young loans to a realistic prior**
- Loans that are current after 3 months or less now have a typical 12-month default probability of 0.4%, against 0.6% from the prior, falling to 0.1% after 24 months. This depends on `PRIOR_WEIGHT` (0.02, chosen on 2,000 loans): higher holds young loans closer but reproduces fewer known outcomes.
- The prior itself looks too optimistic: 20% of loans that have paid off or charged off were charged off. Learn it from the whole portfolio instead of fixing it by hand, so that "close to the prior" means close to average performance. Only fully matured vintages give an unbiased rate.

**Checks to add**
- Default and prepayment rates by age and vintage, simulated vs actual.
- Loans under 6 months old stay close to the prior, and get closer to their own outcome as they age.

**Known problems**
- Intervals are now too wide (98-99% coverage), probably because one constant matrix cannot fix when a loan pays off or defaults. Simulated last payments are 25% too high, probably for the same reason: payoffs that come too early are larger. An age effect and sampling known histories should both help.
- Charge-offs are 3.5 points too low.
- The likelihood leaves out extra interest from earlier, cured arrears. Under the prior matrix this moves under 0.5% of loans, all at the end of a 60-month term.
- The portfolio profit range is too narrow: $-317m to $-311m simulated against $-308m actual. Loans are simulated independently, so chance averages out and error shared across loans is not represented.

## Later: stages 2 and 3
- Stage 1 embeddings describe what happened, so two identical applications can have very different ones. Predicting their average need not simulate to the right default rate. Predict a spread of embeddings, or train the predictor directly on the payment likelihood, and pass on how uncertain each embedding is.
- Keep holdout loans out of stage 2 training, and out of the shared decoder. For a true backtest, training outcomes must also be known before the holdout begins.
- Beat a simple benchmark using only grade, term and interest rate.
- Start projections from each loan's current status and balance, not from origination.
- Add a shock shared across loans, by vintage or calendar month, so portfolio ranges are realistic.
