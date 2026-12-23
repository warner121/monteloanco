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
- `portfolio.py`: turns state transitions into payments, interest and balances.
- `model.py`: the Pyro model and guide, with the full generative story in comments. Running the trained guide alone simulates from the posterior.
- `simulation.py`: `simulate` (trained), `simulate_prior` (untrained baseline), `simulate_matrix` (one fixed matrix), and comparison with actuals.
- `data.py`, `training.py`, `scoring.py`, `plots.py`: everything else the notebooks use.
- Notebooks: `01_dataprep`, `02_demo`, `03_model` (train), `04_inspect` (matrices and scores), `05_simulate` (portfolio vs actuals).
- Data and weights are not in git. `01` needs the Kaggle CSV in `../lendingclub/`; the tests need `training.jsonl.gz`. `param_store.pt` holds everything needed to simulate, including the decoder.
- A loan's row number in `training.jsonl.gz` identifies its embedding, so after training never reorder the file, or reset the index of a subset you simulate.

## Commands
- `uv run jupyter lab`
- `uv run pytest`: trains on 2,000 loans for 300 steps, about 30 seconds.
- `uv run pytest -m slow -s`: checks `param_store.pt` on all 100,000 loans. This is the real measure of the model. Failures are reported as they are, since they depend on those weights.

Checks the fast run is known to fail are listed in `KNOWN_FAILURES` in `tests/conftest.py`. They are strict: when a change makes one pass, remove it from the list. Don't loosen tolerances to make a check pass.

## Baseline (December 2026)
| | Untrained prior | Fast suite: 2,000 loans, 300 steps | Full run: 100,000 loans, 50,000 steps | Target |
|---|---|---|---|---|
| Total payments, simulated / actual | 1.13 | 1.06 | 0.98 | within 5% |
| Last payment, simulated / actual | 1.84 | 1.10 | 1.07 | within 10% |
| Total payments, error per loan (RMSE) | $5,436 | $4,671 | $2,530 | 5% below prior |
| Last payment, error per loan (RMSE) | $6,743 | $1,845 | $2,025 | 5% below prior |
| Total payments, 90% interval coverage | 87% | 79% | 81% | 85-95% |
| Last payment, 90% interval coverage | 96% | 94% | 89% | 85-95% |
| Profit, worst of 5 bands, share of amount lent | - | 22% | 5.1% | within 5% |

Errors are not comparable between the fast and full columns, which use different loans. The prior column is for all loans. The full run uses the weights saved on 6 March 2026 (`130396f`), and passes 5 of the 7 slow checks.

Coverage includes the observation noise the model assumes (`observation_std`, $600 for a 36-month loan). Without it, loans that pay exactly on schedule count as misses over a few dollars.

In the full run the 12-month default score ranks unprofitable loans well: AUC 0.93 on loans observed for 60 months and 0.77 on 36. In the fast run it does not (0.38 on 36 months), so don't judge ranking from short runs.

## Next: stage 1
**Fix the simulator first**
- Cap payments at the outstanding balance, so loans stop paying at term. This is masked today but must be fixed before simulating to maturity.
- Make `get_last_payment` return the last payment. It returns the largest one now.

**Fit four outcomes, not two:** total paid, last payment amount, `last_pymnt_month` and `loan_status`.
- Use one joint likelihood, not a weighted sum of losses, so there are no weights to tune.
- Status and last payment month depend only on the path through the states. A month without a payment always moves a loan one state worse, so after the last payment the path is fixed until charge-off. Their joint probability can therefore be computed exactly from the matrix by a forward pass over months, without sampling, which should also give less noisy gradients. The two dollar amounts stay as they are, compared with simulated paths.
- Map each `loan_status` to the states it allows. Fully Paid means state 0, or still current at the end of term. "Late (31-120 days)" covers several states. Allow for some mismatch in timing, as reported status and our monthly states will not line up exactly.
- For historical reporting, sample paths given the known status and last payment month, not from the matrix alone, so settled and defaulted loans always end as they really did.
- `loan_status` is not in `training.jsonl.gz` yet. Add it in `data.py` without changing the row order.

**Let the matrix depend on loan age:** an offset that fades out over roughly the first 6-12 months, then a constant matrix.
- Parameterise it: a starting offset and a fade-out time, both learned. Share them across loans at first, as one snapshot per loan cannot identify an age effect for each.

**Hold young loans to a realistic prior**
- They are not held to it today. For the typical loan observed for 3 months or less, the trained matrix never leaves "current" and gives a 12-month default probability of 0.0%, against 0.6% from the prior. Find out why. One suspect is the shared decoder, which can move every loan at once, including those with little data.
- The prior itself looks too optimistic: 20% of loans that have paid off or charged off were charged off. Learn it from the whole portfolio instead of fixing it by hand, so that "close to the prior" means close to average performance. Only fully matured vintages give an unbiased rate.

**Checks to add**
- Default and prepayment rates by age and vintage, simulated vs actual.
- Loans under 6 months old stay close to the prior (fails today), and get closer to their own outcome as they age.

**Known problems**
- Total-payment intervals miss mostly on loans that paid less than scheduled without a large final payment (16% of loans): coverage is about 45%, against 72% for loans with a large last payment and 96% for those on schedule.
- The portfolio profit range is far too narrow: $-338m to $-336m simulated against $-308m actual. Loans are simulated independently, so chance averages out and error shared across loans is not represented.
- Find out how few steps or loans are needed for good ranking, so the fast suite can test it.

## Later: stages 2 and 3
- Stage 1 embeddings describe what happened, so two identical applications can have very different ones. Predicting their average need not simulate to the right default rate. Predict a spread of embeddings, or train the predictor directly on the payment likelihood, and pass on how uncertain each embedding is.
- Keep holdout loans out of stage 2 training, and out of the shared decoder. For a true backtest, training outcomes must also be known before the holdout begins.
- Beat a simple benchmark using only grade, term and interest rate.
- Start projections from each loan's current status and balance, not from origination.
- Add a shock shared across loans, by vintage or calendar month, so portfolio ranges are realistic.
