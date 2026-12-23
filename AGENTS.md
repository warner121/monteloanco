# monteloanco

**Goal:** represent each loan by a transition matrix, not a 1D credit score, so that simulating it reproduces long-term repayment and gives dollar profit with uncertainty.

**Now:** portfolio simulation of the loans we trained on. Each matrix is decoded from an embedding of 3 numbers per loan. **Later:** use those embeddings as targets for a separate model using credit-file inputs.

## Principles
- Judge the model on simulated vs actual **total payments** and **last payment**, not a good/bad classifier.
- Monthly "actual" traces are interpolated, so use them in charts only, never as test targets.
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
| Last payment, simulated / actual | about 1.8 | 1.10 | 1.07 | within 10% |
| Total payments, 90% interval coverage | 56% | 29% | not measured | 85-95% |
| Last payment, 90% interval coverage | 86% | 78% | not measured | 85-95% |

The first two columns are from the fast suite's sample. The full run is from the outputs committed in March 2026 (`130396f`), using one simulation per loan. In that run the 12-month default score separates profitable from unprofitable loans well; in the fast run it does not (AUC 0.38 on 36-month loans), so don't judge ranking from short runs.

## Next: model work (dedicated sessions)
- Run the slow suite on the 50,000-step weights to measure coverage and profit by band.
- Intervals look far too narrow: in short runs, training makes coverage worse, not better.
- In short runs, profit of the band with the highest simulated return is overstated by about 21% of the amount lent.
- `get_last_payment` returns the largest payment, not the last one.
- Payments are not capped at the outstanding balance, so loans keep paying past their term. This is masked today but must be fixed before simulating to maturity.
- Find out how few steps or loans are needed for good ranking, so the fast suite can test it.
