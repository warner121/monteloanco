# monteloanco

**Goal:** represent each loan by a transition matrix, not a 1D credit score, so that simulating it reproduces long-term repayment and gives dollar profit with uncertainty.

**Now:** portfolio simulation of the loans we trained on. **Later:** compress each matrix to about 3 numbers, as targets for a separate model using credit-file inputs.

## Principles
- Judge the model on simulated vs actual **total payments** and **last payment**, not a good/bad classifier.
- Monthly "actual" traces are interpolated, so use them in charts only, never as test targets.
- Every result must beat the untrained prior, which already gets within about 10% of total payments.
- Tests are few, high-level, local and on CPU. No CI for now.
- Notebooks only import, comment and chart. Logic belongs in `src/monteloanco/`.

## Layout
- `transitions.py`: the 8 states' transition matrices. `TrainedTransition` simulates trained loans; `LearnedTransition` is for training, and in the model draws loan offsets from the prior.
- `portfolio.py`: turns state transitions into payments, interest and balances.
- `model.py`: the Pyro model and guide.
- `data.py`, `training.py`, `simulation.py`, `scoring.py`, `plots.py`: everything around it, as used by the notebooks.
- Notebooks: `01_dataprep`, `02_demo`, `03_model` (train), `04_inspect` (matrices and scores), `05_simulate` (portfolio vs actuals).
- Data and weights are not in git. `01` needs the Kaggle CSV in `../lendingclub/`; the tests need `training.jsonl.gz`.
- A loan's row number in `training.jsonl.gz` identifies its trained offsets, so after training never reorder the file, or reset the index of a subset you simulate.

## Commands
- `uv run jupyter lab`
- `uv run pytest`: trains on 2,000 loans, about 30 seconds.
- `uv run pytest -m slow -s`: checks `param_store.pt` on all 100,000 loans. Failures are reported as they are, since they depend on those weights.

Checks the model is known to fail are listed in `KNOWN_FAILURES` in `tests/conftest.py`. They are strict: when a fix makes one pass, remove it from the list. Don't loosen tolerances to make a check pass.

## Baseline (December 2026, fast suite)
| | Prior | Trained, offsets from prior (old) | Trained offsets (current) | Target |
|---|---|---|---|---|
| Total payments, simulated / actual | 1.10 | 1.07 | 1.06 | within 5% |
| Last payment, simulated / actual | 1.13 | 0.62 | 1.03 | within 10% |
| Total payments, 90% interval coverage | 51% | 41% | 21% | 85-95% |
| Last payment, 90% interval coverage | 84% | 78% | 72% | 85-95% |

The local `param_store.pt` comes from a 50-step CPU run and is barely better than the prior. The weights from the earlier 50,000-step GPU run were not found in the repo.

## Next: model work (dedicated sessions)
- Intervals are far too narrow: training makes coverage worse, not better.
- Profit of the band with the highest simulated return is overstated by about 23% of the amount lent.
- Risk ranking by 12-month default probability came out inverted in small runs, and charge-off nearly vanished after 50,000 steps. Find out why.
- `get_last_payment` returns the largest payment, not the last one.
- Payments are not capped at the outstanding balance, so loans keep paying past their term. This is masked today but must be fixed before simulating to maturity.
- Review whether two observed numbers per loan can support 64 offsets; then try about 3 dimensions.
