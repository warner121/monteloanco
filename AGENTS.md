# monteloanco

**Goal:** represent each loan by a transition matrix, not a 1D credit score, so that simulating it reproduces long-term repayment and gives dollar profit with uncertainty.

**Now:** one Pyro model, without origination data yet (step 1 of the four below), trained on 100,000 loans.

## Design
One model covers reconstructing history, scoring applications and projecting the portfolio:
```
z       ~ Normal(f(origination data), 1)    # 3 numbers per loan. f is the scorecard, and is 0 for now
matrix  = hand-set matrix + decoder(z)      # decoder shared by all loans
outcomes ~ exact likelihood(matrix)
guide:  q(z | outcomes)                     # one network shared by all loans
```

| Question | Use |
|---|---|
| How will a new application perform? | `predict`: the model alone |
| What did a past loan's history look like? | `reconstruct`: the guide, then paths sampled to end in the known outcomes |
| How will an existing loan continue? | Not built: the guide, then simulate on from its current status and balance |

- The guide has seen the outcomes, so anything using it is a reconstruction. Only `predict` may be scored as a prediction.
- Don't overfit matrices or weight down the prior to reproduce outcomes. That exaggerates the matrices `f` would learn from, so predicted risks would not be calibrated. Sampling known histories reproduces outcomes instead.

## Steps
Each should beat the last, from step 2 on a temporal holdout.
1. **No inputs (done).** Learns the portfolio's average matrix.
2. **Interest rate and term.** Add `f`, and pass the same data to the guide.
3. **Full credit file.** Add the fields to `training.jsonl.gz` in `01_dataprep`. Beat a simple benchmark using only grade, term and interest rate. Use only fields known at origination.
4. **Project.** Simulate the holdout to the snapshot and compare with actuals, then carry on past it.

Lending Club's grade and interest rate are allowed as inputs, as the first aim is to forecast profit on loans already priced. Keep them easy to leave out, for a scorecard that approves or prices loans itself.

## Principles
- Judge the model on simulated vs actual **total payments** and **last payment**, not a good/bad classifier.
- Monthly "actual" traces are interpolated on demand in `plots.py`, not stored, so use them in charts only, never as test targets.
- Every prediction must beat the untrained, hand-set matrix, which already gets within about 13% of total payments.
- Tests are few, high-level, local and on CPU. No CI for now.
- Notebooks only import, comment and chart. Logic belongs in `src/monteloanco/`.

## Layout
- `transitions.py`: the 8 states' hand-set matrix, and the decoder from embeddings to matrix offsets.
- `portfolio.py`: turns state transitions into payments, interest and balances. `payment_made` holds the payment rules, shared with the likelihood.
- `likelihood.py`: exact probability of a loan's four outcomes given its matrix, summed over every possible path, so training samples no states. `sample_known_path` samples from those same paths.
- `model.py`: the Pyro model and guide, with the full generative story in comments.
- `simulation.py`: `predict`, `reconstruct`, `simulate_prior` (untrained baseline), `simulate_matrix` (one fixed matrix), and comparison with actuals.
- `data.py`, `training.py`, `scoring.py`, `plots.py`: everything else the notebooks use.
- Notebooks: `01_dataprep`, `02_demo`, `03_model` (train), `04_inspect` (matrices and scores), `05_simulate` (portfolio vs actuals).
- Data and weights are not in git. `01` needs the Kaggle CSV in `../lendingclub/`; the tests need `training.jsonl.gz`. `param_store.pt` holds the decoder and the guide network, and works on any loans in any order.

## Commands
- `uv run jupyter lab`
- `uv run pytest`: trains on 2,000 loans and checks 2,000 others, about 15 seconds.
- Training on all 100,000 loans takes 600 steps, about 40 seconds on CPU.
- `uv run pytest -m slow -s`: checks `param_store.pt` on all 100,000 loans, about 90 seconds. These are the loans it was trained on, so this is not a holdout. Failures are reported as they are, since they depend on those weights.

Checks the fast run is known to fail are listed in `KNOWN_FAILURES` in `tests/conftest.py`. They are strict: when a change makes one pass, remove it from the list. Don't loosen tolerances to make a check pass.

## Baseline (26 December 2026, no inputs, 100,000 loans)
| | Untrained matrix | `predict` | Target | `reconstruct` |
|---|---|---|---|---|
| Total payments, simulated / actual | 1.13 | 1.02 | within 5% | 0.997 |
| Last payment, simulated / actual | 1.80 | 1.27 | within 10% | 1.10 |
| Total payments, error per loan (RMSE) | $5,445 | $5,120 | 5% below untrained | $763 |
| Last payment, error per loan (RMSE) | $6,650 | $5,828 | 5% below untrained | $2,237 |
| Last payment month, error per loan (RMSE) | 10.3 | 10.1 | 5% below untrained | 0.0 |
| Total payments, 90% interval coverage | 88% | 94% | 85-95% | 98% |
| Last payment, 90% interval coverage | 97% | 97% | 85-95% | 94% |
| Charged off, share of loans (actual 11.9%) | 1.3% | 10.7% | within 3 points | 11.7% |
| Profit, worst of 5 bands, share of amount lent | - | 8.1% | within 5% | - |
| Portfolio profit (actual -$308m) | - | -$290m to -$285m | - | -$312m |

`predict` fails 4 of the slow checks, the same 4 the fast run is known to fail. Only the `predict` column is comparable with future predictions. The previous model's results (RMSE $2,072 for total payments) used each loan's own outcomes, so compare them with `reconstruct`.

Reconstructed histories end in the right status for 100% of payoffs and 98% of charge-offs. The previous model managed 90% and 64%.

Coverage includes the observation noise the model assumes (`observation_std`, $600 for a 36-month loan). Without it, loans that pay exactly on schedule count as misses over a few dollars.

## Known problems
- **Loans barely differ yet.** One snapshot per loan says almost nothing about how loans differ: fitted without a guide, letting them differ improves the held-out log likelihood by only 0.0016 per loan. The guide finds even less, so the embeddings are nearly unused. Differences must come from origination data, so check this again at step 2. Until then `04_inspect`'s scores rank loans by outcome but differ very little.
- **Last payments are 27% too high**, probably because early payoffs come too soon under a constant matrix. Let the matrix depend on loan age: a starting offset that fades out over roughly 6-12 months, shared by all loans.
- **Reconstructed last payments are still 10% too high**, though the month is right. Likely a payment rule: borrowers who settle early may pay part of the balance beforehand.
- **Too many loans are late:** 4% simulated against 1.4%, and 2.4 points too few are current.
- The likelihood leaves out extra interest from earlier, cured arrears.
- The portfolio profit range is too narrow and misses the actual. Loans are simulated independently, so error shared across loans is not represented. Add a shock shared by vintage or calendar month.

## Checks to add
- Default and prepayment rates by age and vintage, simulated vs actual.
- Temporal holdout, from step 2. For a true backtest, training outcomes must also be known before the holdout begins.
