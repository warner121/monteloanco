# monteloanco

**Goal:** represent each loan by a transition matrix, not a 1D credit score, so that simulating it reproduces long-term repayment and gives dollar profit with uncertainty.

**Detecting past arrears is a core aim**, not a detail. A loan that fell behind and caught up ends with the same status as one that never struggled, and a good/bad score treats them alike. The matrix can tell them apart, through the arrears, extra interest and late fees along the way. These speak to affordability: whether a borrower could keep up without difficulty, not only whether the lender was repaid. UK rules (the FCA's CONC 5.2A) require lenders to assess affordability as well as credit risk.
- Judge every change on how well it finds past arrears, as well as on payments and charge-offs. Don't trade this away for speed: hours of training, or a GPU, are worth it.
- Arrears found by the model are evidence of possible difficulty, not proof. It sees no income or spending after the loan is issued, and the data is from the US.

**Keep it simple.** The aim is one fully interpretable model, down to a distribution of payment sequences for every loan, not another scorecard. The structure is everything: add inputs that don't leak the outcome, and outcomes, as needed, but don't add a model for each oddity in the data. Extend or replace what is there, and drop changes that don't earn their place.

**Now:** one Pyro model for scoring, forecasting and finding past arrears. It simulates loans from term, amount and the credit file, learns from six outcomes, and projects open loans to maturity. `all_loans.jsonl.gz` holds every loan, and `load_sample` draws a fixed 100,000 from it for tests and notebooks.

**No waiting for loans to mature:** there is no good/bad cut-off anywhere. Each loan is trained on and checked against wherever it had got to at the March 2019 snapshot, over exactly the months it was observed (3 or more). `HOLDOUT_START` sets the split and can move freely.

## Where we are (1 January 2027): start here
The structure is settled and the code is on branch `predict-arrears`. **`param_store.pt` and `forecast_params.pt` are trained, but the ensemble is not.** Older weights don't load, and **figures below marked "older weights" came from the previous version**, which had separate models for arrears and everything else.

What changed:
- **One model.** The version that learned from four outcomes, and the separate arrears models, are gone. All weights now learn from all six.
- **Loans are followed for up to 12 months past their term** instead of stopping at it. Before, loans that stopped paying near the end looked charged off within a month or two.
- **A loan paid off in the calendar month after its term counts as finishing on time.** 23.5% of 36-month loans that ran to term did, having paid exactly what was scheduled, and only 8% of them ever paid a late fee. Without this rule they looked behind.
- **An eighth state:** up to date, but has been behind. It changes only the chance of falling behind again. The size is poorly pinned down: about twice the odds in a short training and 7 times in the final scoring weights, so don't quote it.
- **6 numbers per loan**, not 3, and **11 more credit file fields**, making 27 inputs, or 28 with sub-grade.

Short trainings (loans issued before 2018) compared with actual. The unused 2018 loans were left out:
| | Without eighth state | With it (adopted) | Actual |
|---|---|---|---|
| Matured 36-month loans since 2015: charged off | 14.9% | 14.9% | 15.1% |
| The same, of those that paid after month 12 | 12.1% | 12.1% | 12.0% |
| The same, paid a late fee | 4.6% | 4.5% | 4.5% |
| The same, total payments, simulated / actual | 1.002 | 1.003 | |
| 2018 loans: charged off | 1.94% | 1.95% | 1.90% |
| 2018 loans: paid a late fee | 1.03% | 1.06% | 1.39% |
| 2018 loans: total payments, simulated / actual | 1.022 | 1.024 | |
| 2018 loans: last payment, simulated / actual | 1.076 | 1.080 | |
| 2018 loans: AUC, charged off | 0.686 | 0.684 | |
| 2018 loans: AUC, arrears since caught up, from the application | 0.623 | 0.623 | |
| Late fee hidden, AUC: up-to-date 2018 loans | 0.881 | 0.882 | |
| The same, paid-off 2018 loans | 0.691 | 0.707 | |

**Final scoring weights** (`param_store.pt`, 2,000 steps), on the same loans:
| | Final | Short training | Actual |
|---|---|---|---|
| Matured loans: charged off | 14.4% | 14.9% | 15.1% |
| The same, of those that paid after month 12 | 11.7% | 12.1% | 12.0% |
| The same, paid a late fee | 4.3% | 4.5% | 4.5% |
| The same, total payments, simulated / actual | 1.005 | 1.003 | |
| 2018 loans: charged off | 1.83% | 1.95% | 1.90% |
| 2018 loans: paid a late fee | 1.16% | 1.06% | 1.39% |
| 2018 loans: total payments, simulated / actual | 1.027 | 1.024 | |
| 2018 loans: last payment, simulated / actual | 1.088 | 1.080 | |
| 2018 loans: AUC, charged off | 0.684 | 0.684 | |
| 2018 loans: AUC, arrears since caught up, from the application | 0.613 | 0.623 | |
| Late fee hidden, AUC: up-to-date 2018 loans | 0.856 | 0.882 | |
| The same, paid-off 2018 loans | 0.703 | 0.707 | |

They fail 5 of the 21 slow checks. Three failed with the older weights too: error per loan for total payments (4.7% below untrained, not 5%) and last payment month (3.2%), and last payment coverage (95.8%). Late fees on 2018 loans (1.11% against 1.49%, just outside 25%) failed with the older arrears model. **Last payment in total is a new failure:** 1.106 on the 2018 loans in the sample, against a limit of 1.10 and 1.065 before.

`forecast_params.pt` projects 62-63% of loans up to 30 days late to be charged off, close to the 58% that looks right, where the older weights gave 96-97%.

So learning from fees and interest no longer lowers charge-offs, at least not by much, and that was the only reason for separate models. The clear losses are in finding hidden fees: 0.70 against 0.80 on paid-off loans, and 0.86 against 0.89 on up-to-date ones, with the older arrears model. The eighth state's case is modest.

**Tried and dropped, so don't repeat without a new idea:**
- **Early charge-off** (late loans charged off directly), twice. With a chance that varied by age, the model used it to stop young loans recovering. Narrowed, it added almost nothing once the two clock rules were in.
- **An eighth state that also changed payoffs.** It became a route to paying off, and marked 59% of paid-off loans as having been behind, against 19%.
- **Fixing how often late loans catch up** at rates implied by the snapshot (41% recover, 3% stay, 56% get worse), in the older separate models. Charge-offs on matured loans came out slightly lower, further from actual, and finding past arrears got slightly worse. The single model gets close to the right share without it.
- **12 numbers per loan:** hardly better than 6, which ranks a little better than 3. None changed the totals.

### Setting up on another machine
1. `git fetch && git checkout predict-arrears`, then `uv sync`.
2. Get `all_loans.jsonl.gz` (235 MB, not in git): either copy it, or put the Kaggle CSV at `../lendingclub/accepted_2007_to_2018Q4.csv.gz` and run `01_data.ipynb`. Rebuilding from the CSV gives identical data. The two clock rules are applied when the file is made, so an older copy won't do: the right one is 234,838,422 bytes, if made on the same pandas version.
3. `uv run pytest` (see Commands).

### Next steps
1. **Copy the files that aren't in git** from the first machine's project folder: `all_loans.jsonl.gz`, `param_store.pt` and `forecast_params.pt`.
2. **Overnight, first priority: train the scoring weights again from two other random starts.** The final ones were worse than a short training at last payments and at finding hidden fees on up-to-date loans. Each was trained once, so it may be chance. Finding past arrears is a core aim, so settle this before relying on the new weights.
   ```
   mkdir -p logs
   for seed in 1 2; do uv run python -c "
   import torch
   from monteloanco.data import load_loans, split_by_issue_date
   from monteloanco.training import save_params, train
   torch.set_num_threads(4)
   train(split_by_issue_date(load_loans())[0], 2_000, seed=$seed)
   save_params('param_store.seed$seed.pt')" 2> logs/seed$seed.log & done; wait
   ```
3. **Overnight, alongside if there is room: train the 12 ensemble models.** If step 2 leads to a change in the model, they need training again.
   ```
   # two at a time: raise -P to run more
   seq 1 12 | xargs -P 2 -I{} sh -c 'uv run python -m monteloanco.training {} 2> logs/{}.log'
   ```
   Each process, here and in step 2, uses 4 threads and about 5.5 GB of memory. On a 10-core Mac, two at a time took about an hour and a half, so the ensemble would take 9 to 11 hours there. Run as many at once as cores and memory allow, and keep the machine awake (`caffeinate -i` on a Mac). Ensemble models already saved are skipped, so an interrupted run can be restarted. `train` accepts a GPU (`device='cuda:0'`), but the six-outcome likelihood has not been tried on one.
4. **Compare the three scoring trainings** (seeds 0, 1 and 2) on the table above. It used `predict` on 30,000 matured loans with 15 simulations each, and on 40,000 loans issued in 2018. For hidden fees, set `total_rec_late_fee` to 0, run `past_arrears` with 100 histories, and see how well it picks out the 2018 loans that paid a fee from 4,000 of the same status that didn't. If all three are worse than the short training, look into why before going on. If they vary, it is chance, so report the spread rather than picking the best on 2018 loans.
5. **Rerun notebooks 03 to 07.** Notebook 04 and the arrears cells of 07 have no outputs yet. The outputs of 05, 06 and the rest of 07, and the numbers in their text, are from the older weights. Running 04 would train both single sets again, so skip those two cells and load the files.
6. **Update this file:** replace every figure marked "older weights", and look again at Known problems.
7. **Confirm once on unused 2018 loans** (see Fresh loans). Use them only for the finished model.
8. Open a pull request into `main`.

**Later, if still wanted:** the remaining usable application fields (a little more ranking, same structure), late fees on 2018 loans, which are about a quarter too low, and hardship plans, left out for now on purpose.

## Design
**States:** paid off, up to date, one to four months behind, charged off, and an eighth, up to date but has been behind. The eighth is stored as state 1 plus whether the loan was ever behind, as payments depend only on the first (`RecoveredNet`). So the matrix is 7x7 with a second up-to-date row.

**Outcomes:** total paid, last payment amount and month, status, whether a late fee was ever paid, and interest paid.

One model covers reconstructing history, scoring applications and projecting the portfolio:
```
z       ~ Normal(f(origination data), 1)    # 6 numbers per loan. f is the scorecard, a small network
matrix  = hand-set matrix + decoder(z)      # decoder shared by all loans
age effect = average curve + shift(z)    # high-risk loans fall into arrears sooner
shared by all loans: lump sums, good and bad times by calendar quarter, and by quarter of issue
outcomes ~ likelihood(matrix, shared effects)    # six outcomes. Sums over paths, samples none
guide:  q(z | origination data, outcomes)   # one network shared by all loans
```

The age effect changes an up-to-date loan's chances of paying off and of falling into arrears. Each has a starting offset that fades out, plus a slope over the share of the term elapsed. `z` shifts both the start and the slope, because high-risk loans charge off early: with one curve for all loans, E-G charge-offs were about 30% too low in months 4-6 and right after month 18. Both parts are needed: among loans issued before 2016, arrears build up over the first months then level off, but payoffs keep rising to the end of the term (0.7% to 5% a month on 36-month loans).

**Lump sums:** each loan has a small monthly chance (about 0.3%) of repaying a random share of its balance ahead of schedule, once. Normal installments then carry on, but it is about 10 times as likely to pay off in any later month, so many payoffs come in two steps. About 5% of open loans and 16% of early payoffs had done this.

**Good and bad times:** offsets by quarter to the same two chances as the age effect, following an AR(1) process. Quarters to the snapshot are learned, and later ones are drawn at random. Every loan in a simulation shares one draw, which is what gives portfolio totals a realistic range.

**Good and bad vintages:** a second offset to arrears, by the quarter a loan was issued, also AR(1). Loans issued in 2018 stopped paying at about 1.3 times the rate of 2015-17 loans of the same sub-grade, term and age, in every grade, while older loans behaved normally in the same months. Trained only on earlier loans, the model can't know this, so `predict` draws it at random, which widens the range. Trained on every loan, it finds 2018 loans 1.2 to 1.3 times worse than 2015-17.

**Sets of weights:** `param_store.pt` is trained on loans issued before `HOLDOUT_START`, and is the only one that may be tested on later loans. `forecast_params.pt` is trained on every loan, for projecting existing loans. They also use different inputs: `DEFAULT_FEATURES` leaves out sub-grade, as another lender would not have it, and `FORECAST_FEATURES` adds it, as a lender knows the grades of its own book. Each file records its inputs.

**Past arrears:** `past_arrears` gives each loan's chance of ever having been behind. Two of the six outcomes show arrears that a loan has since caught up:
- **Late fees**, as paid or not. The chance that a payment includes one depends on how many installments behind the loan is, and on the period: fees became far more common in January 2015 and again in July 2017. Among similar charged-off loans the share that had paid one went from about 15% to 40%, then 80%. Single chances are poorly pinned down, so don't quote them.
- **Interest received**, in days of interest on the amount lent. Four in five up-to-date loans paid exactly on schedule, to the day, and 0.2% of those had paid a late fee, against 9% of the rest. Each month behind adds about a day for each installment missed. Other causes of extra interest are held equally likely whether or not a loan was behind. When they could differ, 11% of loans with no fee were marked as ever behind instead of 6%.

**Forecast ensemble:** `forecast_ensemble/` holds 12 models, listed in `ENSEMBLE` in `training.py`, and portfolio forecasts pool their simulations with `simulate_ensemble`. All use `FORECAST_FEATURES`, each on its own resample of every loan. The last 4 also vary the embedding size (3 and 12) and `MAX_EVIDENCE`. `forecast_params.pt` is a single model, for looking at loans one at a time.

| Question | Use |
|---|---|
| How will a new application perform? | `predict`: the model alone |
| What did a past loan's history look like? | `reconstruct`: the guide, then paths sampled to end in the known outcomes |
| Did a loan ever fall behind? | `past_arrears` |
| How will an existing loan continue? | `project`: the guide, then simulate on from its known status and balance |
| What would a recession do to existing loans? | `project(loans, recession=(1.4, 6))`: arrears at 1.4 times normal for 6 quarters |
| What will be collected after charge-off? | `fit_recoveries`, then `simulate_recoveries` on projected outcomes |
| How will a new loan end up? | `predict(to_maturity(loans))` |

- The guide has seen the outcomes, so anything using it is a reconstruction. Only `predict` may be scored as a prediction.
- Don't overfit matrices or weight down the prior to reproduce outcomes. That exaggerates the matrices `f` would learn from, so predicted risks would not be calibrated. Sampling known histories reproduces outcomes instead.

## Steps
Each should beat the last on the temporal holdout.
1. **No inputs (done).** Learns the portfolio's average matrix.
2. **Interest rate and term, and the age effect (done).**
3. **Sub-grade and loan terms (done).** Sub-grade is now only in `FORECAST_FEATURES` (see Without sub-grade). Interest rate still drives payments, but is left out of both: it nearly repeats sub-grade, and Lending Club changed the rate it charged each sub-grade, so using both understated high-risk losses.
4. **Project existing loans to maturity (done).** The snapshot has no later outcomes, so check projections against older loans that have already reached the same age. Don't test by projecting from a reconstructed earlier status, as that already contains the outcome.
5. **Simulate new loans to maturity (done)** from their inputs alone.
6. **Credit file (done).** 23 fields known at origination, `CREDIT_FILE` in `data.py`. They rank loans better but barely change portfolio totals. All 76 usable fields would add only 0.005 to the AUC. State, zip code and job title are left out on purpose, as they can stand in for race. Length of credit history partly stands in for age, so check fairness before using this to approve real loans.

`train(features=...)` chooses the inputs, for example to add a lender's own grade.

**Next:** see Known problems.

## Principles
- Judge the model on simulated vs actual **total payments** and **last payment**, not a good/bad classifier.
- Monthly "actual" traces are interpolated on demand in `plots.py`, not stored, so use them in charts only, never as test targets.
- Every prediction must beat the untrained, hand-set matrix, which already gets within about 15% of total payments on 2018 loans. Its numbers are round and set by judgement: few late loans catch up, so 12% are charged off by month 36 and 16% by month 60. It is only where training starts, so changing it barely moves predictions, but it sets how hard the tests are.
- Tests are few, high-level, local and on CPU. No CI for now.
- Notebooks only import, comment and chart. Logic belongs in `src/monteloanco/`.

## Layout
- `transitions.py`: the 7 states' hand-set matrix, the decoder from embeddings to matrix offsets, `RecoveredNet` (the eighth state), the three effects shared by all loans, and `ArrearsSignsNet`, what late fees and interest say about past arrears.
- `portfolio.py`: turns state transitions into payments, interest and balances. `payment_made` holds the payment rules, shared with the likelihood.
- `likelihood.py`: exact probability of a loan's outcomes given its matrix, summed over every possible path, so training samples no states. It also tracks whether a fee was paid and the months behind so far. `sample_known_path` samples from those same paths.
- `model.py`: the Pyro model and guide, with the full generative story in comments.
- `simulation.py`: `predict`, `reconstruct`, `past_arrears`, `project`, `to_maturity`, `profit_by_rate`, `simulate_prior` (untrained baseline), `simulate_matrix` (one fixed matrix), and comparison with actuals.
- `recoveries.py`: one curve for money collected after charge-off, fitted to past charge-offs. Separate from the Pyro model, so changing it needs no retraining.
- `explain.py`: one loan at a time, every way it could have reached its outcomes, and the likelihood checked against simulation.
- `data.py`, `training.py`, `scoring.py`, `plots.py`: everything else the notebooks use.
- Notebooks tell the story in order: `01_data`, `02_loan_as_matrix`, `03_learning_from_outcomes` (the likelihood, on one real loan), `04_train`, `05_validate` (2018 loans), `06_score_applications` (ranking and pricing), `07_forecast_portfolio`. `01` overwrites the data file and `04` both single sets of weights, but not the ensemble.
- Data and weights are not in git. `01` needs the Kaggle CSV in `../lendingclub/`; everything else needs `all_loans.jsonl.gz`. The "100,000 sample" is drawn from it by `load_sample`, always the same loans. `param_store.pt` holds the scorecard, decoder, shared effects and guide network, and the names of the features they use, and works on any loans in any order.

## Commands
- `uv run jupyter lab`
- `uv run pytest`: trains on 20,000 loans issued before 2018 and checks 5,000 issued since. About 6 minutes.
- `uv run python -m monteloanco.training scoring` (or `forecast`, or 1 to 12 for an ensemble model): trains one set of weights in 2,000 steps, in about an hour and a half to two hours on 4 threads. See Next steps to run several at once. `04_train` does the same one at a time.
- The learning rate must end very low (`FINAL_LR`), or training stops short of the best fit and charge-offs come out lower. At 600 steps, runs from different random starts disagree by several points. Steps use random batches of 5,000 loans, so more loans hardly change the time.
- `uv run pytest -m slow -s`: checks `param_store.pt` on every holdout loan. Never train it on loans issued since `HOLDOUT_START`. Failures are reported as they are, since they depend on those weights.

Checks the fast run is known to fail are listed in `KNOWN_FAILURES` in `tests/conftest.py`. They are strict: when a change makes one pass, remove it from the list. Don't loosen tolerances to make a check pass.

## How the snapshot reports loans
These matter for young loans. Getting them wrong hardly shows on mature ones.
- Loans are charged off after 5 months without a payment, which is state 6, where they stay.
- About 6% of Current loans last paid the month before the snapshot. That payment is still to post, not missed, so `prepare_snapshot` ends what is known about them a month earlier.
- The snapshot month, March 2019, is only partly recorded and shows about 40-50% of the usual payoffs. `CalendarNet.snapshot_effect` learns this, and it is not carried into forecasts.
- Arrears jump in the first quarter of 2019 in every version trained. Most likely this is because late loans that may recover can only be seen then. The jump is also part of `snapshot_effect`, and grows with loan age: with one size for all ages it hid how much worse 2018 loans were. Carried forward, it added 3-4 points to projected charge-offs.
- About 0.13% of loans have a rate that doesn't match their installment, mostly after a modification. A few are impossible under the payment rules, so `UNEXPLAINED` allows 1 loan in 1,000 to follow other rules.

## Baseline (older weights, 28 December 2026, 21,864 sample loans issued in 2018, 3 to 14 months old)
| | Untrained matrix | `predict` | Target | `reconstruct` |
|---|---|---|---|---|
| Total payments, simulated / actual | 1.15 | 1.021 | within 5% | 0.997 |
| Last payment, simulated / actual | 1.69 | 1.065 | within 10% | 0.98 |
| Total payments, error per loan (RMSE) | $4,441 | $4,242 | 5% below untrained | $691 |
| Last payment, error per loan (RMSE) | $4,844 | $4,510 | 5% below untrained | $602 |
| Last payment month, error per loan (RMSE) | 1.98 | 1.92 | 5% below untrained | 0.0 |
| Total payments, 90% interval coverage | 94% | 93% | 85-95% | 98% |
| Last payment, 90% interval coverage | 97% | 95.8% | 85-95% | 99% |
| Paid off (actual 9.4%) | 15.1% | 10.0% | within 3 points | 9.4% |
| Current (actual 86.5%) | 80.1% | 86.2% | within 3 points | 86.6% |
| Late (actual 2.2%) | 2.8% | 2.2% | within 3 points | 2.2% |
| Charged off (actual 1.8%) | 2.0% | 1.7% | within 3 points | 1.8% |

`predict` fails 3 of the slow checks: error per loan for total payments (4.5% below untrained, not 5%) and for the last payment month (3.2%), and last payment coverage (narrowly). For a single loan it is only modestly more accurate than a sensible fixed matrix.

**Past arrears** (older weights, 31 December 2026), with the former separate arrears model, trained only on loans issued before 2018:
| | |
|---|---|
| Late fee hidden, how well the rest picks out who paid one (AUC): up-to-date 2018 loans | 0.89 (0.68 without interest) |
| The same, paid-off 2018 loans | 0.80 |
| 2018 loans that paid a late fee, predicted / actual | 1.1% / 1.5% |
| Up-to-date 2018 loans that paid exactly on schedule, marked as ever behind | 0.2% |
| Paid-off loans with no late fee, marked as ever behind: had a hardship plan / similar loans without | 29% / 7% |

Hardship plans (10,917 loans, from 2017, all interest-only for 3 months) are in the Kaggle CSV, not in `all_loans.jsonl.gz`, and the model never sees them. With the arrears model trained on every loan, 60% of loans that ended well have under a 5% chance of ever having been behind (76% of up-to-date loans with no fee, 49% of paid-off ones), and 4% have over 50%, half of which had paid a fee. Use 100 or more histories per loan for shares like these: 10 gave 65%.

**Without sub-grade** (older weights): taking it out of `predict` made it transferable, at a cost. On the same loans, with sub-grade:
| | With | Without |
|---|---|---|
| Total payments, simulated / actual | 1.006 | 1.021 |
| Last payment, simulated / actual | 0.997 | 1.065 |
| Charged off (actual 1.83%) | 1.35% | 1.68% |
| Charged off, A grade (actual 0.45%) | 0.31% | 0.82% |
| Charged off, G grade (actual 14.3%, 28 loans) | 5.7% | 2.9% |
| AUC, charged off by the snapshot | 0.727 | 0.662 |

The closer charge-off total is partly errors cancelling out between grades. On the same measure sub-grade alone scores 0.703 and FICO alone 0.542. In the forecast to maturity, leaving out sub-grade moved lifetime profit on the 100,000 sample from $105.9m to $100.4m and open loans charged off from 16.6% to 17.7%, with overlapping ranges.

**Fresh loans:** those 21,864 guided several design choices. With sub-grade as an input, on 50,000 other 2018 loans, not used to build the model, two random starts gave 0.999 and 0.997 for total payments, and 0.969 and 0.970 for last payments. Without it, on another 50,000, two trainings gave 1.019 and 1.020 for total payments, 1.047 and 1.049 for last payments, 1.65% and 1.60% charged off against 1.82%, and an AUC of 0.665 and 0.667 (sub-grade alone 0.692, FICO alone 0.544). Eight sets of 50,000 have now been drawn, so about 73,000 loans issued in 2018 remain unused. Draw from them to confirm finished changes, not to choose between designs. To find them: take loans in `all_loans.jsonl.gz`, in file order, issued since `HOLDOUT_START` and not in `load_sample()`. For r = 0 to 7 in turn, drop `pool.sample(50_000, random_state=r)`. The 73,378 left are unused.

**Projection** (older weights), checked on 13,209 matured 36-month loans issued since 2015 and projected from month 12: later payments 21.8 installments against 21.8 actual, and charge-offs 11.1% against 11.9%. These loans were trained on. This test starts every loan as up to date and never behind, which makes charge-offs look about a point too low. Simulating from issue with the new structure, 94% of loans still paying at month 12 were in that state and 11% of them were later charged off, 4% had been behind (22%) and 2% were behind (47%). Together that gave 11.8%, against 12.3% actual. The test should start from that mix.

**Forecast to maturity** (older weights), with the ensemble, before recoveries, with 90% ranges from 240 futures on 8,000 open loans, scaled up:
| | All 2.26 million loans |
|---|---|
| Lent | $34.0bn |
| Owed by open loans | $9.51bn |
| Payments still to come | $9.41bn ($9.03bn to $9.67bn) |
| Lifetime profit | $2.38bn ($2.00bn to $2.64bn) |
| Open loans that end up charged off | 16% (14% to 20%) |

`forecast_params.pt` alone gave $2.36bn ($2.07bn to $2.59bn), but how much wider the ensemble's range is depends on the draw: a quarter here, and under a tenth in `07_forecast_portfolio` on the 100,000 sample. Standard deviations are steadier: $0.16bn from the economy and chance and $0.11bn from the model, $0.19bn combined, or $6.5m, $5.8m and $8.7m on the sample. So the spread is a quarter to a third wider than a typical single model's.

**How far models disagree** (older weights), on the 100,000 sample, lifetime profit before recoveries from 200 futures each:
| | Expected | Width of 90% range |
|---|---|---|
| 8 models, differing in resample and random start | $102m to $113m | $13m to $29m |
| Embedding size 2, 6 | $104m, $107m | $15m, $19m |
| `MAX_EVIDENCE` 30,000 | $117m | $9m |
| `MAX_EVIDENCE` 300,000 | $96m | $33m |

So the range from any single training is partly luck. `MAX_EVIDENCE` is the setting that matters most, and giving its two extremes 2 of the 12 places is a judgement. Each was trained once.

**Recoveries** (older weights for projected charge-offs), after fees, on all 2.26 million loans:
| | |
|---|---|
| Collected by the snapshot | $0.27bn |
| Still to come, from past and projected charge-offs | $0.18bn ($0.12bn to $0.24bn) |
| Lifetime profit after recoveries | $2.83bn ($2.50bn to $3.09bn) |

About 10% of unpaid principal is collected in the end, nearly all within a year and a half of the last payment, whatever the grade or term. Fitted to loans issued before 2016 or 2017, the curve predicts 13-15% too much for later loans, which is within the 20% spread between periods that the range allows for. The range assumes a period's level applies to everything still to come. All other profit figures here leave recoveries out.

**Recession** (older weights), on all 2.26 million loans, starting straight after the snapshot and lasting six quarters:
| Arrears, times normal | Lifetime profit | Open loans that end up charged off |
|---|---|---|
| 1 (forecast above) | $2.38bn ($2.00bn to $2.64bn) | 16% |
| 1.4 (as in 2008Q1 to 2009Q2) | $2.05bn ($1.65bn to $2.35bn) | 20% |
| 1.85 (assumed) | $1.75bn ($1.26bn to $2.11bn) | 23% |
| 2.5 (assumed) | $1.32bn ($0.76bn to $1.70bn) | 27% |

The 1.4 is 374 charge-offs in those quarters against 265 expected from 36-month loans issued 2010-14, at the same sub-grade and age. An earlier figure of 1.85 was for 2008 alone, by a cruder measure. Only arrears are stressed: payoffs, recoveries and how late loans catch up are unchanged.

Check the forecast as well as the fit after any change: 2018 loans stop at the snapshot, so they cannot show errors in what happens after it.

**Ranking** (older weights), by predicted default probability, of which matured 36-month loans issued from 2015 to March 2016 lose money. All include sub-grade except the last:
| | AUC | AUC within a sub-grade |
|---|---|---|
| Sub-grade alone | 0.677 | 0.50 |
| Without the credit file | 0.680 | 0.52 |
| With it, trained only on loans issued before 2015 | 0.700 | 0.60 |
| Credit file, term and amount only, also trained before 2015 | 0.677 | 0.60 |

A gradient boosted model with all 76 fields reached 0.702, so there is little left to gain from this data. The AUC of 0.95-0.98 in early versions was hindsight, as each loan was scored from its own outcomes.

Coverage includes the observation noise the model assumes (`OBSERVATION_STD`, $600 for a 36-month loan). Tightening it to $150 or $300 made predictions slightly worse.

## Known problems
Found with the older weights unless noted, so check each again once the final weights are trained.
- **`predict` is too optimistic for a bad vintage.** With sub-grade as an input, 2018 charge-offs were predicted at 1.3-1.5% against 1.7-1.8%, mostly because 2018 loans really were worse, which cannot be known from earlier loans. Without sub-grade the total is closer (1.7%), but too high for A grades and far too low for E to G. `forecast_params.pt` learns the vintage, but still gives 1.47% of 2018 loans silent for 5+ months against 1.57%, and matured loans are 11.1% against 11.9%, so the forecast may still be slightly optimistic.
- **The forecast's ranges don't include a recession.** There are few loans from 2008-09, so the model learns hardly any rise in arrears then, although charge-offs ran at about 1.4 times normal. Use `recession` to test one. `MAX_EVIDENCE` limits how far such sparse quarters can move, because without it their noise made the swings 3-5 times too large.
- **Ranges cover only the model choices that were varied.** All 12 models share the same structure, so an error in that would not show.
- **Large one-off payments are too rare:** 1.1% of open 2018 loans last paid over 1.5 installments, against 0.4% simulated.
- **Outcomes say little about one loan.** With one snapshot per loan, letting loans differ without origination data improved the held-out log likelihood by only 0.0016 per loan. So a projection depends mostly on a loan's inputs, status, balance and age.
- Recoveries are assumed unchanged in a recession, when they would probably fall.
- **It probably suspects past arrears in too many loans.** Among up-to-date loans with 1 to 3 days of extra interest it expected 7-9% to have paid a late fee, when 3-5% had. Loans can pay extra interest for other reasons.
- **It expects too few late fees on 2018 loans** (new structure): about 1.1% against 1.4%, close to the 25% allowed.
- **Last payments on 2018 loans are 9-11% too high** (final weights), against a target of 10%.
- The likelihood leaves out lump sums by loans that were late at their last payment.

## Checks to add
- Payoff and charge-off rates by vintage, simulated vs actual (by age is done).
- Training outcomes come from the same snapshot as the holdout's, so training loans have seen the same months of 2018-19. This tests new loans, not a future economy.
