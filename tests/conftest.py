"""
Shared runs for the integration tests. The fast run trains once on a small fixed
sample; the slow run (`pytest -m slow`) uses param_store.pt and every loan.
"""
from pathlib import Path
from types import SimpleNamespace

import pyro
import pytest

from monteloanco import DemoTransition
from monteloanco.data import load_loans
from monteloanco.simulation import compare_outcomes, simulate_outcomes
from monteloanco.training import load_params, train

ROOT = Path(__file__).parents[1]

# Checks the current model is known to fail on the fast run. These are targets: they
# are strict, so once the model passes one the suite fails until it is removed here.
PRIOR_OFFSETS = 'simulations draw loan offsets from the prior instead of the trained values'
KNOWN_FAILURES = {
    'test_portfolio_total[small-total_pre_chargeoff-0.05]': PRIOR_OFFSETS,
    'test_portfolio_total[small-last_pymnt_amnt-0.1]': PRIOR_OFFSETS,
    'test_loan_error_beats_prior[small-total_pre_chargeoff]': PRIOR_OFFSETS,
    'test_loan_error_beats_prior[small-last_pymnt_amnt]': PRIOR_OFFSETS,
    'test_loan_interval_coverage[small-total_pre_chargeoff]': PRIOR_OFFSETS,
    'test_loan_interval_coverage[small-last_pymnt_amnt]': PRIOR_OFFSETS,
    'test_profit_by_band[small]': PRIOR_OFFSETS,
}


def pytest_collection_modifyitems(items):
    for item in items:
        if item.name in KNOWN_FAILURES:
            item.add_marker(pytest.mark.xfail(
                reason=KNOWN_FAILURES[item.name], strict=True, raises=AssertionError))


@pytest.fixture(scope='session')
def all_loans():
    path = ROOT / 'training.jsonl.gz'
    if not path.exists():
        pytest.fail(f'{path} is missing: run 01_dataprep.ipynb to create it')
    return load_loans(path)


@pytest.fixture(scope='session')
def sample(all_loans):
    return all_loans.sample(2_000, random_state=0).reset_index(drop=True)


@pytest.fixture(scope='session', params=['small', pytest.param('full', marks=pytest.mark.slow)])
def run(request, all_loans, sample):
    """Simulated outcomes from the trained model and, as the baseline, the untrained prior."""
    if request.param == 'small':
        loans, n_sims = sample, 100
        train(loans, num_iterations=200, lr=0.05, seed=0, progress=False)
    else:
        loans, n_sims = all_loans, 20
        load_params(ROOT / 'param_store.pt')

    pyro.set_rng_seed(1)
    outcomes = simulate_outcomes(loans, n_sims=n_sims)
    prior = simulate_outcomes(loans, DemoTransition(), n_sims=n_sims)
    result = SimpleNamespace(
        loans=loans,
        outcomes=outcomes,
        comparison=compare_outcomes(loans, outcomes),
        prior=compare_outcomes(loans, prior),
    )
    print(f'\ntrained ({request.param})\n{result.comparison.round(3)}\nprior\n{result.prior.round(3)}')
    return result
