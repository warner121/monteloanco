"""
Shared runs for the integration tests. The fast run trains once on a small fixed
sample; the slow run (`pytest -m slow`) uses param_store.pt. Both train on loans issued
before 2016 and are checked on loans issued since.
"""
from pathlib import Path
from types import SimpleNamespace

import pyro
import pytest

from monteloanco.data import load_loans, split_by_issue_date
from monteloanco.simulation import (
    compare_outcomes, compare_status, predict, reconstruct, simulate_outcomes, simulate_prior,
)
from monteloanco.training import load_params, train

ROOT = Path(__file__).parents[1]

# Checks the current model is known to fail on the fast run. These are targets: they
# are strict, so once the model passes one the suite fails until it is removed here.
KNOWN_FAILURES = {
    'test_loan_error_beats_prior[small-last_pymnt_month]': 'only 2% better, as every loan has the same prior',
    'test_status_shares[small]': 'payoffs are about 3 points too high since 2016',
    'test_charge_offs_by_risk_band[small]': 'riskiest band charges off 4 points too little since 2016',
    'test_rates_by_age[small-Paid off]': 'loans since 2016 pay off faster than earlier ones in the first year',
    'test_rates_by_age[small-Charged off]': 'loans since 2016 charge off faster than earlier ones',
    'test_profit_by_band[small]': 'worst band is out by about 6% of the amount lent',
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
    return all_loans.sample(2_000, random_state=0)


@pytest.fixture(scope='session', params=['small', pytest.param('full', marks=pytest.mark.slow)])
def trained(request, all_loans):
    """Train or load the model, and choose holdout loans to check it on."""
    past, holdout = split_by_issue_date(all_loans)
    if request.param == 'small':
        train(past.sample(2_000, random_state=0), num_iterations=300, seed=0, progress=False)
        loans, n_sims = holdout.sample(2_000, random_state=1), 100
    else:
        load_params(ROOT / 'param_store.pt')
        loans, n_sims = holdout, 20
    return SimpleNamespace(name=request.param, loans=loans, n_sims=n_sims)


def _run(trained, simulator):
    pyro.set_rng_seed(1)
    outcomes = simulate_outcomes(trained.loans, simulator, n_sims=trained.n_sims)
    result = SimpleNamespace(
        loans=trained.loans,
        outcomes=outcomes,
        comparison=compare_outcomes(trained.loans, outcomes),
        status=compare_status(trained.loans, outcomes),
    )
    print(f'\n{simulator.__name__} ({trained.name})\n{result.comparison.round(3).to_string()}'
          f'\n{result.status.round(3).to_string()}')
    return result


@pytest.fixture(scope='session')
def predicted(trained):
    """Simulated without looking at outcomes."""
    return _run(trained, predict)


@pytest.fixture(scope='session')
def prior(trained):
    """The baseline: simulated from the untrained, hand-set matrix."""
    return _run(trained, simulate_prior)


@pytest.fixture(scope='session')
def reconstructed(trained):
    """Histories sampled to end in each loan's known outcomes."""
    return _run(trained, reconstruct)
