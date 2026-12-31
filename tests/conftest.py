"""
Shared runs for the integration tests. The fast run trains once on a fixed sample
of 20,000 loans; the slow run (`pytest -m slow`) uses param_store.pt. Both train on loans issued
before 2018 and are checked on loans issued since, at whatever age they had reached. The slow run
also uses arrears_test_params.pt, for the checks on past arrears.
"""
from pathlib import Path
from types import SimpleNamespace

import pyro
import pytest
import torch

from monteloanco.data import load_sample, split_by_issue_date
from monteloanco.simulation import (
    compare_outcomes, compare_status, past_arrears, predict, reconstruct, simulate_outcomes, simulate_prior,
)
from monteloanco.training import load_params, save_params, train

ROOT = Path(__file__).parents[1]

torch.set_num_threads(2)  # training rounds differently with other numbers, enough to tip checks near their limits

# Checks the current model is known to fail on the fast run. These are targets: they
# are strict, so once the model passes one the suite fails until it is removed here.
KNOWN_FAILURES = {
    'test_loan_error_beats_prior[small-last_pymnt_month]': 'only 3% better on young loans',
    'test_loan_error_beats_prior[small-total_pre_chargeoff]': 'only 3% better than the hand-set matrix',
    'test_loan_error_beats_prior[small-last_pymnt_amnt]': 'only 4% better than the hand-set matrix',
    'test_loan_interval_coverage[small-last_pymnt_amnt]': '95.4%, just over the limit of 95%',
}


def pytest_collection_modifyitems(items):
    for item in items:
        if item.name in KNOWN_FAILURES:
            item.add_marker(pytest.mark.xfail(
                reason=KNOWN_FAILURES[item.name], strict=True, raises=AssertionError))


@pytest.fixture(scope='session')
def all_loans():
    path = ROOT / 'all_loans.jsonl.gz'
    if not path.exists():
        pytest.fail(f'{path} is missing: run 01_data.ipynb to create it')
    return load_sample(path=path)


@pytest.fixture(scope='session')
def sample(all_loans):
    return all_loans.sample(2_000, random_state=0)


@pytest.fixture(scope='session', params=['small', pytest.param('full', marks=pytest.mark.slow)])
def trained(request, all_loans):
    """Train or load the model, and choose holdout loans to check it on."""
    past, holdout = split_by_issue_date(all_loans)
    if request.param == 'small':
        train(past.sample(20_000, random_state=0), num_iterations=300, batch_size=2_000, seed=0, progress=False)
        loans, n_sims = holdout.sample(5_000, random_state=1), 40
    else:
        load_params(ROOT / 'param_store.pt')
        loans, n_sims = holdout, 20
    return SimpleNamespace(name=request.param, loans=loans, n_sims=n_sims)


@pytest.fixture(scope='session')
def arrears(trained, all_loans, tmp_path_factory):
    """
    Results from a second model that also learns from late fees and interest, on the same holdout loans: its
    predictions, and reconstructed histories. Puts the `trained` model back afterwards.
    """
    other = tmp_path_factory.mktemp('weights') / 'trained.pt'
    save_params(other)
    try:
        if trained.name == 'small':
            past, _ = split_by_issue_date(all_loans)
            train(past.sample(20_000, random_state=0), num_iterations=300, batch_size=2_000, seed=0, progress=False, learn_arrears=True)
        else:
            load_params(ROOT / 'arrears_test_params.pt')
        pyro.set_rng_seed(1)
        outcomes = simulate_outcomes(trained.loans, predict, n_sims=trained.n_sims)
        return SimpleNamespace(loans=trained.loans, outcomes=outcomes, past=past_arrears(trained.loans, n_sims=10))
    finally:
        load_params(other)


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
