"""Does the trained model reproduce what the loans actually paid?"""
import numpy as np
import pandas as pd
import pytest
import torch

from monteloanco import Template
from monteloanco.likelihood import last_payment_paths
from monteloanco.portfolio import STATE_STATUS, STATUSES
from monteloanco.simulation import simulate_matrix, simulated_profit

OUTCOMES = ['total_pre_chargeoff', 'last_pymnt_amnt']


@pytest.mark.parametrize('outcome, tolerance', [('total_pre_chargeoff', 0.05), ('last_pymnt_amnt', 0.10)])
def test_portfolio_total(run, outcome, tolerance):
    assert run.comparison.ratio[outcome] == pytest.approx(1, abs=tolerance)


@pytest.mark.parametrize('outcome', OUTCOMES + ['last_pymnt_month'])
def test_loan_error_beats_prior(run, outcome):
    assert run.comparison.rmse[outcome] < 0.95 * run.prior.rmse[outcome]


@pytest.mark.parametrize('outcome', OUTCOMES)
def test_loan_interval_coverage(run, outcome):
    """The central 90% of simulations should contain the actual value for about 90% of loans."""
    assert 0.85 <= run.comparison.coverage[outcome] <= 0.95


def test_status_shares(run):
    """The share of loans in each status at the end of the observed months, to within 3 points."""
    error = run.status.simulated - run.status.actual
    assert error.abs().max() < 0.03, f'error by status: {error.round(3).to_dict()}'


def test_profit_by_band(run):
    """
    Rank loans by simulated return, split them into 5 bands, and compare each band's
    simulated with actual profit, to within 5% of the amount lent. (Profit overall
    differs from total payments only by the fixed amount lent, so is covered above.)
    """
    lent = run.loans.loan_amnt
    simulated = pd.Series(simulated_profit(run.loans, run.outcomes).mean(0), index=run.loans.index)
    actual = run.loans.total_pre_chargeoff - lent
    band = pd.qcut(simulated / lent, 5, labels=False)
    error = (simulated - actual).groupby(band).sum() / lent.groupby(band).sum()
    assert error.abs().max() < 0.05, f'error by band: {error.round(3).tolist()}'


def test_cashflows_are_consistent(sample):
    """
    Checked over each loan's observed months only: a batch runs for as long as its
    longest loan, and shorter loans carry on past their term in months that are not used.
    """
    torch.manual_seed(0)
    portfolio = simulate_matrix(sample, Template.DEMO_PROBS, n_sims=5)
    histories = portfolio.get_histories()
    states, payments = histories['hidden_states'], histories['payments']
    balances = torch.stack(portfolio.balances_history) * portfolio.scaling_factor
    months = portfolio.num_timesteps
    observed = torch.arange(1, len(states) + 1).unsqueeze(1) <= months

    assert (balances >= 0).all() and (balances.diff(dim=0) <= 0).all()
    assert (payments >= 0).all()

    # principal repaid and still owed add up to the amount lent, to within rounding of installments
    repaid = (histories['principal_paid'] * observed).sum(0)
    owed = balances[months, torch.arange(len(months))]
    np.testing.assert_allclose(repaid + owed, np.tile(sample.loan_amnt.values, 5), rtol=0, atol=5)

    for closed in (0, 7):  # paid off, charged off
        was_closed = states[:-1] == closed
        assert was_closed.any()
        assert (states[1:][was_closed] == closed).all()
        assert (payments[1:][was_closed].abs() < 0.01).all()


def test_likelihood_matches_simulation():
    """
    The likelihood used in training sums over paths instead of sampling them. For one loan,
    its probability of every last payment month and status should match simulated shares.
    """
    torch.manual_seed(0)
    term, n_sims = 36, 100_000
    loan = pd.DataFrame({'loan_amnt': [5000], 'int_rate': [9.5], 'installment': [159.95], 'n_report_d': [term]})
    portfolio = simulate_matrix(loan, Template.DEMO_PROBS, n_sims=n_sims)
    shape = (term + 1, len(STATUSES))
    simulated = torch.zeros(shape).index_put_(
        (portfolio.get_last_payment_month(), portfolio.get_status()), torch.ones(n_sims), accumulate=True) / n_sims

    months = torch.arange(term + 1)
    terms = [torch.full((term + 1,), float(loan[name][0])) for name in ('loan_amnt', 'installment', 'int_rate')]
    log_path, total, last, final = last_payment_paths(
        Template.DEMO_LOGITS.expand(term + 1, 8, 8), *terms, torch.full((term + 1,), term), months)
    path = log_path.exp()
    exact = torch.zeros(shape).index_put_(
        (months.view(-1, 1, 1).expand_as(final), STATE_STATUS[final]), path, accumulate=True)

    assert exact.sum().item() == pytest.approx(1, abs=1e-4)
    assert (exact - simulated).abs().max() < 0.01
    dollars = portfolio.scaling_factor
    assert (path * total).sum().item() == pytest.approx(
        portfolio.get_total_pre_chargeoff().mean().item() * dollars, rel=0.01)
    assert (path * last).sum().item() == pytest.approx(portfolio.get_last_payment().mean().item() * dollars, rel=0.02)
