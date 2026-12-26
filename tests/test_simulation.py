"""Does the trained model reproduce what the loans actually paid?"""
import numpy as np
import pandas as pd
import pytest
import torch

from monteloanco import Template
from monteloanco.data import loan_tensors, observed_outcomes
from monteloanco.likelihood import last_payment_paths
from monteloanco.portfolio import STATE_STATUS, STATUSES, Portfolio
from monteloanco.scoring import default_probability, loan_embeddings
from monteloanco.simulation import event_rates_by_age, simulate_matrix, simulated_profit
from monteloanco.transitions import AgeEffectNet

OUTCOMES = ['total_pre_chargeoff', 'last_pymnt_amnt']


@pytest.mark.parametrize('outcome, tolerance', [('total_pre_chargeoff', 0.05), ('last_pymnt_amnt', 0.10)])
def test_portfolio_total(predicted, outcome, tolerance):
    assert predicted.comparison.ratio[outcome] == pytest.approx(1, abs=tolerance)


@pytest.mark.parametrize('outcome', OUTCOMES + ['last_pymnt_month'])
def test_loan_error_beats_prior(predicted, prior, outcome):
    assert predicted.comparison.rmse[outcome] < 0.95 * prior.comparison.rmse[outcome]


@pytest.mark.parametrize('outcome', OUTCOMES)
def test_loan_interval_coverage(predicted, outcome):
    """The central 90% of simulations should contain the actual value for about 90% of loans."""
    assert 0.85 <= predicted.comparison.coverage[outcome] <= 0.95


def test_status_shares(predicted):
    """The share of loans in each status at the end of the observed months, to within 3 points."""
    error = predicted.status.simulated - predicted.status.actual
    assert error.abs().max() < 0.03, f'error by status: {error.round(3).to_dict()}'


def test_profit_by_band(predicted):
    """
    Rank loans by simulated return, split them into 5 bands, and compare each band's
    simulated with actual profit, to within 5% of the amount lent. (Profit overall
    differs from total payments only by the fixed amount lent, so is covered above.)
    """
    lent = predicted.loans.loan_amnt
    simulated = pd.Series(simulated_profit(predicted.loans, predicted.outcomes).mean(0), index=lent.index)
    actual = predicted.loans.total_pre_chargeoff - lent
    band = pd.qcut(simulated / lent, 5, labels=False)
    error = (simulated - actual).groupby(band).sum() / lent.groupby(band).sum()
    assert error.abs().max() < 0.05, f'error by band: {error.round(3).tolist()}'


def test_charge_offs_by_risk_band(predicted):
    """
    Rank loans by their predicted 12-month default probability, split them into 5 bands,
    and compare simulated with actual charge-offs in each, to within 3 points.
    """
    score = default_probability(predicted.loans).numpy()
    band = pd.qcut(pd.Series(score).rank(method='first'), 5, labels=False)
    simulated = pd.Series((predicted.outcomes['status'] == 4).mean(0)).groupby(band).mean()
    actual = pd.Series(observed_outcomes(predicted.loans).status.values == 4).groupby(band).mean()
    table = pd.DataFrame({'simulated': simulated, 'actual': actual}).round(3)
    print(f'\ncharge-offs by risk band\n{table.to_string()}')
    assert (simulated - actual).abs().max() < 0.03, table.to_dict('list')


@pytest.mark.parametrize('status', ['Paid off', 'Charged off'])
def test_rates_by_age(predicted, status):
    """Monthly payoff and charge-off rates at each range of loan ages, to within 25%."""
    rates = event_rates_by_age(predicted.loans, predicted.outcomes, STATUSES.index(status))
    print(f'\n{status}, monthly rate by age\n{rates.round(4).to_string()}')
    assert (rates.simulated / rates.actual - 1).abs().max() < 0.25, rates.round(4).to_dict('list')


def test_reconstruction_ends_as_known(reconstructed):
    """Reconstructed histories should end in each loan's known month, status and total paid."""
    actual = observed_outcomes(reconstructed.loans)
    assert (reconstructed.outcomes['last_pymnt_month'] == actual.last_pymnt_month.values).mean() > 0.99
    assert reconstructed.status.matched[['Paid off', 'Charged off']].min() > 0.95
    assert reconstructed.comparison.ratio.total_pre_chargeoff == pytest.approx(1, abs=0.01)


def test_young_loans_stay_near_prior(trained):
    """
    A loan that is current after 3 months or less says little, so its outcomes should
    hardly move its embedding, and less than those of loans that were charged off.
    """
    shift = loan_embeddings(trained.loans, known_outcomes=True) - loan_embeddings(trained.loans)
    shift = shift.norm(dim=1).numpy()
    young = (trained.loans.n_report_d <= 3) & (trained.loans.loan_status == 'Current')
    charged_off = trained.loans.loan_status == 'Charged Off'
    assert np.median(shift[young]) < 0.5
    assert np.median(shift[young]) < np.median(shift[charged_off])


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
    its probability of every last payment month and status should match simulated shares,
    including when the chances of paying off and falling into arrears change with age.
    """
    torch.manual_seed(0)
    term, n_sims = 36, 100_000
    loan = pd.DataFrame({'loan_amnt': [5000], 'int_rate': [9.5], 'installment': [159.95], 'n_report_d': [term], 'term_numeric': [term]})
    age_effect = AgeEffectNet()
    with torch.no_grad():
        age_effect.start[:] = torch.tensor([-1., 1.5])
        age_effect.slope[:] = torch.tensor([2., -1.])
        age_offsets = age_effect(torch.tensor([term]), term)
    portfolio = Portfolio(**loan_tensors(loan, n_sims=n_sims), device='cpu')
    for t in range(1, term + 1):
        states = portfolio.current_hidden_states
        logits = Template.DEMO_LOGITS[states] + (states == 1).unsqueeze(1) * age_offsets[0, t]
        portfolio.step(torch.distributions.Categorical(logits=logits).sample())
    shape = (term + 1, len(STATUSES))
    simulated = torch.zeros(shape).index_put_(
        (portfolio.get_last_payment_month(), portfolio.get_status()), torch.ones(n_sims), accumulate=True) / n_sims

    months = torch.arange(term + 1)
    terms = [torch.full((term + 1,), float(loan[name][0])) for name in ('loan_amnt', 'installment', 'int_rate')]
    log_path, total, last, final = last_payment_paths(
        Template.DEMO_LOGITS.expand(term + 1, 8, 8), age_offsets.expand(term + 1, -1, -1), *terms, torch.full((term + 1,), term), months)
    path = log_path.exp()
    exact = torch.zeros(shape).index_put_(
        (months.view(-1, 1, 1).expand_as(final), STATE_STATUS[final]), path, accumulate=True)

    assert exact.sum().item() == pytest.approx(1, abs=1e-4)
    assert (exact - simulated).abs().max() < 0.01
    dollars = portfolio.scaling_factor
    assert (path * total).sum().item() == pytest.approx(
        portfolio.get_total_pre_chargeoff().mean().item() * dollars, rel=0.01)
    assert (path * last).sum().item() == pytest.approx(portfolio.get_last_payment().mean().item() * dollars, rel=0.02)
