"""Does the trained model reproduce what the loans actually paid?"""
from functools import partial

import numpy as np
import pandas as pd
import pyro
import pytest
import torch

from monteloanco import Template
from monteloanco.data import loan_tensors, observed_outcomes, origination_tensor, split_by_issue_date
from monteloanco.likelihood import last_payment_paths, outcome_log_prob
from monteloanco.model import model, observation_std, scaled
from monteloanco.portfolio import CHARGED_OFF, N_STATES, STATE_STATUS, STATUSES, Portfolio
from monteloanco.recoveries import expected_recoveries, fit_recoveries
from monteloanco.scoring import default_probability, loan_embeddings
from monteloanco.simulation import event_rates_by_age, project, range_by_source, simulate_ensemble, simulate_matrix, simulate_outcomes, simulated_profit
from monteloanco.training import build_networks, save_params, trained_features, trained_networks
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
    rates = event_rates_by_age(predicted.loans, predicted.outcomes, STATUSES.index(status),
                               ages=((1, 3), (4, 6), (7, 9)))
    print(f'\n{status}, monthly rate by age\n{rates.round(4).to_string()}')
    assert (rates.simulated / rates.actual - 1).abs().max() < 0.25, rates.round(4).to_dict('list')


def test_projection_from_part_way(trained, all_loans):
    """
    Take 36-month loans issued since 2015 that have reached term, and project them from month 12 as if
    up to date then, knowing nothing later. Both sides count only loans that paid again after
    month 12, as the real loans' status at month 12 is not known. No holdout loan is old
    enough, so these were trained on, but the model has nothing specific to any one loan.
    """
    loans = all_loans[(all_loans.issue_d >= '2015-01-01') & (all_loans.term_numeric == 36) & (all_loans.n_report_d == 36)]
    age, n_sims = 12, 10
    inputs = loan_tensors(loans, n_sims=n_sims)
    rate, growth = inputs['int_rate'] / 1200, (1 + inputs['int_rate'] / 1200) ** age
    balances = inputs['loan_amnt'] * growth - inputs['installments'] * (growth - 1) / rate
    inputs['num_timesteps'] = inputs['num_timesteps'] - age
    months = torch.full_like(inputs['term'], age)
    pyro.set_rng_seed(1)
    with torch.no_grad():
        portfolio = model(inputs, origination_tensor(loans, trained_features(), n_sims=n_sims), **trained_networks(),
                          n_sims=n_sims, start={'months': months, 'states': torch.ones_like(months), 'balances': balances})
    paid_again = (portfolio.get_last_payment_month() > 0).numpy()
    total = portfolio.get_total_pre_chargeoff().numpy() * portfolio.scaling_factor

    observed = observed_outcomes(loans)
    kept = observed.last_pymnt_month > age
    actual = (observed.total_pre_chargeoff - age * loans.installment)[kept] / loans.installment[kept]
    simulated = total[paid_again] / inputs['installments'].numpy()[paid_again]
    charged_off = (portfolio.get_status().numpy()[paid_again] == 4).mean(), (observed.status[kept] == 4).mean()
    print(f'\nprojected from month 12: installments paid after, simulated {simulated.mean():.2f}, actual '
          f'{actual.mean():.2f}; charged off, simulated {charged_off[0]:.3f}, actual {charged_off[1]:.3f}; {kept.sum()} loans')
    assert simulated.mean() == pytest.approx(actual.mean(), rel=0.05)
    assert charged_off[0] == pytest.approx(charged_off[1], abs=0.03)


def test_recession_raises_charge_offs(trained):
    """In a recession, charge-offs of up-to-date loans should rise by about its multiple while it lasts."""
    loans = trained.loans[trained.loans.loan_status == 'Current'].head(5_000)
    rate, paid = [], []
    for recession in (None, (2., 6)):
        pyro.set_rng_seed(0)
        outcomes = simulate_outcomes(loans, partial(project, recession=recession), n_sims=10)
        # months are counted from the snapshot, and the last payment comes the month before falling behind
        last = outcomes['last_pymnt_month']
        still_paying = sum((last >= month).sum() for month in range(18))
        rate.append(((outcomes['status'] == 4) & (last < 18)).sum() / still_paying)
        paid.append(outcomes['total_pre_chargeoff'].sum())
    assert rate[1] / rate[0] == pytest.approx(2, rel=0.15)
    assert paid[1] < paid[0]


def test_ensemble_adds_model_uncertainty(trained, tmp_path):
    """Pooling identical models should add almost no spread, and shifting one's results should show up as the model's."""
    loans, paths = trained.loans.head(500), [tmp_path / '1.pt', tmp_path / '2.pt']
    for path in paths:
        save_params(path)
    pyro.set_rng_seed(0)
    total = simulate_ensemble(loans, project, paths, n_sims=100)['total_pre_chargeoff'].sum(1)
    assert len(total) == 100
    same = range_by_source(total, 2)
    assert same['model'] < same['economy and chance']
    total[50:] += 10 * total.std()
    assert range_by_source(total, 2)['model'] > 5 * same['economy and chance']


def test_recoveries(all_loans, reconstructed):
    """
    A curve fitted to loans issued before 2016 should predict what was collected on later ones, and
    simulated charge-offs should leave as much principal unpaid as real ones.
    """
    past, later = split_by_issue_date(all_loans, '2016-01-01')
    predicted, still_to_come = expected_recoveries(later, fit_recoveries(past))
    charged_off = later.loan_status.str.contains('Charged Off')
    assert predicted == pytest.approx(later.net_recoveries[charged_off].sum(), rel=0.25)
    assert still_to_come > 0

    lost = (observed_outcomes(reconstructed.loans).status == 4).values
    ended = reconstructed.outcomes['status'][:, lost] == 4
    simulated = np.where(ended, reconstructed.outcomes['unpaid_principal'][:, lost], 0.).sum() / ended.sum()
    assert simulated == pytest.approx(reconstructed.loans.unpaid_principal[lost].mean(), rel=0.05)


def test_projection_to_maturity(trained):
    """
    Projections start from the known balance, close nearly every loan by the end, and leave
    closed loans alone.
    """
    loans = trained.loans.sample(2_000, random_state=0)
    pyro.set_rng_seed(1)
    portfolio = project(loans, n_sims=5)
    closed = np.tile(loans.loan_status.str.contains('Paid|Charged').values, 5)
    dollars = portfolio.scaling_factor
    np.testing.assert_allclose(portfolio.balances_history[0] * dollars, np.tile(loans.out_prncp, 5), rtol=1e-4)
    assert (portfolio.get_total_pre_chargeoff().numpy()[closed] == 0).all()
    assert np.isin(portfolio.get_status().numpy()[~closed], [0, 4]).mean() > 0.98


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

    for closed in (0, CHARGED_OFF):  # paid off, charged off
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
        Template.DEMO_LOGITS.expand(term + 1, N_STATES, N_STATES), age_offsets.expand(term + 1, -1, -1), *terms, torch.full((term + 1,), term), months)
    path = log_path.exp()
    exact = torch.zeros(shape).index_put_(
        (months.view(-1, 1, 1).expand_as(final), STATE_STATUS[final]), path, accumulate=True)

    assert exact.sum().item() == pytest.approx(1, abs=1e-4)
    assert (exact - simulated).abs().max() < 0.01
    dollars = portfolio.scaling_factor
    assert (path * total).sum().item() == pytest.approx(
        portfolio.get_total_pre_chargeoff().mean().item() * dollars, rel=0.01)
    assert (path * last).sum().item() == pytest.approx(portfolio.get_last_payment().mean().item() * dollars, rel=0.02)


def test_likelihood_recognises_lump_sums(sample):
    """Loans simulated with a known chance of a lump sum should fit that chance better than others."""
    torch.manual_seed(0)
    pyro.set_rng_seed(0)
    nets = build_networks(0, 3)
    for parameter in nets['decoder'].parameters():
        parameter.data.zero_()
    loans, x = loan_tensors(sample, n_sims=3), origination_tensor(sample, (), n_sims=3)
    with torch.no_grad():
        nets['lump_sums'].logit_rate.fill_(-4.)
        nets['calendar'].mean.zero_()
        nets['calendar'].log_spread.fill_(-10.)
        nets['vintages'].log_spread.fill_(-10.)
        portfolio = model(loans, x, **nets)
        noise = observation_std(loans['num_timesteps'])
        dollars = portfolio.scaling_factor
        outcomes = {
            'total_pre_chargeoff': portfolio.get_total_pre_chargeoff() * dollars + noise * torch.randn(len(noise)),
            'last_pymnt_amnt': portfolio.get_last_payment() * dollars + noise * torch.randn(len(noise)),
            'last_pymnt_month': portfolio.get_last_payment_month(),
            'status': portfolio.get_status(),
        }
        logits = Template.DEMO_LOGITS.expand(len(noise), N_STATES, N_STATES)
        age_offsets = nets['age_effect'](loans['term'], int(loans['num_timesteps'].max()))
        fit = {}
        for logit_rate in (-5., -4., -3.):
            nets['lump_sums'].logit_rate.fill_(logit_rate)
            fit[logit_rate] = outcome_log_prob(
                logits, age_offsets, nets['lump_sums'], **scaled(loans, outcomes)).mean().item()
    assert max(fit, key=fit.get) == -4., fit
