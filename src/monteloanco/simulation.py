"""Simulating loans and comparing the outcomes with what was observed."""
import numpy as np
import pandas as pd
import pyro
import torch
from sklearn.metrics import r2_score, root_mean_squared_error

from .data import loan_tensors, observed_outcomes, origination_tensor, outcome_tensors
from .likelihood import sample_known_path
from .model import guide, model, monthly_offsets, observation_std, quarters_issued, quarters_needed, scaled
from .portfolio import CHARGED_OFF, STATE_STATUS, STATUSES, Portfolio
from .training import load_params, trained_features, trained_networks
from .transitions import Template, construct_transition_logits


@torch.no_grad()
def predict(loans, n_sims=1, device='cpu'):
    """
    Simulate each loan `n_sims` times over its `n_report_d` months from the trained model
    alone, without looking at its outcomes. Returns the Portfolio, whose columns are the
    full set of loans repeated `n_sims` times.
    """
    x = origination_tensor(loans, trained_features(), device, n_sims)
    return model(loan_tensors(loans, device, n_sims), x, n_sims=n_sims, **trained_networks())


def _known_offsets(networks, inputs, embeddings, n_sims):
    path = networks['calendar'].sample_paths(n_sims, quarters_needed(inputs))
    vintages = networks['vintages'].sample_paths(n_sims, quarters_issued(inputs))
    return monthly_offsets(networks['age_effect'], path, networks['calendar'].snapshot_effect, inputs, int(inputs['num_timesteps'].max()), embeddings, vintages)


@torch.no_grad()
def reconstruct(loans, n_sims=1, device='cpu'):
    """
    As `predict`, but sampling only histories that end in each loan's known outcomes, to
    show what is likely to have happened in each past month. Not a prediction.
    """
    inputs, outcomes = loan_tensors(loans, device, n_sims), outcome_tensors(loans, device, n_sims)
    x, networks = origination_tensor(loans, trained_features(), device, n_sims), trained_networks()
    embeddings = guide(inputs, x, outcomes, **networks)
    logits = construct_transition_logits(networks['decoder'](embeddings))
    age_offsets = _known_offsets(networks, inputs, embeddings, n_sims)
    path, lump_sums = sample_known_path(logits, age_offsets, networks['lump_sums'], networks.get('arrears_signs'), **scaled(inputs, outcomes))
    signs = networks.get('arrears_signs')
    portfolio = Portfolio(**inputs, device=device, lump_sums=lump_sums, fee_chance=signs.fee_chance if signs is not None else None)
    for states in path:
        portfolio.step(states)
    return portfolio


def past_arrears(loans, n_sims=100, device='cpu', max_rows=200_000):
    """
    Each loan's chance of having been behind at any point before the snapshot, and the months it spent
    behind on average, from reconstructed histories. Evidence of possible difficulty, not proof.
    With fewer than 100 or so histories, small chances such as 5% can't be told from 0.
    Needs weights trained with `learn_arrears`, such as arrears_params.pt.
    """
    if 'arrears_signs' not in trained_networks():
        raise ValueError('These weights ignore late fees and interest, so miss most past arrears: load arrears_params.pt')
    ever, months = np.zeros(len(loans)), np.zeros(len(loans))
    chunk = max(1, max_rows // len(loans))
    for start in range(0, n_sims, chunk):
        n = min(chunk, n_sims - start)
        states = torch.stack(reconstruct(loans, n_sims=n, device=device).hidden_states_history[1:]).view(-1, n, len(loans))
        month = torch.arange(1, len(states) + 1, device=device).view(-1, 1, 1)
        observed = month <= torch.tensor(loans.n_report_d.values.copy(), device=device)
        behind = ((states >= 2) & (states < CHARGED_OFF) & observed).sum(0)
        ever += (behind > 0).sum(0).cpu().numpy() / n_sims
        months += behind.sum(0).cpu().numpy() / n_sims
    return pd.DataFrame({'ever_behind': ever, 'months_behind': months}, index=loans.index)


def to_maturity(loans, extra_months=12):
    """
    The same loans, to be simulated from issue to the end of their term, and `extra_months`
    more for late loans to finish.
    """
    return loans.assign(n_report_d=loans.term_numeric + extra_months)


@torch.no_grad()
def project(loans, n_sims=1, device='cpu', extra_months=12, recession=None):
    """
    Simulate existing loans on from the snapshot to the end of their term, and `extra_months`
    more for late loans to finish. Returns the Portfolio of months after the snapshot only.

    Each loan starts from its known status and outstanding principal, with its embedding
    drawn from the guide. The status "late over 30 days" covers several states, so the
    state is drawn from histories that fit the loan's outcomes. Closed loans pay nothing.

    `recession`, (multiple, quarters), tests a recession that starts straight after the snapshot:
    arrears run at `multiple` times normal for that many quarters.
    """
    inputs, outcomes = loan_tensors(loans, device, n_sims), outcome_tensors(loans, device, n_sims)
    x, networks = origination_tensor(loans, trained_features(), device, n_sims), trained_networks()
    embeddings = guide(inputs, x, outcomes, **networks)
    logits = construct_transition_logits(networks['decoder'](embeddings))
    months = inputs['num_timesteps']
    age_offsets = _known_offsets(networks, inputs, embeddings, n_sims)
    path, (lump_month, _) = sample_known_path(logits, age_offsets, networks['lump_sums'], networks.get('arrears_signs'), **scaled(inputs, outcomes))
    states = path[
        months - 1, torch.arange(len(months), device=device)]
    # where a sampled state disagrees with the known status, use the status
    known = torch.tensor([0, 1, 2, 3, CHARGED_OFF], device=device)[outcomes['status']]
    states = torch.where(STATE_STATUS.to(device)[states] == outcomes['status'], states, known)

    balances = torch.tensor(loans.out_prncp.values).repeat(n_sims).to(device)
    start = {'months': months, 'states': states, 'balances': balances * ((states > 0) & (states < CHARGED_OFF)),
             'paid_lump': lump_month > 0}
    inputs['num_timesteps'] = (inputs['term'] + extra_months - months).clamp(min=1)
    conditioned = pyro.condition(model, data={'z': embeddings})
    return conditioned(inputs, x, start=start, n_sims=n_sims, recession=recession, **networks)


@torch.no_grad()
def simulate_matrix(loans, probs, n_sims=1, device='cpu'):
    """As `predict`, but with one given (7, 7) transition matrix for every loan."""
    portfolio = Portfolio(**loan_tensors(loans, device, n_sims), device=device)
    for _ in range(portfolio.max_timesteps):
        states = torch.distributions.Categorical(probs.to(device)[portfolio.current_hidden_states]).sample()
        portfolio.step(states)
    return portfolio


def simulate_prior(loans, n_sims=1, device='cpu'):
    """The untrained baseline: the hand-set matrix for every loan."""
    return simulate_matrix(loans, Template.DEMO_PROBS, n_sims, device)


def simulate_outcomes(loans, simulator=predict, n_sims=100, device='cpu', max_rows=100_000):
    """
    Simulate the six outcomes in `observed_outcomes`, and the principal left unpaid, with
    amounts in dollars, working in chunks to limit memory. Returns arrays of shape (n_sims, n_loans).
    """
    outcomes = {'total_pre_chargeoff': [], 'last_pymnt_amnt': [], 'last_pymnt_month': [], 'status': [], 'paid_late_fee': [], 'interest_paid': [], 'unpaid_principal': []}
    chunk = max(1, max_rows // len(loans))
    for start in range(0, n_sims, chunk):
        n = min(chunk, n_sims - start)
        portfolio = simulator(loans, n_sims=n, device=device)
        for name, values in (
            ('total_pre_chargeoff', portfolio.get_total_pre_chargeoff() * portfolio.scaling_factor),
            ('last_pymnt_amnt', portfolio.get_last_payment() * portfolio.scaling_factor),
            ('last_pymnt_month', portfolio.get_last_payment_month()),
            ('status', portfolio.get_status()),
            ('paid_late_fee', portfolio.get_paid_late_fee()),
            ('interest_paid', portfolio.get_interest_paid() * portfolio.scaling_factor),
            ('unpaid_principal', portfolio.get_unpaid_principal() * portfolio.scaling_factor),
        ):
            outcomes[name].append(values.view(n, len(loans)).cpu().numpy())
    return {name: np.concatenate(values) for name, values in outcomes.items()}


def simulate_ensemble(loans, simulator, paths, n_sims=200, **kwargs):
    """
    As `simulate_outcomes`, with `n_sims` shared equally between the saved weights in `paths`, so the
    range also covers how much separately trained models disagree. Rows are in order of `paths`.
    The last of them stay loaded.
    """
    if not paths or n_sims % len(paths):
        raise ValueError(f'n_sims must be a multiple of the number of weights, {len(paths)}')
    members = []
    for path in paths:
        load_params(path)
        members.append(simulate_outcomes(loans, simulator, n_sims // len(paths), **kwargs))
    return {name: np.concatenate([member[name] for member in members]) for name in members[0]}


def range_by_source(totals, n_members):
    """
    Spread of a simulated total from `simulate_ensemble`, split by source. `economy and chance` is the
    average spread within one model. `model` is the spread between models' averages, less what
    chance alone would give with this many simulations. Standard deviations, and both combined.
    """
    members = np.asarray(totals).reshape(n_members, -1)
    within = members.var(axis=1, ddof=1).mean()
    between = max(members.mean(axis=1).var(ddof=1) - within / members.shape[1], 0.)
    return pd.Series({'economy and chance': within ** 0.5, 'model': between ** 0.5, 'both': (within + between) ** 0.5})


def compare_outcomes(loans, outcomes, interval=0.9, seed=0):
    """
    Compare simulated with actual payments, one row per outcome except status, which
    `compare_status` covers: portfolio totals, per-loan error of the simulated mean, and the share of loans whose
    actual value falls within the central simulated interval.

    The intervals include the observation noise the model assumes, as simulations
    alone leave it out. Totals and errors do not. The last payment month has no noise.
    """
    tail = (1 - interval) / 2
    noise_std = observation_std(torch.tensor(loans.n_report_d.values)).numpy()
    rng = np.random.default_rng(seed)
    observed = observed_outcomes(loans)
    rows = {}
    for name in ('total_pre_chargeoff', 'last_pymnt_amnt', 'last_pymnt_month'):
        simulated = outcomes[name]
        actual, mean = observed[name].values, simulated.mean(0)
        noisy = simulated + (name != 'last_pymnt_month') * noise_std * rng.standard_normal(simulated.shape)
        # 'weibull' quantiles give the intended coverage even with few simulations
        low, high = np.quantile(noisy, [tail, 1 - tail], axis=0, method='weibull')
        rows[name] = {
            'actual': actual.sum(),
            'simulated': mean.sum(),
            'ratio': mean.sum() / actual.sum(),
            'rmse': root_mean_squared_error(actual, mean),
            'r2': r2_score(actual, mean),
            'coverage': ((actual >= low) & (actual <= high)).mean(),
        }
    return pd.DataFrame(rows).T


def compare_status(loans, outcomes):
    """
    Share of loans in each status at the end of the observed months, actual and simulated,
    and `matched`: for loans that really have the status, how often simulations agree.
    """
    actual, simulated = observed_outcomes(loans).status.values, outcomes['status']
    return pd.DataFrame([{
        'actual': (actual == code).mean(),
        'simulated': (simulated == code).mean(),
        'matched': (simulated[:, actual == code] == code).mean() if (actual == code).any() else np.nan,
    } for code in range(len(STATUSES))], index=STATUSES)


def event_rates_by_age(loans, outcomes, status, ages=((1, 6), (7, 12), (13, 24), (25, 35))):
    """
    Monthly rate at which loans make their last payment and end in `status` (an index into
    STATUSES), actual and simulated, by range of loan ages. As a share of loans still paying.
    """
    observed = observed_outcomes(loans)

    def rates(month, final):
        return [((month >= a) & (month <= b) & (final == status)).sum()
                / sum((month >= m).sum() for m in range(a, b + 1)) for a, b in ages]

    return pd.DataFrame({
        'actual': rates(observed.last_pymnt_month.values, observed.status.values),
        'simulated': rates(outcomes['last_pymnt_month'], outcomes['status']),
    }, index=[f'{a}-{b}' for a, b in ages])


def simulated_profit(loans, outcomes):
    """Payments received over the observed months less the amount lent, (n_sims, n_loans)."""
    return outcomes['total_pre_chargeoff'] - loans['loan_amnt'].values


def reprice(loans, int_rate):
    """The same loans at another annual interest rate (%), with installments to match."""
    monthly = int_rate / 1200
    return loans.assign(int_rate=float(int_rate), installment=loans.loan_amnt * monthly / (1 - (1 + monthly) ** -loans.term_numeric))


def profit_by_rate(loans, groups, rates, n_sims=20, seed=0):
    """
    Lifetime profit as a share of the amount lent, by group of loans (rows) and interest rate
    charged (columns), simulated from origination data alone. Assumes the rate changes payments but
    not who borrows or how they behave, and leaves out recoveries, funding and running costs.
    """
    table = {}
    for rate in rates:
        pyro.set_rng_seed(seed)  # the same good and bad times at every rate
        priced = to_maturity(reprice(loans, rate))
        profit = pd.Series(simulated_profit(priced, simulate_outcomes(priced, predict, n_sims)).mean(0), index=loans.index)
        table[rate] = profit.groupby(groups, observed=True).sum() / loans.loan_amnt.groupby(groups, observed=True).sum()
    return pd.DataFrame(table).rename_axis(columns='interest rate, %')


def break_even_rates(profits):
    """The rate at which each row of `profit_by_rate` crosses 0, or NaN if it doesn't within the rates tried."""
    return profits.apply(lambda row: np.interp(0, row.values, row.index.astype(float), left=np.nan, right=np.nan), axis=1).rename('break-even rate, %')
