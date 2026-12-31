"""One loan at a time: how its outcomes are turned into a probability without sampling."""
import pandas as pd
import torch

from .data import loan_tensors, outcome_tensors
from .likelihood import last_payment_paths, outcome_log_joint
from .model import observation_std
from .portfolio import N_STATES, STATE_STATUS, STATUSES
from .simulation import simulate_matrix
from .transitions import Template


def _same_every_month(probs, n_loans, n_months):
    """One fixed matrix as the likelihood's arguments: logits for each loan, and no effect of age."""
    logits = Template.probs_to_logits(probs).expand(n_loans, N_STATES, N_STATES)
    return logits, torch.zeros(n_loans, n_months + 1, N_STATES)


def ways_to_last_payment(loan, probs=Template.DEMO_PROBS):
    """
    Every way one loan (a table of one row) could have made its last payment when it did: the
    states just before and after, the chance of that path under `probs`, what would have been
    paid, and `share`, how much of the probability of the loan's actual outcomes it accounts for.
    Leaves out lump sums and late fees and interest.
    """
    inputs, outcomes = loan_tensors(loan), outcome_tensors(loan)
    outcomes = {k: v for k, v in outcomes.items() if k not in ('paid_late_fee', 'interest_paid')}
    args = {k: v for k, v in inputs.items() if k not in ('term', 'issue_month')}
    fixed = _same_every_month(probs, 1, int(inputs['num_timesteps']))
    log_path, total, last, final = last_payment_paths(*fixed, **args, last_pymnt_month=outcomes['last_pymnt_month'])
    log_joint, _ = outcome_log_joint(*fixed, **args, **outcomes, amount_std=observation_std(inputs['num_timesteps']))
    share = torch.softmax(log_joint.flatten(), 0).view(N_STATES, N_STATES)
    before, after = torch.nonzero(torch.isfinite(log_path[0]), as_tuple=True)
    return pd.DataFrame({
        'state before': before, 'state after': after,
        'chance of path': log_path[0, before, after].exp(),
        'total paid': total.expand(1, N_STATES, N_STATES)[0, before, after],
        'last payment': last.expand(1, N_STATES, N_STATES)[0, before, after],
        'final status': [STATUSES[STATE_STATUS[s]] for s in final[0, before, after]],
        'share': share[before, after],
    })


def exact_and_simulated_chances(loan, probs=Template.DEMO_PROBS, n_sims=100_000):
    """
    Chance of every last payment month and status for one loan, summed exactly over paths and
    counted from `n_sims` simulations. Indexed by month and status.
    """
    inputs = {k: v for k, v in loan_tensors(loan).items() if k not in ('term', 'issue_month')}
    n_months = int(inputs['num_timesteps'])
    months = torch.arange(n_months + 1)
    log_path, _, _, final = last_payment_paths(
        *_same_every_month(probs, n_months + 1, n_months),
        **{k: v.expand(n_months + 1) for k, v in inputs.items()}, last_pymnt_month=months)
    exact = torch.zeros(n_months + 1, len(STATUSES)).index_put_(
        (months.view(-1, 1, 1).expand_as(final), STATE_STATUS[final]), log_path.exp(), accumulate=True)

    portfolio = simulate_matrix(loan, probs, n_sims)
    simulated = torch.zeros_like(exact).index_put_(
        (portfolio.get_last_payment_month(), portfolio.get_status()), torch.ones(n_sims), accumulate=True) / n_sims
    index = pd.MultiIndex.from_product([range(n_months + 1), STATUSES], names=['last payment month', 'status'])
    return pd.DataFrame({'exact': exact.flatten(), 'simulated': simulated.flatten()}, index=index)
