"""Simulating loans and comparing the outcomes with what was observed."""
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import r2_score, root_mean_squared_error

from .data import loan_tensors
from .model import model
from .training import PARAM_NAME
from .transitions import LearnedTransition, Template


def trained_provider():
    """Transition matrices from the parameters currently in the pyro param store."""
    return LearnedTransition(name=PARAM_NAME, init_logits=Template.DEMO_LOGITS, trainable=False)


@torch.no_grad()
def simulate(loans, provider=None, n_sims=1, device='cpu'):
    """
    Simulate each loan `n_sims` times over the months it was observed. Returns
    the Portfolio, whose columns are the full set of loans repeated `n_sims` times.
    """
    return model(
        batch_id=0,
        tmat_provider=provider or trained_provider(),
        **loan_tensors(loans, device, n_sims),
    )


def simulate_outcomes(loans, provider=None, n_sims=100, device='cpu', max_rows=100_000):
    """
    Simulate the two observed statistics in dollars, working in chunks to limit
    memory. Returns arrays of shape (n_sims, n_loans).
    """
    outcomes = {'total_pre_chargeoff': [], 'last_pymnt_amnt': []}
    chunk = max(1, max_rows // len(loans))
    for start in range(0, n_sims, chunk):
        n = min(chunk, n_sims - start)
        portfolio = simulate(loans, provider, n, device)
        for name, values in (
            ('total_pre_chargeoff', portfolio.get_total_pre_chargeoff()),
            ('last_pymnt_amnt', portfolio.get_last_payment()),
        ):
            outcomes[name].append((values * portfolio.scaling_factor).view(n, len(loans)).cpu().numpy())
    return {name: np.concatenate(values) for name, values in outcomes.items()}


def compare_outcomes(loans, outcomes, interval=0.9):
    """
    Compare simulated with actual outcomes, one row per statistic: portfolio
    totals, per-loan error of the simulated mean, and the share of loans whose
    actual value falls within the central simulated interval.
    """
    tail = (1 - interval) / 2
    rows = {}
    for name, simulated in outcomes.items():
        actual, mean = loans[name].values, simulated.mean(0)
        low, high = np.quantile(simulated, [tail, 1 - tail], axis=0)
        rows[name] = {
            'actual': actual.sum(),
            'simulated': mean.sum(),
            'ratio': mean.sum() / actual.sum(),
            'rmse': root_mean_squared_error(actual, mean),
            'r2': r2_score(actual, mean),
            'coverage': ((actual >= low) & (actual <= high)).mean(),
        }
    return pd.DataFrame(rows).T


def simulated_profit(loans, outcomes):
    """Payments received over the observed months less the amount lent, (n_sims, n_loans)."""
    return outcomes['total_pre_chargeoff'] - loans['loan_amnt'].values
