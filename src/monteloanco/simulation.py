"""Simulating loans and comparing the outcomes with what was observed."""
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import r2_score, root_mean_squared_error

from .data import loan_tensors
from .model import guide, model, observation_std
from .portfolio import Portfolio
from .training import BATCH_ID, loan_embeddings, trained_decoder


@torch.no_grad()
def simulate(loans, n_sims=1, device='cpu'):
    """
    Simulate each loan `n_sims` times over the months it was observed, from its
    trained parameters, which are found by row number (`loans.index`). Returns the
    Portfolio, whose columns are the full set of loans repeated `n_sims` times.
    """
    return guide(
        batch_id=BATCH_ID,
        embedding_size=loan_embeddings().shape[1],
        transition_net=trained_decoder(),
        **loan_tensors(loans, device, n_sims),
    )


@torch.no_grad()
def simulate_prior(loans, n_sims=1, device='cpu'):
    """
    As `simulate`, but from the model before it has seen any outcomes. The global
    prior scale is drawn once per call, so is shared by all loans and simulations.
    """
    return model(batch_id=BATCH_ID, transition_net=torch.nn.Identity(), **loan_tensors(loans, device, n_sims))


@torch.no_grad()
def simulate_matrix(loans, probs, n_sims=1, device='cpu'):
    """As `simulate`, but with one given (8, 8) transition matrix for every loan."""
    tensors = loan_tensors(loans, device, n_sims)
    del tensors['batch_idx']
    portfolio = Portfolio(**tensors)
    for _ in range(portfolio.max_timesteps):
        states = torch.distributions.Categorical(probs.to(device)[portfolio.current_hidden_states]).sample()
        portfolio.step(states)
    return portfolio


def simulate_outcomes(loans, simulator=simulate, n_sims=100, device='cpu', max_rows=100_000):
    """
    Simulate the two observed statistics in dollars, working in chunks to limit
    memory. Returns arrays of shape (n_sims, n_loans).
    """
    outcomes = {'total_pre_chargeoff': [], 'last_pymnt_amnt': []}
    chunk = max(1, max_rows // len(loans))
    for start in range(0, n_sims, chunk):
        n = min(chunk, n_sims - start)
        portfolio = simulator(loans, n_sims=n, device=device)
        for name, values in (
            ('total_pre_chargeoff', portfolio.get_total_pre_chargeoff()),
            ('last_pymnt_amnt', portfolio.get_last_payment()),
        ):
            outcomes[name].append((values * portfolio.scaling_factor).view(n, len(loans)).cpu().numpy())
    return {name: np.concatenate(values) for name, values in outcomes.items()}


def compare_outcomes(loans, outcomes, interval=0.9, seed=0):
    """
    Compare simulated with actual outcomes, one row per statistic: portfolio
    totals, per-loan error of the simulated mean, and the share of loans whose
    actual value falls within the central simulated interval.

    The intervals include the observation noise the model assumes, as simulations
    alone leave it out. Totals and errors do not.
    """
    tail = (1 - interval) / 2
    noise_std = observation_std(torch.tensor(loans.n_report_d.values)).numpy()
    rng = np.random.default_rng(seed)
    rows = {}
    for name, simulated in outcomes.items():
        actual, mean = loans[name].values, simulated.mean(0)
        noisy = simulated + noise_std * rng.standard_normal(simulated.shape)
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


def simulated_profit(loans, outcomes):
    """Payments received over the observed months less the amount lent, (n_sims, n_loans)."""
    return outcomes['total_pre_chargeoff'] - loans['loan_amnt'].values
