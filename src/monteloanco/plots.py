"""Charts used by the notebooks."""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.special import logit

from .simulation import reconstruct


def interpolate_payments(loan):
    """
    Monthly payments for one loan (a row of the loan table), interpolated from the
    total paid and the month and amount of the last payment. These are not observed
    monthly payments, so use them in charts only. A last payment made after the
    observed months is left out, so the series can add up to less than the total.
    """
    months = np.arange(1, int(loan.n_report_d) + 1)
    earlier = months < loan.last_pymnt_month
    payments = earlier * (loan.total_pre_chargeoff - loan.last_pymnt_amnt) / max(earlier.sum(), 1)
    payments[months == loan.last_pymnt_month] = loan.last_pymnt_amnt
    return payments


def plot_transition_matrices(probs, baseline=None):
    """Heatmap per transition matrix, or of its difference from `baseline`."""
    if baseline is not None:
        probs = probs - baseline
    fig, axes = plt.subplots(1, len(probs), figsize=(3 * len(probs), 3), squeeze=False)
    for i, ax in enumerate(axes[0]):
        sns.heatmap(probs[i].cpu().numpy(), ax=ax, linewidth=0.5, cmap='vlag')
        ax.set_title(f'Heatmap {i+1}')
    plt.tight_layout()
    plt.show()


def plot_histories(portfolio, names, loan=None):
    """Line per simulation for each named history, next to the actual payments of `loan` if given."""
    histories = portfolio.get_histories()
    fig, axes = plt.subplots(1, len(names) + (loan is not None), figsize=(15, 3))
    for ax, name in zip(axes, names):
        sns.lineplot(histories[name].cpu().numpy(), ax=ax, palette='colorblind', legend=False)
        ax.set_title(name.replace('_', ' ').title())
    if loan is not None:
        _plot_actual(axes[-1], loan)
    plt.tight_layout()
    plt.show()


def plot_history_means(portfolio, names, loan):
    """Mean of all simulations with its 95% confidence band, next to the actual payments of `loan`."""
    histories = portfolio.get_histories()
    fig, axes = plt.subplots(1, len(names) + 1, figsize=(15, 3))
    for ax, name in zip(axes, names):
        long = pd.DataFrame(histories[name].cpu().numpy()).reset_index().melt(id_vars='index')
        sns.lineplot(long, x='index', y='value', errorbar=('ci', 95), ax=ax)
        ax.set_title(name.replace('_', ' ').title())
    _plot_actual(axes[-1], loan)
    plt.tight_layout()
    plt.show()


def plot_payments(loans, n_sims=50, device='cpu'):
    """Reconstructed states and payments for each loan, next to the interpolated actual payments."""
    fig, axes = plt.subplots(len(loans), 3, figsize=(15, 2 * len(loans)), squeeze=False)
    for i, axs in enumerate(axes):
        histories = reconstruct(loans.iloc[[i]], n_sims, device).get_histories()
        sns.lineplot(histories['hidden_states'].cpu().numpy(), ax=axs[0], palette='colorblind', legend=False)
        sns.lineplot(histories['payments'].cpu().numpy(), ax=axs[1], palette='colorblind', legend=False)
        sns.lineplot(interpolate_payments(loans.iloc[i]), ax=axs[2], legend=False)
        axs[0].set_title(f'Hidden States {i+1}')
        axs[1].set_title(f'Reconstructed Payments {i+1}')
        axs[2].set_title(f'Actual Payments {i+1}')
        for ax in axs:
            ax.set_ylim(0)
    plt.tight_layout()
    plt.show()


def plot_score_by_profit(loans, min_months=60):
    """Distribution of the default score, coloured by gross profit on loans observed long enough."""
    mature = loans[loans.n_report_d >= min_months]
    profit = mature.total_pre_chargeoff - mature.loan_amnt
    sns.displot(
        x=logit(mature.score).rename('logit_score'),
        hue=pd.cut(profit, bins=20).rename('gross_profit_bin'),
        kind='hist', palette='vlag_r', height=5, aspect=1.5,
    )
    plt.show()


def plot_simulated_vs_actual(actual, simulated, metrics, n_points=1_000):
    """Scatter of a sample of loans, annotated with a row of `compare_outcomes`."""
    df = pd.DataFrame({'actual': actual, 'simulated': simulated})
    ax = sns.regplot(data=df.sample(min(n_points, len(df)), random_state=0), x='actual', y='simulated', ci=95)
    ax.text(0.05, 0.95, f"RMSE={metrics.rmse:.2f}\n$R^2$={metrics.r2:.2f}", transform=ax.transAxes, va='top')
    ax.set_title(actual.name)
    plt.show()


def _plot_actual(ax, loan):
    sns.lineplot(interpolate_payments(loan), ax=ax)
    ax.set_title('Actual Payments')
    ax.set_ylim(0)
