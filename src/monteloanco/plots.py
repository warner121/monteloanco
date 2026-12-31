"""Charts used by the notebooks."""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from .data import FIRST_YEAR
from .scoring import up_to_date_chances
from .simulation import project, reconstruct
from .training import load_params, trained_networks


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


def plot_past_and_future(loans, past_weights='arrears_params.pt', future_weights='forecast_params.pt', n_sims=1_000, n_lines=8):
    """
    A row per open loan, either side of the snapshot: histories that fit its known outcomes, then
    projections to maturity. Left, total paid so far, with 50% and 90% ranges and a few single
    simulations. Right, the share of simulations in each status. Recoveries are left out.

    The two sides use different weights: only the arrears model sees past arrears that were
    caught up, and it projects too few charge-offs. `future_weights` stay loaded.
    """
    groups = [('Up to date', [1], '#257de0'), ('Late', [2, 3, 4, 5], '#f47230'), ('Paid off', [0], '#00b894'), ('Charged off', [6], '#f2a600')]
    rows = [loans.iloc[[i]] for i in range(len(loans))]
    load_params(past_weights)
    pasts = [reconstruct(row, n_sims).get_histories() for row in rows]
    load_params(future_weights)
    futures = [project(row, n_sims).get_histories() for row in rows]
    fig, axes = plt.subplots(len(loans), 2, figsize=(14, 3.6 * len(loans)), squeeze=False)
    for (ax, status_ax), row, past, future in zip(axes, rows, pasts, futures):
        loan = row.iloc[0]
        now, paid = int(loan.n_report_d), loan.total_pre_chargeoff
        before = np.vstack([np.zeros(n_sims), past['payments'].cpu().numpy().cumsum(0)])
        after = paid + np.vstack([np.zeros(n_sims), future['payments'].cpu().numpy().cumsum(0)])
        for months, totals, color in ((np.arange(now + 1), before, '#666666'), (now + np.arange(len(after)), after, '#257de0')):
            for low, high, alpha in ((0.05, 0.95, 0.15), (0.25, 0.75, 0.25)):
                ax.fill_between(months, *np.quantile(totals, [low, high], axis=1), color=color, alpha=alpha, linewidth=0)
            ax.plot(months, totals[:, :n_lines], color=color, linewidth=0.7, alpha=0.5)
            ax.plot(months, np.median(totals, axis=1), color=color, linewidth=2)
        ax.plot(now, paid, 'o', color='#191919', markersize=8, markeredgecolor='white', markeredgewidth=2, zorder=5)
        ax.annotate('known total paid', (now, paid), xytext=(8, -14), textcoords='offset points', color='#191919')
        ax.set(title=f'{loan.loan_status}, grade {loan.sub_grade}: total paid, $', ylim=(0, 1.15 * max(before.max(), after.max())))
        ax.yaxis.set_major_formatter('{x:,.0f}')
        states = np.vstack([np.ones((1, n_sims)), past['hidden_states'].cpu().numpy(), future['hidden_states'].cpu().numpy()])
        shares = [np.isin(states, members).mean(1) for _, members, _ in groups]
        status_ax.stackplot(np.arange(len(states)), shares, labels=[name for name, _, _ in groups], colors=[color for _, _, color in groups],
                            edgecolor='white', linewidth=1)
        status_ax.set(title='Share of simulations in each status', ylim=(0, 1))
        status_ax.yaxis.set_major_formatter('{x:.0%}')
        status_ax.legend(loc='upper left', bbox_to_anchor=(1, 1), frameon=False)
        for each in (ax, status_ax):
            each.axvline(now, color='#191919', linewidth=1, linestyle='--')
            each.set(xlabel='months since issue', xlim=(0, len(states) - 1))
            each.spines[['top', 'right']].set_visible(False)
        ax.text(now - 0.5, 0.97, 'past, inferred', transform=ax.get_xaxis_transform(), ha='right', va='top', color='#666666')
        ax.text(now + 0.5, 0.97, 'future, projected', transform=ax.get_xaxis_transform(), va='top', color='#666666')
    plt.tight_layout()
    plt.show()


def plot_exact_and_simulated(chances):
    """Chance of each last payment month, by status, from `exact_and_simulated_chances`: exact lines, simulated dots."""
    statuses = chances.index.unique('status')
    fig, axes = plt.subplots(1, len(statuses), figsize=(3 * len(statuses), 3))
    for ax, status in zip(axes, statuses):
        by_month = chances.xs(status, level='status')
        ax.plot(by_month.index, by_month.exact, label='exact')
        ax.plot(by_month.index, by_month.simulated, '.', label='simulated')
        ax.set(title=status, xlabel='last payment month')
    axes[0].set_ylabel('chance')
    axes[0].legend()
    plt.tight_layout()
    plt.show()


def plot_age_effect(loans):
    """Average monthly chance that an up-to-date loan pays off, or falls into arrears, by age and term."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 3))
    for term, group in loans.groupby('term_numeric'):
        chances = up_to_date_chances(group, int(term)).mean(0)
        for ax, state, title in zip(axes, (0, 2), ('Pays off early', 'Falls into arrears')):
            ax.plot(range(1, int(term) + 1), chances[1:, state], label=f'{term:.0f} months')
            ax.set(title=title, xlabel='loan age, months', ylabel='chance each month')
    for ax in axes:
        ax.set_ylim(bottom=0)
    axes[0].legend(title='term')
    plt.tight_layout()
    plt.show()


def plot_quarterly_effects():
    """Good and bad times, and good and bad vintages, as multiples of normal odds with 90% ranges."""
    networks = trained_networks()
    calendar, vintages = networks['calendar'], networks['vintages']
    panels = [('Paying off, by quarter', calendar, 0), ('Arrears, by quarter', calendar, 1), ('Arrears, by quarter of issue', vintages, 0)]
    fig, axes = plt.subplots(1, 3, figsize=(15, 3))
    for ax, (title, effect, column) in zip(axes, panels):
        mean = effect.mean.detach()[:, column].numpy()
        width = 1.645 * effect.log_spread.detach().exp()[:, column].numpy()
        year = FIRST_YEAR + np.arange(len(mean)) / 4
        ax.plot(year, np.exp(mean))
        ax.fill_between(year, np.exp(mean - width), np.exp(mean + width), alpha=0.3)
        ax.axhline(1, color='grey', linewidth=0.5)
        ax.set(title=title, ylabel='times normal odds')
    plt.tight_layout()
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
