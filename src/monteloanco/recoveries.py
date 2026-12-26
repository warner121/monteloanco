"""
Money collected after charge-off, as a share of the principal still owed.

Kept apart from the Pyro model, as it says nothing about how a loan behaves before charge-off.
The share does not depend on grade or term, so one curve covers all loans: nothing for the first
few months after the last payment, then a quick rise that levels off within about a year.
"""
from dataclasses import dataclass

import numpy as np
from scipy.optimize import curve_fit

from .data import FIRST_YEAR, SNAPSHOT_MONTH, observed_outcomes
from .portfolio import STATUSES

CHARGED_OFF_STATUS = STATUSES.index('Charged off')
MIN_EXPECTED = 0.0015  # smallest quarter used for the spread, as a share of all recoveries


@dataclass
class RecoveryCurve:
    """Net recoveries as a share of unpaid principal, by months since the last payment."""
    final_share: float
    delay: float   # months before anything is collected
    months: float  # how quickly the rest arrives
    spread: float  # how far good and bad periods differ from the curve, as a share of it

    def share(self, months):
        return self.final_share * (1 - np.exp(-np.clip(np.asarray(months) - self.delay, 0, None) / self.months))


def _charged_off(loans):
    """Charged-off loans, with calendar month of last payment and months from then to the snapshot."""
    observed = observed_outcomes(loans)
    last = (loans.issue_d.dt.year - FIRST_YEAR) * 12 + loans.issue_d.dt.month - 1 + observed.last_pymnt_month
    return loans.assign(last_paid=last, months_since=SNAPSHOT_MONTH - last)[observed.status == CHARGED_OFF_STATUS]


def fit_recoveries(loans):
    """
    Fit the curve to every charged-off loan. Each is seen once, at the snapshot, so the curve
    compares loans charged off at different times.
    """
    lost = _charged_off(loans)
    by_age = lost.groupby('months_since')[['net_recoveries', 'unpaid_principal']].sum()
    by_age = by_age[by_age.unpaid_principal > 0]
    fitted, _ = curve_fit(
        lambda months, *curve: RecoveryCurve(*curve, 0).share(months), by_age.index.values.astype(float),
        (by_age.net_recoveries / by_age.unpaid_principal).values, p0=(0.1, 4., 5.),
        sigma=by_age.unpaid_principal.values ** -0.5)
    curve = RecoveryCurve(*map(float, fitted), spread=0.)

    expected = curve.share(lost.months_since) * lost.unpaid_principal
    by_quarter = lost.assign(expected=expected).groupby(lost.last_paid // 3)[['net_recoveries', 'expected']].sum()
    by_quarter = by_quarter[by_quarter.expected > MIN_EXPECTED * expected.sum()]
    curve.spread = float((by_quarter.net_recoveries / by_quarter.expected).std())
    return curve


def expected_recoveries(loans, curve):
    """Net recoveries expected by the snapshot, and those still to come, in total for loans already charged off."""
    lost = _charged_off(loans)
    so_far = (curve.share(lost.months_since) * lost.unpaid_principal).sum()
    return so_far, curve.final_share * lost.unpaid_principal.sum() - so_far


def simulate_recoveries(loans, outcomes, curve, weight=1., seed=0):
    """
    Net recoveries still to come after the snapshot, (n_sims,), from two sources: `loans` already
    charged off, and simulated charge-offs in `outcomes` from `simulate_outcomes`, whose loans
    `weight` scales up if they are a sample. Collection is followed to the end, however long it takes.

    Each simulation draws one level for all loans, as periods differ far more than chance
    between thousands of loans would explain.
    """
    unpaid = np.where(outcomes['status'] == CHARGED_OFF_STATUS, outcomes['unpaid_principal'], 0.).sum(1)
    _, still_to_come = expected_recoveries(loans, curve)
    level = np.clip(np.random.default_rng(seed).normal(1, curve.spread, len(unpaid)), 0, None)
    return level * (curve.final_share * unpaid * weight + still_to_come)
