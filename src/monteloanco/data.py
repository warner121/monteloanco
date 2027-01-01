"""Preparing the Lending Club snapshot, and loading all of it or a fixed sample."""
import gzip
from io import StringIO

import numpy as np
import pandas as pd
import torch

LOAN_COLUMNS = [
    'id', 'loan_amnt', 'int_rate', 'installment', 'n_report_d', 'total_pre_chargeoff', 'last_pymnt_amnt',
    'last_pymnt_month', 'loan_status', 'issue_d', 'term_numeric', 'grade', 'sub_grade', 'out_prncp',
    'unpaid_principal', 'net_recoveries', 'total_rec_late_fee', 'total_rec_int',
    # credit file at the time of application
    'annual_inc', 'dti', 'emp_years', 'home_ownership', 'fico_range_low', 'credit_age', 'acc_open_past_24mths',
    'num_tl_op_past_12m', 'mort_acc', 'revol_bal', 'bc_util', 'total_bal_ex_mort',
    'mths_since_last_delinq', 'mths_since_recent_inq', 'inq_last_6mths', 'num_rev_accts', 'percent_bc_gt_75',
    'bc_open_to_buy', 'total_bc_limit', 'tot_hi_cred_lim', 'total_rev_hi_lim', 'revol_util', 'application_type',
]

def sub_grade_number(loans):
    """Sub-grade from 1 (A1, safest) to 35 (G5)."""
    return 5 * loans.sub_grade.str[0].map('ABCDEFG'.index) + loans.sub_grade.str[1].astype(int)


def _scaled(name, centre, width, log=False, low=0., high=np.inf):
    """A credit file field scaled to roughly unit size, with missing values set to the centre."""
    def feature(loans):
        values = loans[name].astype(float).clip(low, high)
        return (((np.log1p(values) if log else values) - centre) / width).fillna(0.)
    return feature


def _recency(name, months):
    """How recent an event was: 1 if this month, fading over about `months`, and 0 if there is none on file."""
    return lambda loans: np.exp(-loans[name].astype(float) / months).fillna(0.)


# What the scorecard may see, each known at origination and scaled to roughly unit size.
# State, zip code and job title are left out: they can stand in for race, and so lead to unfair lending.
FEATURES = {
    'int_rate': lambda loans: (loans.int_rate - 13) / 5,
    'term_60': lambda loans: loans.term_numeric == 60,
    'sub_grade': lambda loans: (sub_grade_number(loans) - 11) / 6,
    'log_amount': lambda loans: np.log(loans.loan_amnt / 12_000),
    'income': _scaled('annual_inc', 11.1, 0.5, log=True, low=5_000, high=1_000_000),
    'debt_to_income': _scaled('dti', 18, 8.5, high=60),
    'years_employed': _scaled('emp_years', 6, 3.7),
    'not_employed': lambda loans: loans.emp_years.isna(),  # or left blank
    'rents': lambda loans: loans.home_ownership == 'RENT',
    'fico': _scaled('fico_range_low', 695, 31),
    'credit_age': _scaled('credit_age', 2.8, 0.45, log=True),
    'accounts_opened_24m': _scaled('acc_open_past_24mths', 1.6, 0.6, log=True),
    'accounts_opened_12m': _scaled('num_tl_op_past_12m', 1., 0.55, log=True),
    'mortgages': _scaled('mort_acc', 0.75, 0.7, log=True),
    'card_balances': _scaled('revol_bal', 9.3, 1.1, log=True),
    'card_utilisation': _scaled('bc_util', 59, 28, high=150),
    'non_mortgage_debt': _scaled('total_bal_ex_mort', 10.5, 0.9, log=True),
    'no_account_detail': lambda loans: loans.acc_open_past_24mths.isna(),  # most loans before 2012
    'recent_delinquency': _recency('mths_since_last_delinq', 24),
    'recent_inquiry': _recency('mths_since_recent_inq', 6),
    'inquiries_6m': _scaled('inq_last_6mths', 0.34, 0.45, log=True),
    'revolving_accounts': _scaled('num_rev_accts', 2.55, 0.53, log=True),
    'cards_nearly_full': _scaled('percent_bc_gt_75', 42, 36),
    'card_credit_unused': _scaled('bc_open_to_buy', 8.3, 1.9, log=True),
    'card_limits': _scaled('total_bc_limit', 9.6, 1.1, log=True, low=500),
    'all_limits': _scaled('tot_hi_cred_lim', 11.6, 1., log=True, low=1_000),
    'revolving_limits': _scaled('total_rev_hi_lim', 10.1, 0.9, log=True, low=500),
    'revolving_utilisation': _scaled('revol_util', 50, 25, high=150),
    'joint': lambda loans: loans.application_type == 'Joint App',
}
CREDIT_FILE = tuple(FEATURES)[list(FEATURES).index('income'):]

# Sub-grade and interest rate are left out: both are Lending Club's own verdict on the borrower, which
# another lender would not have. The interest rate still drives payments.
DEFAULT_FEATURES = ('term_60', 'log_amount', *CREDIT_FILE)

# Forecasts of the existing book add sub-grade, as a lender knows the grades it gave its own loans.
# Interest rate is still left out: it nearly repeats sub-grade, but Lending Club changed the rate it
# charged each sub-grade, so using it understates high-risk losses.
FORECAST_FEATURES = ('sub_grade', *DEFAULT_FEATURES)

HOLDOUT_START = '2018-01-01'

FIRST_YEAR = 2007  # issue months and calendar quarters are counted from January of this year
N_QUARTERS = 49    # quarters to the snapshot, 2007 Q1 to 2019 Q1
SNAPSHOT_MONTH = 3 * N_QUARTERS - 1  # March 2019
MONTHS_PAST_TERM = 12  # how long loans still owing at the end of their term are followed


# loan_status in the snapshot, as an index into portfolio.STATUSES
STATUS_CODES = {
    'Fully Paid': 0,
    'Current': 1,
    'In Grace Period': 2,
    'Late (16-30 days)': 2,
    'Late (31-120 days)': 3,
    'Default': 3,
    'Charged Off': 4,
}


def prepare_snapshot(df):
    """
    Clean the raw Lending Club snapshot and derive the number of months observed,
    the month of the last payment and the total paid before charge-off for each loan.
    """
    # drop loans with missing issue date
    df = df[df.issue_d.notna()].reset_index(drop=True)
    df.issue_d = pd.to_datetime(df.issue_d, format='%b-%Y')
    df.last_pymnt_d = pd.to_datetime(df.last_pymnt_d, format='%b-%Y')

    # where nothing was paid use the issue date, and bump payments in the first month to the next
    df.last_pymnt_d = df.last_pymnt_d.combine_first(df.issue_d)
    df.loc[df.issue_d == df.last_pymnt_d, 'last_pymnt_d'] = df.last_pymnt_d + pd.tseries.offsets.DateOffset(months=1)
    df['snapshot_d'] = df.last_pymnt_d.max()

    # months observed: up to the snapshot, or a year past the term if sooner. Stopping at the term, with the status from the
    # snapshot, made loans that stopped paying just before it look charged off within a month or two.
    df['term_numeric'] = pd.to_numeric(df.term.str.replace('months', ''), errors='coerce')
    issue_month = df.issue_d.dt.to_period('M').astype('int64')
    df['n_report_d'] = (df.snapshot_d.dt.to_period('M').astype('int64') - issue_month).clip(upper=df.term_numeric + MONTHS_PAST_TERM)

    # months from issue to the last payment, which can fall after the months observed
    df['last_pymnt_month'] = df.last_pymnt_d.dt.to_period('M').astype('int64') - issue_month
    # A quarter of loans that run to term make their last payment in the calendar month after it, having paid exactly what
    # was scheduled, and few ever paid a late fee. They weren't behind, so count as finishing on time
    df.loc[(df.loan_status == 'Fully Paid') & (df.last_pymnt_month == df.term_numeric + 1), 'last_pymnt_month'] -= 1

    # Current loans that last paid the month before the snapshot have a payment still to post, not
    # a missed one, so what is known about them ends a month earlier
    not_posted = (df.loan_status == 'Current') & (df.last_pymnt_month == df.n_report_d - 1)
    df.n_report_d -= not_posted.astype(int)

    df['total_pre_chargeoff'] = df.total_pymnt - df.recoveries
    # for charged-off loans, what was lost, and what has been collected since, after fees
    df['unpaid_principal'] = df.loan_amnt - df.total_rec_prncp
    df['net_recoveries'] = df.recoveries - df.collection_recovery_fee

    # credit file fields that need converting to numbers
    opened = pd.to_datetime(df.earliest_cr_line, format='%b-%Y', errors='coerce')
    df['credit_age'] = (df.issue_d - opened).dt.days / 365.25
    years = df.emp_length.str.extract(r'(\d+)', expand=False).astype(float)
    df['emp_years'] = years.mask(df.emp_length.str.startswith('<', na=False), 0.)
    return df


def load_loans(path='all_loans.jsonl.gz'):
    """Load every loan."""
    return pd.read_json(path, lines=True, convert_dates=['issue_d'])


def load_sample(n=100_000, path='all_loans.jsonl.gz', seed=42):
    """
    Load `n` loans drawn at random, for the tests and the notebooks that inspect results. Always the
    same ones, and in the same order, for a given file and seed. Only these are parsed, as
    parsing every loan is slow. Changing the defaults changes every result in AGENTS.md.
    """
    with gzip.open(path, 'rt') as file:
        lines = file.readlines()
    rows = pd.Series(range(len(lines))).sample(n, random_state=seed)
    return load_loans(StringIO(''.join(lines[row] for row in rows)))


def split_by_issue_date(loans, holdout_start=HOLDOUT_START):
    """Loans to train on, issued before `holdout_start`, and the holdout, issued from then on."""
    holdout = loans.issue_d >= holdout_start
    return loans[~holdout], loans[holdout]


def loan_tensors(loans, device='cpu', n_sims=1):
    """
    Loan terms, and how many months to simulate, as tensors.
    With `n_sims` the whole set of loans is repeated that many times, back to back.
    """
    def column(name):
        return torch.tensor(loans[name].values).repeat(n_sims).to(device)

    tensors = dict(
        installments=column('installment'),
        loan_amnt=column('loan_amnt'),
        int_rate=column('int_rate'),
        num_timesteps=column('n_report_d'),
    )
    # needed by the trained model, but not to simulate one fixed matrix
    if 'term_numeric' in loans:
        tensors['term'] = column('term_numeric')
    if 'issue_d' in loans:
        months = (loans.issue_d.dt.year - FIRST_YEAR) * 12 + loans.issue_d.dt.month - 1
        tensors['issue_month'] = torch.tensor(months.values.astype('int64')).repeat(n_sims).to(device)
    return tensors


def origination_tensor(loans, features, device='cpu', n_sims=1):
    """The named FEATURES of each loan, (n_loans, n_features), repeated as in `loan_tensors`."""
    columns = [torch.tensor(FEATURES[name](loans).values.astype('float32')) for name in features]
    x = torch.stack(columns, 1) if columns else torch.zeros(len(loans), 0)
    return x.repeat(n_sims, 1).to(device)


def observed_outcomes(loans):
    """
    The six outcomes the model is trained on, on the simulator's terms: a last payment
    after the observed months counts in the final one, loans that never paid have a last
    payment month of 0, and status is an index into STATUSES. Late fees count
    only as paid or not, as their size says little more. Interest is the total received.
    """
    status = loans.loan_status.str.removeprefix('Does not meet the credit policy. Status:').map(STATUS_CODES)
    if status.isna().any():
        raise ValueError(f'Unknown loan_status: {loans.loan_status[status.isna()].unique()}')
    never_paid = (loans.total_pre_chargeoff <= 0) & (status != 0)
    return pd.DataFrame({
        'total_pre_chargeoff': loans.total_pre_chargeoff,
        'last_pymnt_amnt': loans.last_pymnt_amnt,
        'last_pymnt_month': loans[['last_pymnt_month', 'n_report_d']].min(axis=1).mask(never_paid, 0),
        'status': status.astype(int),
        'paid_late_fee': loans.total_rec_late_fee > 0.01,  # smaller amounts are rounding
        'interest_paid': loans.total_rec_int,
    })


def outcome_tensors(loans, device='cpu', n_sims=1):
    """`observed_outcomes` as tensors, repeated as in `loan_tensors`."""
    return {name: torch.tensor(values.values).repeat(n_sims).to(device)
            for name, values in observed_outcomes(loans).items()}
