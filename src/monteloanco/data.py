"""Preparing the Lending Club snapshot and loading the samples derived from it."""
import numpy as np
import pandas as pd
import torch

LOAN_COLUMNS = [
    'id', 'loan_amnt', 'int_rate', 'installment', 'n_report_d', 'total_pre_chargeoff', 'last_pymnt_amnt',
    'last_pymnt_month', 'loan_status', 'issue_d', 'term_numeric', 'grade', 'sub_grade', 'out_prncp',
    'unpaid_principal', 'net_recoveries',
]

def sub_grade_number(loans):
    """Sub-grade from 1 (A1, safest) to 35 (G5)."""
    return 5 * loans.sub_grade.str[0].map('ABCDEFG'.index) + loans.sub_grade.str[1].astype(int)


# What the scorecard may see, each known at origination and scaled to roughly unit size
FEATURES = {
    'int_rate': lambda loans: (loans.int_rate - 13) / 5,
    'term_60': lambda loans: loans.term_numeric == 60,
    'sub_grade': lambda loans: (sub_grade_number(loans) - 11) / 6,
    'log_amount': lambda loans: np.log(loans.loan_amnt / 12_000),
}

# Interest rate is left out: it nearly repeats sub-grade, but Lending Club changed the rate it
# charged each sub-grade, so using it in loans issued since 2016 understates high-risk losses.
DEFAULT_FEATURES = ('sub_grade', 'term_60', 'log_amount')

HOLDOUT_START = '2018-01-01'

FIRST_YEAR = 2007  # issue months and calendar quarters are counted from January of this year
N_QUARTERS = 49    # quarters to the snapshot, 2007 Q1 to 2019 Q1
SNAPSHOT_MONTH = 3 * N_QUARTERS - 1  # March 2019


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

    # months observed: the full term, or up to the snapshot, whichever comes sooner
    df['term_numeric'] = pd.to_numeric(df.term.str.replace('months', ''), errors='coerce')
    issue_month = df.issue_d.dt.to_period('M').astype('int64')
    df['n_report_d'] = df.snapshot_d.dt.to_period('M').astype('int64') - issue_month
    df.n_report_d = df[['term_numeric', 'n_report_d']].min(axis=1)

    # months from issue to the last payment, which can fall after the months observed
    df['last_pymnt_month'] = df.last_pymnt_d.dt.to_period('M').astype('int64') - issue_month

    # Current loans that last paid the month before the snapshot have a payment still to post, not
    # a missed one, so what is known about them ends a month earlier
    not_posted = (df.loan_status == 'Current') & (df.last_pymnt_month == df.n_report_d - 1)
    df.n_report_d -= not_posted.astype(int)

    df['total_pre_chargeoff'] = df.total_pymnt - df.recoveries
    # for charged-off loans, what was lost, and what has been collected since, after fees
    df['unpaid_principal'] = df.loan_amnt - df.total_rec_prncp
    df['net_recoveries'] = df.recoveries - df.collection_recovery_fee
    return df


def load_loans(path='training.jsonl.gz'):
    """Load a loan sample."""
    return pd.read_json(path, lines=True, convert_dates=['issue_d'])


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
    The four outcomes the model is trained on, on the simulator's terms: a last payment
    after the observed months counts in the final one, loans that never paid have a last
    payment month of 0, and status is an index into STATUSES.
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
    })


def outcome_tensors(loans, device='cpu', n_sims=1):
    """`observed_outcomes` as tensors, repeated as in `loan_tensors`."""
    return {name: torch.tensor(values.values).repeat(n_sims).to(device)
            for name, values in observed_outcomes(loans).items()}
