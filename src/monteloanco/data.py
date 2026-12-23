"""Preparing the Lending Club snapshot and loading the samples derived from it."""
import numpy as np
import pandas as pd
import torch

LOAN_COLUMNS = [
    'id', 'loan_amnt', 'int_rate', 'installment', 'n_report_d', 'total_pre_chargeoff', 'last_pymnt_amnt'
]


def prepare_snapshot(df):
    """
    Clean the raw Lending Club snapshot and derive the number of months observed
    and the total paid before charge-off for each loan.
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
    df['n_report_d'] = (
        df['snapshot_d'].dt.to_period('M').astype('int64') - df['issue_d'].dt.to_period('M').astype('int64')
    )
    df.n_report_d = df[['term_numeric', 'n_report_d']].min(axis=1)

    df['total_pre_chargeoff'] = df.total_pymnt - df.recoveries
    return df


def basic_pymnt_attr(issue_d, n_report_d, last_pymnt_d, total_pre_chargeoff, last_pymnt_amnt, **kwargs):
    """
    Interpolate a monthly payment series from the issue date, total paid, and the
    date and value of the last payment. These are not observed monthly payments.
    """
    # enumerate a sequence of report dates from issue to snapshot date
    report_d = pd.date_range(start=issue_d, periods=n_report_d+1, freq='MS', inclusive='right')
    n_pymnt = (report_d < last_pymnt_d).sum()

    # spread the total pymnt made over the vector of months paid
    with np.errstate(divide='ignore', invalid='ignore'):
        pymnt = np.float32(total_pre_chargeoff - last_pymnt_amnt) / n_pymnt
    pymnt = np.full(n_report_d, pymnt)
    pymnt[report_d >= last_pymnt_d] = 0

    # backload the surplus onto the last payment (will be 0 for charged off) and return
    pymnt[report_d == last_pymnt_d] = last_pymnt_amnt
    return pd.Series({
        'report_d': report_d,
        'pymnt': pymnt
    })


def load_loans(path='training.jsonl.gz'):
    """
    Load a loan sample. The row number identifies each loan's trained parameters.
    """
    df = pd.read_json(path, lines=True)
    pd.testing.assert_index_equal(df.index, pd.RangeIndex(0, len(df)))
    return df


def loan_tensors(loans, device='cpu', n_sims=1):
    """
    Convert loans to the keyword arguments shared by the model and guide. With
    `n_sims` the whole set of loans is repeated that many times, back to back.
    """
    def column(name):
        return torch.tensor(loans[name].values).repeat(n_sims).to(device)

    return dict(
        batch_idx=torch.tensor(loans.index.values).repeat(n_sims).to(device),
        installments=column('installment'),
        loan_amnt=column('loan_amnt'),
        int_rate=column('int_rate'),
        num_timesteps=column('n_report_d'),
        device=device,
    )


def outcome_tensors(loans, device='cpu'):
    """The two observed outcomes per loan that the model is trained on."""
    return {
        name: torch.tensor(loans[name].values).to(device)
        for name in ('total_pre_chargeoff', 'last_pymnt_amnt')
    }
