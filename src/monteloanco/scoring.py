"""Reading each loan's transition matrix and reducing it to a single risk score."""
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score

from .data import loan_tensors, origination_tensor, outcome_tensors, sub_grade_number
from .likelihood import current_log_probs, state_distributions
from .portfolio import CHARGED_OFF
from .training import trained_features, trained_networks
from .transitions import construct_transition_logits


@torch.no_grad()
def loan_embeddings(loans, known_outcomes=False, device='cpu'):
    """
    Each loan's mean embedding, (n_loans, embedding_size): predicted from its origination
    data, or with `known_outcomes`, as moved by what happened, which is not a prediction.
    """
    networks, x = trained_networks(), origination_tensor(loans, trained_features(), device)
    embeddings = networks['scorecard'](x)
    if known_outcomes:
        embeddings = embeddings + networks['encoder'](
            x, **loan_tensors(loans, device), **outcome_tensors(loans, device))[0]
    return embeddings


def _logits(loans, known_outcomes, device, n_months):
    networks = trained_networks()
    embeddings = loan_embeddings(loans, known_outcomes, device)
    logits = construct_transition_logits(networks['decoder'](embeddings))
    return logits, networks['age_effect'](loan_tensors(loans, device)['term'], n_months, embeddings)


@torch.no_grad()
def transition_probs(loans, known_outcomes=False, month=12, device='cpu'):
    """
    Each loan's transition matrix, (n_loans, 7, 7), at its mean embedding from
    `loan_embeddings`, for the move into its given month.
    """
    logits, age_offsets = _logits(loans, known_outcomes, device, month)
    probs = torch.softmax(logits, dim=-1)
    probs[:, 1] = current_log_probs(logits, age_offsets)[:, month].exp()
    return probs


@torch.no_grad()
def up_to_date_chances(loans, n_months, device='cpu'):
    """
    Chances of each next state for an up-to-date loan in months 0 to `n_months`, in average
    times, from origination data alone: (n_loans, n_months + 1, 7).
    """
    return current_log_probs(*_logits(loans, False, device, n_months)).exp()


@torch.no_grad()
def default_probability(loans, known_outcomes=False, months=12, device='cpu'):
    """Probability that each loan is charged off within `months` of being issued, in average times."""
    logits, age_offsets = _logits(loans, known_outcomes, device, months)
    current = current_log_probs(logits, age_offsets).exp()
    recovered_offsets = trained_networks()['recovered'](loan_embeddings(loans, known_outcomes, device))
    recovered = current_log_probs(logits, age_offsets + recovered_offsets.unsqueeze(1)).exp()
    return state_distributions(torch.softmax(logits, -1), current, months, recovered)[:, -1, CHARGED_OFF]


def risk_fifths(score):
    """Which fifth of the loans each is in, by score, from lowest to highest risk."""
    return pd.qcut(score.rank(method='first'), 5, labels=['lowest', 'low', 'middle', 'high', 'highest'])


def compare_rankings(loans, went_bad, score):
    """
    How well `score` ranks the loans that went bad, next to FICO and Lending Club's sub-grade alone:
    the AUC, where 0.5 is chance, and the share going bad in the safest and riskiest fifths.
    """
    scores = {'FICO alone': -loans.fico_range_low, 'this model': score, "Lending Club's sub-grade": sub_grade_number(loans)}
    rows = {}
    for name, values in scores.items():
        rate = went_bad.groupby(risk_fifths(values), observed=True).mean()
        rows[name] = {'AUC': roc_auc_score(went_bad, values), 'bad, safest fifth': rate['lowest'], 'bad, riskiest fifth': rate['highest']}
    return pd.DataFrame(rows).T
