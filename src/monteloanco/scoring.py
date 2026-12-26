"""Reading each loan's transition matrix and reducing it to a single risk score."""
import torch

from .data import loan_tensors, origination_tensor, outcome_tensors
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
def default_probability(loans, known_outcomes=False, months=12, device='cpu'):
    """Probability that each loan is charged off within `months` of being issued, in average times."""
    logits, age_offsets = _logits(loans, known_outcomes, device, months)
    current = current_log_probs(logits, age_offsets).exp()
    return state_distributions(torch.softmax(logits, -1), current, months)[:, -1, CHARGED_OFF]
