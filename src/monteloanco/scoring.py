"""Reading each loan's transition matrix and reducing it to a single risk score."""
import torch

from .data import loan_tensors, origination_tensor, outcome_tensors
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


@torch.no_grad()
def transition_probs(loans, known_outcomes=False, device='cpu'):
    """Each loan's transition matrix, (n_loans, 8, 8), at its mean embedding from `loan_embeddings`."""
    offsets = trained_networks()['decoder'](loan_embeddings(loans, known_outcomes, device))
    return torch.softmax(construct_transition_logits(offsets), dim=-1)


def default_probability(probs, months=12):
    """Probability that a loan which is up to date now is charged off within `months`."""
    state = torch.zeros(len(probs), 1, 8, device=probs.device)
    state[:, 0, 1] = 1.
    for _ in range(months):
        state = state @ probs
    return state[:, 0, 7]
