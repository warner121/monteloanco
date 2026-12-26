"""Reading each loan's transition matrix and reducing it to a single risk score."""
import torch

from .data import loan_tensors, outcome_tensors
from .training import trained_networks
from .transitions import construct_transition_logits


@torch.no_grad()
def loan_embeddings(loans, device='cpu'):
    """Each loan's embedding given its known outcomes, at the posterior mean: (n_loans, embedding_size)."""
    return trained_networks()['encoder'](**loan_tensors(loans, device), **outcome_tensors(loans, device))[0]


@torch.no_grad()
def transition_probs(loans, device='cpu'):
    """
    Each loan's transition matrix, (n_loans, 8, 8), given its known outcomes. It
    describes what happened, so is not a prediction made at origination.
    """
    offsets = trained_networks()['decoder'](loan_embeddings(loans, device))
    return torch.softmax(construct_transition_logits(offsets), dim=-1)


def default_probability(probs, months=12):
    """Probability that a loan which is up to date now is charged off within `months`."""
    state = torch.zeros(len(probs), 1, 8, device=probs.device)
    state[:, 0, 1] = 1.
    for _ in range(months):
        state = state @ probs
    return state[:, 0, 7]
