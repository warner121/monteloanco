"""Reading each loan's transition matrix and reducing it to a single risk score."""
import torch

from .training import loan_embeddings, trained_decoder
from .transitions import construct_transition_logits


@torch.no_grad()
def transition_probs():
    """Trained transition matrix of every loan, at the posterior mean: (n_loans, 8, 8)."""
    embeddings = loan_embeddings()
    logits = construct_transition_logits(trained_decoder()(embeddings), embeddings.device)
    return torch.softmax(logits, dim=-1)


def default_probability(probs, months=12):
    """Probability that a loan which is up to date now is charged off within `months`."""
    state = torch.zeros(len(probs), 1, 8, device=probs.device)
    state[:, 0, 1] = 1.
    for _ in range(months):
        state = state @ probs
    return state[:, 0, 7]
