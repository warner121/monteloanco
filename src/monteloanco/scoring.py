"""Reading each loan's transition matrix and reducing it to a single risk score."""
import pyro
import torch

from .training import PARAM_NAME
from .transitions import Template


def transition_probs():
    """Trained transition matrix of every loan, at the posterior mean: (n_loans, 8, 8)."""
    params = pyro.get_param_store()
    logits = params[f'{PARAM_NAME}_global_logits'] + params[f'{PARAM_NAME}_offset_loc_q']
    return torch.softmax(Template.apply_mask(logits.detach().view(-1, 8, 8)), dim=-1)


def global_transition_probs():
    """The transition matrix shared by all loans, before loan-level offsets."""
    logits = pyro.get_param_store()[f'{PARAM_NAME}_global_logits'].detach()
    return torch.softmax(Template.apply_mask(logits.view(8, 8)), dim=-1)


def default_probability(probs, months=12):
    """Probability that a loan which is up to date now is charged off within `months`."""
    state = torch.zeros(len(probs), 1, 8, device=probs.device)
    state[:, 0, 1] = 1.
    for _ in range(months):
        state = state @ probs
    return state[:, 0, 7]
