import torch
import torch.nn as nn
from pyro.nn import PyroModule


class Template:
    """
    Structural constants and domain-knowledge prior for the 8-state delinquency
    Markov chain.

    States 0-7 encode loan performance buckets (prepaid, current, DPD-30, DPD-60,
    DPD-90, DPD-120, DPD-150+, charged-off).

    MASK
        Boolean (8, 8) tensor encoding structurally forbidden transitions -- e.g. a
        loan cannot jump from current directly to DPD-90 in one period.  Forbidden
        entries are clamped to -inf in logit space, ensuring the Categorical
        likelihood assigns them exactly zero probability regardless of the sampled
        logit perturbations alpha_i.

    DEMO_PROBS / DEMO_LOGITS
        The fixed prior mean for transition probabilities, elicited from domain
        knowledge.  DEMO_LOGITS = log(DEMO_PROBS) after masking, and serves as the
        baseline around which per-loan logit perturbations alpha_i are centred.
        Neither tensor is a learnable parameter -- they are fixed constants that
        anchor the generative model to expert belief.
    """

    MASK = torch.tensor([
        [ False,  True,  True,  True,  True,  True,  True,  True ],
        [ False, False, False,  True,  True,  True,  True,  True ],
        [ False, False, False, False,  True,  True,  True,  True ],
        [ False, False, False, False, False,  True,  True,  True ],
        [ False, False, False, False, False, False,  True,  True ],
        [ False, False, False, False, False, False, False,  True ],
        [ False, False, False, False, False, False, False, False ],
        [  True,  True,  True,  True,  True,  True,  True, False ],
    ])

    DEMO_PROBS = torch.tensor([
        [1.000, 0.000, 0.00, 0.00, 0.00, 0.00, 0.00, 0.0],
        [0.030, 0.960, 0.01, 0.00, 0.00, 0.00, 0.00, 0.0],
        [0.025, 0.325, 0.05, 0.60, 0.00, 0.00, 0.00, 0.0],
        [0.020, 0.340, 0.00, 0.04, 0.60, 0.00, 0.00, 0.0],
        [0.015, 0.355, 0.00, 0.00, 0.03, 0.60, 0.00, 0.0],
        [0.010, 0.370, 0.00, 0.00, 0.00, 0.02, 0.60, 0.0],
        [0.005, 0.385, 0.00, 0.00, 0.00, 0.00, 0.01, 0.6],
        [0.000, 0.000, 0.00, 0.00, 0.00, 0.00, 0.00, 1.0],
    ])

    @staticmethod
    def probs_to_logits(probs: torch.Tensor) -> torch.Tensor:
        """Convert a probability matrix to log-space, then apply the structural mask."""
        logits = torch.log(probs.clamp(min=1e-8))
        return logits.masked_fill(Template.MASK.to(logits.device), float("-inf"))

    @staticmethod
    def apply_mask(logits: torch.Tensor) -> torch.Tensor:
        """Zero out structurally forbidden transitions in logit space (-inf)."""
        return logits.masked_fill(Template.MASK.to(logits.device), float("-inf"))


class EmbeddingDecoderNet(PyroModule):
    """
    Decode a low-dimensional per-loan embedding into an (8, 8) logit-offset matrix.

    A single linear layer maps (batch_size, embedding_size) -> (batch_size, 64),
    which is reshaped to (batch_size, 8, 8).  The output is an *additive offset*
    in logit space: it is added to DEMO_LOGITS inside construct_transition_logits,
    not passed through softmax itself.
    """

    def __init__(self, embedding_size: int):
        super().__init__()
        self.linear = nn.Linear(embedding_size, 64)   # 64 = 8 * 8

    def forward(self, embeddings: torch.Tensor) -> torch.Tensor:
        """
        Parameters
        ----------
        embeddings : (batch_size, embedding_size)

        Returns
        -------
        offsets : (batch_size, 8, 8)  -- additive logit offsets, unmasked.
        """
        return self.linear(embeddings).reshape(-1, 8, 8)


# Fixed prior mean for per-loan transition logits, derived from domain knowledge.
# DEMO_LOGITS is the baseline around which per-loan logit perturbations alpha_i
# are centred.  It is never modified during inference.
Template.DEMO_LOGITS = Template.probs_to_logits(Template.DEMO_PROBS)


def construct_transition_logits(per_loan_logit_offsets: torch.Tensor, device: str):
    """
    Construct per-loan transition logit matrices as:

        theta_i  =  mask( DEMO_LOGITS + alpha_i )

    where DEMO_LOGITS is the fixed (8, 8) domain-knowledge baseline (prior mean
    for transition logits) and alpha_i are the sampled per-loan logit perturbations.
    This is a deterministic operation -- no random variables are introduced here.

    Parameters
    ----------
    per_loan_logit_offsets : (batch_size, 8, 8)
        Per-loan logit perturbations alpha_i sampled from Normal(0, sigma_i).
    device : str
        Torch device string; DEMO_LOGITS is moved here if necessary.

    Returns
    -------
    transition_logits : (batch_size, 8, 8)
        Structurally masked per-loan transition logits theta_i, ready to
        parameterise a Categorical distribution over next delinquency states.
    """
    # DEMO_LOGITS: fixed (8, 8) prior mean for transition logits -- never trained.
    prior_mean_logits = Template.DEMO_LOGITS.to(device)
    return Template.apply_mask(
        prior_mean_logits.unsqueeze(0) + per_loan_logit_offsets
    )   # (batch_size, 8, 8)
