"""Fitting the model, and saving and loading what it learned."""
import warnings

import pyro
import torch
from tqdm.auto import tqdm

from .data import loan_tensors, outcome_tensors
from .model import guide, model
from .transitions import LearnedTransition, Template

PARAM_NAME = 'tmat_logits'


def train(loans, num_iterations, lr=0.001, offset_scale=1.0, device='cpu', seed=None, progress=True):
    """
    Fit the model to all loans at once with SVI, replacing anything in the pyro
    param store. Returns the loss at each step.
    """
    if seed is not None:
        pyro.set_rng_seed(seed)
    pyro.clear_param_store()

    provider = LearnedTransition(
        name=PARAM_NAME,
        init_logits=Template.DEMO_LOGITS,
        trainable=True,
        offset_scale=offset_scale,
        total_size=len(loans),
    )
    svi = pyro.infer.SVI(
        model=model, guide=guide, optim=pyro.optim.Adam({'lr': lr}), loss=pyro.infer.Trace_ELBO()
    )
    batch = {**loan_tensors(loans, device), **outcome_tensors(loans, device)}

    losses = []
    with tqdm(total=num_iterations, desc='Epochs', disable=not progress) as bar:
        for _ in range(num_iterations):
            losses.append(svi.step(batch_id=0, tmat_provider=provider, **batch))
            bar.set_postfix(loss=f'{losses[-1]:.4g}')
            bar.update(1)
    return losses


def save_params(path='param_store.pt'):
    pyro.get_param_store().save(path)


def load_params(path='param_store.pt', device='cpu'):
    """Load trained parameters. The file is unpickled, so only load files you trust."""
    pyro.clear_param_store()
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', FutureWarning)  # torch.load's pickle warning, noted above
        pyro.get_param_store().load(path, map_location=torch.device(device))
