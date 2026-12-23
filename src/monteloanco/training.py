"""Fitting the model, and saving and loading what it learned."""
import warnings

import pyro
import torch
from tqdm.auto import tqdm

from .data import loan_tensors, outcome_tensors
from .model import PRIOR_WEIGHT, guide, model
from .transitions import EmbeddingDecoderNet

BATCH_ID = 0  # all loans are trained as one batch, and this prefixes their parameter names
EMBEDDINGS = f'{BATCH_ID}_alpha_loc'
DECODER = 'transition_net'


def train(loans, num_iterations, lr=0.001, embedding_size=3, device='cpu', seed=None, progress=True,
          prior_weight=PRIOR_WEIGHT):
    """
    Fit the model to all loans at once with SVI, replacing anything in the pyro
    param store. Returns the loss at each step.
    """
    if seed is not None:
        pyro.set_rng_seed(seed)
    pyro.clear_param_store()

    transition_net = EmbeddingDecoderNet(embedding_size).to(device)
    svi = pyro.infer.SVI(
        model=model, guide=guide, optim=pyro.optim.Adam({'lr': lr}), loss=pyro.infer.Trace_ELBO()
    )
    batch = {**loan_tensors(loans, device), **outcome_tensors(loans, device)}

    losses = []
    with tqdm(total=num_iterations, desc='Epochs', disable=not progress) as bar:
        for _ in range(num_iterations):
            losses.append(svi.step(
                batch_id=BATCH_ID, embedding_size=embedding_size, transition_net=transition_net,
                prior_weight=prior_weight, **batch))
            bar.set_postfix(loss=f'{losses[-1]:.4g}')
            bar.update(1)
    return losses


def loan_embeddings():
    """The trained low-dimensional score of every loan: (n_loans, embedding_size)."""
    params = pyro.get_param_store()
    if EMBEDDINGS not in params:
        raise RuntimeError('No trained parameters: call train() or load_params() first')
    return params[EMBEDDINGS].detach()


def trained_decoder():
    """The trained network that turns loan embeddings into transition logit offsets."""
    embeddings, prefix = loan_embeddings(), f'{DECODER}$$$'
    params = pyro.get_param_store()
    with torch.random.fork_rng(devices=[]):  # initial weights are overwritten, so don't use up random numbers
        decoder = EmbeddingDecoderNet(embeddings.shape[1]).to(embeddings.device)
    decoder.load_state_dict({k.removeprefix(prefix): params[k].detach() for k in params if k.startswith(prefix)})
    return decoder


def save_params(path='param_store.pt'):
    """Save everything needed to simulate: loan embeddings and decoder."""
    pyro.get_param_store().save(path)


def load_params(path='param_store.pt', device='cpu'):
    """Load trained parameters. The file is unpickled, so only load files you trust."""
    pyro.clear_param_store()
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', FutureWarning)  # torch.load's pickle warning, noted above
        pyro.get_param_store().load(path, map_location=torch.device(device))
    if EMBEDDINGS not in pyro.get_param_store():
        pyro.clear_param_store()
        raise ValueError(f'{path} is from an older version of the model: retrain with 03_model.ipynb')
