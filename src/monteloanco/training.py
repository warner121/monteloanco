"""Fitting the model, and saving and loading what it learned."""
import warnings

import pyro
import torch
from tqdm.auto import tqdm

from .data import loan_tensors, outcome_tensors
from .model import OutcomeEncoderNet, guide, model
from .transitions import EmbeddingDecoderNet

NETWORKS = {'decoder': EmbeddingDecoderNet, 'encoder': OutcomeEncoderNet}


def train(loans, num_iterations, lr=0.01, batch_size=10_000, embedding_size=3, device='cpu', seed=None, progress=True):
    """
    Fit the model with SVI on random batches of loans, replacing anything in the pyro
    param store. The learning rate falls to a tenth by the end. Returns the loss per
    loan at each step.
    """
    if seed is not None:
        pyro.set_rng_seed(seed)
    pyro.clear_param_store()

    networks = {name: net(embedding_size).to(device) for name, net in NETWORKS.items()}
    optim = pyro.optim.ClippedAdam({'lr': lr, 'lrd': 0.1 ** (1 / num_iterations)})
    svi = pyro.infer.SVI(model=model, guide=guide, optim=optim, loss=pyro.infer.Trace_ELBO())
    inputs, outcomes = loan_tensors(loans, device), outcome_tensors(loans, device)
    n = len(loans)

    losses = []
    with tqdm(total=num_iterations, desc='Steps', disable=not progress) as bar:
        for _ in range(num_iterations):
            rows = torch.randint(n, (batch_size,), device=device) if batch_size < n else slice(None)
            losses.append(svi.step(
                {k: v[rows] for k, v in inputs.items()}, {k: v[rows] for k, v in outcomes.items()},
                n_total=n, embedding_size=embedding_size, **networks) / n)
            bar.set_postfix(loss=f'{losses[-1]:.4g}')
            bar.update(1)
    return losses


def trained_networks():
    """The trained decoder and encoder, and the embedding size, as arguments for the model and guide."""
    params = pyro.get_param_store()
    if 'decoder$$$linear.weight' not in params:
        raise RuntimeError('No trained parameters: call train() or load_params() first')
    weight = params['decoder$$$linear.weight']
    embedding_size = weight.shape[1]
    networks = {}
    for name, net in NETWORKS.items():
        prefix = f'{name}$$$'
        with torch.random.fork_rng(devices=[]):  # initial weights are overwritten, so don't use up random numbers
            networks[name] = net(embedding_size).to(weight.device)
        networks[name].load_state_dict(
            {k.removeprefix(prefix): params[k].detach() for k in params if k.startswith(prefix)})
    return {**networks, 'embedding_size': embedding_size}


def save_params(path='param_store.pt'):
    """Save everything needed to predict and reconstruct: the decoder and encoder."""
    pyro.get_param_store().save(path)


def load_params(path='param_store.pt', device='cpu'):
    """Load trained parameters. The file is unpickled, so only load files you trust."""
    pyro.clear_param_store()
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', FutureWarning)  # torch.load's pickle warning, noted above
        pyro.get_param_store().load(path, map_location=torch.device(device))
    if 'decoder$$$linear.weight' not in pyro.get_param_store():
        pyro.clear_param_store()
        raise ValueError(f'{path} is from an older version of the model: retrain with 03_model.ipynb')
