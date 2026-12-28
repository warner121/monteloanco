"""Fitting the model, and saving and loading what it learned."""
import pickle

import pyro
import torch
from tqdm.auto import tqdm

from .data import DEFAULT_FEATURES, N_QUARTERS, loan_tensors, origination_tensor, outcome_tensors
from .model import OutcomeEncoderNet, ScorecardNet, guide, model, quarters_issued
from .transitions import AgeEffectNet, CalendarNet, EmbeddingDecoderNet, LumpSumNet, VintageNet

# Names of the FEATURES the parameters in the pyro param store were trained on
_trained = {'features': None}


# Share of the learning rate left at the end. At 0.1, training stopped short of the best fit and
# charge-offs on the loans it trained on came out 3-5% lower.
FINAL_LR = 0.005

# Most loans' worth of evidence to weigh against the prior on good and bad times. With millions of
# loans, noise in early quarters with few loans would otherwise make the swings far too large.
MAX_EVIDENCE = 100_000


def build_networks(n_features, embedding_size, device='cpu', n_vintages=N_QUARTERS):
    return {
        'decoder': EmbeddingDecoderNet(embedding_size).to(device),
        'scorecard': ScorecardNet(n_features, embedding_size).to(device),
        'age_effect': AgeEffectNet(embedding_size).to(device),
        'lump_sums': LumpSumNet().to(device),
        'calendar': CalendarNet(N_QUARTERS).to(device),
        'vintages': VintageNet(n_vintages).to(device),
        'encoder': OutcomeEncoderNet(n_features, embedding_size).to(device),
    }


def train(loans, num_iterations, features=DEFAULT_FEATURES, lr=0.03, batch_size=5_000, embedding_size=3,
          device='cpu', seed=None, progress=True):
    """
    Fit the model with SVI on random batches of loans, replacing anything in the pyro
    param store. The learning rate falls to FINAL_LR of `lr` by the end. Returns the loss per
    loan at each step.

    `features` names the origination data the scorecard sees, from data.FEATURES. With
    none, the model learns only the portfolio's average.
    """
    if seed is not None:
        pyro.set_rng_seed(seed)
    pyro.clear_param_store()
    _trained['features'] = tuple(features)

    inputs, outcomes = loan_tensors(loans, device), outcome_tensors(loans, device)
    networks = build_networks(len(features), embedding_size, device, n_vintages=quarters_issued(inputs))
    optim = pyro.optim.ClippedAdam({'lr': lr, 'lrd': FINAL_LR ** (1 / num_iterations)})
    svi = pyro.infer.SVI(model=model, guide=guide, optim=optim, loss=pyro.infer.Trace_ELBO())
    x = origination_tensor(loans, features, device)
    n = len(loans)
    n_total = min(n, MAX_EVIDENCE)

    losses = []
    with tqdm(total=num_iterations, desc='Steps', disable=not progress) as bar:
        for _ in range(num_iterations):
            rows = torch.randint(n, (batch_size,), device=device) if batch_size < n else slice(None)
            losses.append(svi.step(
                {k: v[rows] for k, v in inputs.items()}, x[rows], {k: v[rows] for k, v in outcomes.items()},
                n_total=n_total, **networks) / n_total)
            bar.set_postfix(loss=f'{losses[-1]:.4g}')
            bar.update(1)
    return losses


def trained_features():
    """Names of the origination data the trained model uses."""
    if _trained['features'] is None:
        raise RuntimeError('No trained parameters: call train() or load_params() first')
    return _trained['features']


def trained_networks():
    """The trained decoder, scorecard, age effect, lump sums, calendar, vintages and encoder, as arguments for the model and guide."""
    features, params = trained_features(), pyro.get_param_store()
    weight = params['decoder$$$linear.weight']
    with torch.random.fork_rng(devices=[]):  # initial weights are overwritten, so don't use up random numbers
        networks = build_networks(len(features), weight.shape[1], weight.device, len(params['vintages$$$mean']))
    for name, net in networks.items():
        prefix = f'{name}$$$'
        net.load_state_dict({k.removeprefix(prefix): params[k].detach() for k in params if k.startswith(prefix)})
    return networks


def save_params(path='param_store.pt'):
    """Save everything needed to predict and reconstruct: the networks and which data they use."""
    params = pyro.get_param_store()
    torch.save({'features': list(trained_features()), 'params': {k: params[k].detach().cpu() for k in params}}, path)


def load_params(path='param_store.pt', device='cpu'):
    """Load trained parameters."""
    pyro.clear_param_store()
    _trained['features'] = None
    try:
        saved = torch.load(path, map_location=torch.device(device), weights_only=True)
        features, params = saved['features'], saved['params']
    except (KeyError, pickle.UnpicklingError) as error:
        raise ValueError(f'{path} is from an older version of the model: retrain with 04_train.ipynb') from error
    for name, value in params.items():
        pyro.param(name, value)
    _trained['features'] = tuple(features)
