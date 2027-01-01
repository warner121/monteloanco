"""
Fitting the model, and saving and loading what it learned.

`python -m monteloanco.training NAME` trains one set of weights, so several can run at once. NAME is
scoring, forecast, or the number of an ensemble model. Weights already saved are skipped.
"""
import pickle
import sys
from pathlib import Path

import pyro
import torch
from tqdm.auto import tqdm

from .data import DEFAULT_FEATURES, FORECAST_FEATURES, N_QUARTERS, load_loans, loan_tensors, origination_tensor, outcome_tensors, split_by_issue_date
from .model import OutcomeEncoderNet, ScorecardNet, guide, model, quarters_issued
from .transitions import AgeEffectNet, ArrearsSignsNet, CalendarNet, EmbeddingDecoderNet, LumpSumNet, RecoveredNet, VintageNet

# Names of the FEATURES the parameters in the pyro param store were trained on
_trained = {'features': None}


# Share of the learning rate left at the end. At 0.1, training stopped short of the best fit and
# charge-offs on the loans it trained on came out 3-5% lower.
FINAL_LR = 0.005

# Most loans' worth of evidence to weigh against the prior on good and bad times. With millions of
# loans, noise in early quarters with few loans would otherwise make the swings far too large.
MAX_EVIDENCE = 100_000

# Settings of each model in the forecast ensemble. Most differ only in the loans they see and their
# random start. The rest vary settings that are a matter of judgement: MAX_EVIDENCE matters most.
ENSEMBLE = [{'seed': seed} for seed in range(1, 9)] + [
    {'seed': 11, 'embedding_size': 3}, {'seed': 12, 'embedding_size': 12},
    {'seed': 13, 'max_evidence': 30_000}, {'seed': 14, 'max_evidence': 300_000}]
ENSEMBLE_FOLDER = 'forecast_ensemble'


def build_networks(n_features, embedding_size, device='cpu', n_vintages=N_QUARTERS):
    return {
        'decoder': EmbeddingDecoderNet(embedding_size).to(device),
        'scorecard': ScorecardNet(n_features, embedding_size).to(device),
        'age_effect': AgeEffectNet(embedding_size).to(device),
        'lump_sums': LumpSumNet().to(device),
        'calendar': CalendarNet(N_QUARTERS).to(device),
        'vintages': VintageNet(n_vintages).to(device),
        'encoder': OutcomeEncoderNet(n_features, embedding_size).to(device),
        'arrears_signs': ArrearsSignsNet().to(device),
        'recovered': RecoveredNet(embedding_size).to(device),
    }


def train(loans, num_iterations, features=DEFAULT_FEATURES, lr=0.03, batch_size=5_000, embedding_size=6,
          device='cpu', seed=None, progress=True, max_evidence=MAX_EVIDENCE):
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
    n_total = min(n, max_evidence)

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


def train_ensemble(loans, folder=ENSEMBLE_FOLDER, num_iterations=2_000, only=None, **kwargs):
    """
    Train a forecast model for each entry in ENSEMBLE and save them in `folder`, skipping any already
    there. Each sees as many loans as given, drawn at random with replacement, from its own random
    start. How much they disagree shows how far a forecast depends on the loans that happened to
    be seen, on chance in training, and on settings that are a matter of judgement.
    `only` trains a single one, by its number from 1.
    """
    Path(folder).mkdir(exist_ok=True)
    for number, settings in enumerate(ENSEMBLE, start=1):
        path = Path(folder) / f'{number:02}.pt'
        if only in (None, number) and not path.exists():
            resampled = loans.sample(len(loans), replace=True, random_state=settings['seed']).reset_index(drop=True)
            train(resampled, num_iterations, features=FORECAST_FEATURES, **settings, **kwargs)
            save_params(path)


def ensemble_paths(folder=ENSEMBLE_FOLDER):
    """The saved weights of every model in the ensemble."""
    paths = sorted(Path(folder).glob('*.pt'))
    if len(paths) != len(ENSEMBLE):
        raise FileNotFoundError(f'{folder} holds {len(paths)} of {len(ENSEMBLE)} models: run train_ensemble in 04_train.ipynb')
    return paths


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
        params['recovered$$$linear.weight']  # missing from older weights
    except (KeyError, pickle.UnpicklingError) as error:
        raise ValueError(f'{path} is from an older version of the model: retrain with 04_train.ipynb') from error
    for name, value in params.items():
        pyro.param(name, value)
    _trained['features'] = tuple(features)


if __name__ == '__main__':
    name = sys.argv[1]
    if name not in ('scoring', 'forecast', *map(str, range(1, len(ENSEMBLE) + 1))):
        sys.exit(f'Unknown weights: {name}')
    torch.set_num_threads(4)
    if name.isdigit():
        train_ensemble(load_loans(), only=int(name))
    else:
        path, features = {'scoring': ('param_store.pt', DEFAULT_FEATURES), 'forecast': ('forecast_params.pt', FORECAST_FEATURES)}[name]
        if Path(path).exists():
            sys.exit(f'{path} already exists: move it away to train it again')
        loans = load_loans()
        # the scoring weights are tested on later loans, so must never see them
        train(split_by_issue_date(loans)[0] if name == 'scoring' else loans, 2_000, features=features, seed=0)
        save_params(path)
