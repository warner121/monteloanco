import pyro
import pyro.distributions as dist
import torch
import torch.nn as nn

from .likelihood import outcome_log_prob
from .portfolio import STATUSES, Portfolio
from .transitions import construct_transition_logits


# -- Model and guide ----------------------------------------------------------
#
# Generative story, for each loan i
# ---------------------------------
# Level 1 -- embedding, the loan's risk profile:
#
#   z_i  ~  Normal(0, 1)                          shape: (embedding_size,)
#
#     Every loan has the same prior for now. The next step is to centre it on f(x_i),
#     where x_i is the loan's origination data, which makes the model a scorecard. The
#     spread of 1 is then what x_i cannot explain, and the decoder sets its scale.
#
# Level 2 -- transition matrix:
#
#   theta_i  =  mask( DEMO_LOGITS + decoder(z_i) )
#
#     The decoder is learned and shared by all loans. Its bias moves the hand-set
#     matrix to the portfolio's average, and its weights are how loans differ.
#
# Level 3 -- monthly states, from h_{i,0} = 1 (up to date):
#
#   h_{i,t}  ~  Categorical( softmax(theta_i[h_{i,t-1}, :]) )    t = 1 ... T_i
#
# Level 4 -- observations, four per loan:
#
#   last_pymnt_month_i     =   last month with a payment in {h_{i,t}}
#   status_i               ~   status of the final state, wrong 1% of the time
#   total_pre_chargeoff_i  ~   Normal( total_i,  sigma_obs_i )
#   last_pymnt_amnt_i      ~   Normal( last_i,   sigma_obs_i )
#
#     total_i and last_i are the payments implied by {h_{i,t}}, and
#     sigma_obs_i = (100 / scaling_factor) * sqrt(T_i) scales noise with history.
#
# Given outcomes (training), Level 3 is summed out exactly in likelihood.py, so no states
# are sampled. Without them (prediction), states are sampled and run through the Portfolio.
#
# The guide is q(z_i | outcomes_i): one network, shared by all loans, that reads a loan's
# outcomes. A loan with little history says little about z_i, so stays near the prior.
#
# Running the model alone predicts loans whose outcomes are not known. Running it with the
# guide describes loans whose outcomes are, so it must never be scored as a prediction.


def observation_std(num_timesteps, scaling_factor=1):
    """Noise assumed around both observed amounts, in dollars / scaling_factor."""
    return (100. / scaling_factor) * torch.sqrt(num_timesteps.float())


class OutcomeEncoderNet(nn.Module):
    """The guide's network: a loan's terms and outcomes to the mean and spread of its embedding."""

    N_FEATURES = len(STATUSES) + 9

    def __init__(self, embedding_size: int, hidden_size: int = 64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(self.N_FEATURES, hidden_size), nn.SiLU(),
            nn.Linear(hidden_size, hidden_size), nn.SiLU(),
            nn.Linear(hidden_size, 2 * embedding_size),
        )

    @staticmethod
    def features(loan_amnt, installments, int_rate, num_timesteps,
                 total_pre_chargeoff, last_pymnt_amnt, last_pymnt_month, status):
        """Everything the likelihood uses, as ratios of roughly unit size."""
        months, last_month = num_timesteps.float(), last_pymnt_month.float()
        return torch.cat([
            nn.functional.one_hot(status, len(STATUSES)).float(),
            torch.stack([
                months / 60,
                last_month / 60,
                (months - last_month).clamp(max=8) / 8,
                (last_month == 0).float(),
                total_pre_chargeoff / loan_amnt,
                total_pre_chargeoff / (installments * last_month.clamp(min=1)) - 1,
                torch.log1p(last_pymnt_amnt.clamp(min=0) / installments),
                int_rate / 30,
                36 * installments / loan_amnt - 1,
            ], 1).float().clamp(-5, 5),
        ], 1)

    def forward(self, **loans_and_outcomes):
        mean, raw_std = self.net(self.features(**loans_and_outcomes)).chunk(2, dim=1)
        return mean, nn.functional.softplus(raw_std + 0.5) + 1e-3


def model(loans, outcomes=None, *, decoder, encoder=None, embedding_size=3, n_total=None,
          scaling_factor=1_000_000):
    """
    Generative model for a batch of loans, as set out above. `loans` and `outcomes` are
    from `loan_tensors` and `outcome_tensors`. With outcomes, for training, it returns
    nothing. Without, it simulates and returns the Portfolio.

    `n_total` is the number of loans the batch was drawn from, to scale the loss.
    """
    num_timesteps = loans['num_timesteps']
    batch_size, device = len(num_timesteps), num_timesteps.device
    pyro.module('decoder', decoder)

    with pyro.plate('loans', n_total or batch_size, subsample=torch.arange(batch_size, device=device), dim=-1):
        embeddings = pyro.sample(
            'z', dist.Normal(torch.zeros(batch_size, embedding_size, device=device), 1.).to_event(1))
        logits = construct_transition_logits(decoder(embeddings))

        if outcomes is not None:
            pyro.factor('outcomes', outcome_log_prob(logits, **scaled(loans, outcomes, scaling_factor)))
            return None

        portfolio = Portfolio(**loans, device=device, scaling_factor=scaling_factor)
        loan = torch.arange(batch_size, device=device)
        for t in range(1, portfolio.max_timesteps + 1):
            portfolio.step(pyro.sample(
                f'h_{t}', dist.Categorical(logits=logits[loan, portfolio.current_hidden_states])))
    return portfolio


def guide(loans, outcomes, *, encoder, decoder=None, embedding_size=3, n_total=None, scaling_factor=1_000_000):
    """Approximate posterior of each loan's embedding given its outcomes. Returns a sample of it."""
    batch_size, device = len(loans['num_timesteps']), loans['num_timesteps'].device
    pyro.module('encoder', encoder)
    mean, std = encoder(**loans, **outcomes)
    with pyro.plate('loans', n_total or batch_size, subsample=torch.arange(batch_size, device=device), dim=-1):
        return pyro.sample('z', dist.Normal(mean, std).to_event(1))


def scaled(loans, outcomes, scaling_factor=1_000_000):
    """The likelihood's arguments, with amounts in dollars / scaling_factor."""
    amounts = {'loan_amnt', 'installments', 'total_pre_chargeoff', 'last_pymnt_amnt'}
    return {
        **{k: v / scaling_factor if k in amounts else v for k, v in {**loans, **outcomes}.items()},
        'amount_std': observation_std(loans['num_timesteps'], scaling_factor),
    }
