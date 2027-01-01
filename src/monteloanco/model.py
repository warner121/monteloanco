import pyro
import pyro.distributions as dist
import torch
import torch.nn as nn

from .data import SNAPSHOT_MONTH
from .likelihood import interest_days, outcome_log_prob
from .portfolio import CHARGED_OFF, MIN_LUMP_SHARE, STATUSES, Portfolio
from .transitions import construct_transition_logits


# -- Model and guide ----------------------------------------------------------
#
# Generative story, for each loan i
# ---------------------------------
# Level 1 -- embedding, the loan's risk profile:
#
#   z_i  ~  Normal( f(x_i), 1 )                   shape: (embedding_size,)
#
#     x_i is the loan's origination data and f, a small network, is the scorecard. The
#     spread of 1 is what x_i cannot explain, and the decoder sets its scale. With no
#     origination data f is 0, so every loan has the same prior.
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
#   h_{i,t}  ~  Categorical( softmax(theta_i[h_{i,t-1}, :] + age_{i,t}) )    t = 1 ... T_i
#
#     age_{i,t} is an average curve shared by all loans, shifted by z_i, plus a shared offset
#     for the calendar quarter, and one for the quarter of issue, that each follow an AR(1)
#     process. It applies only to loans that are up to date, and
#     changes their chances of paying off and of falling into arrears with loan age.
#
#     Loans that are up to date but have been behind are an eighth state, with their own
#     chance of falling into arrears: an average offset learned for all loans, shifted by z_i.
#
# Level 4 -- lump sums, at most one per loan, paid only if up to date that month:
#
#   month_i  ~  Geometric(rate),   share of balance_i  ~  Beta, scaled to 2%-100%
#
#     Normal installments then carry on, but the loan is more likely to pay off in any
#     month after, so many payoffs come in two steps.
#
# Level 5 -- observations, six per loan:
#
#   last_pymnt_month_i     =   last month with a payment in {h_{i,t}}
#   status_i               ~   status of the final state, wrong 1% of the time
#   total_pre_chargeoff_i  ~   Normal( total_i,  sigma_obs_i )
#   last_pymnt_amnt_i      ~   Normal( last_i,   sigma_obs_i )
#   paid_late_fee_i        ~   whether any payment made while behind included a late fee, with
#                              a chance set by how far behind and by the period
#   interest_paid_i        ~   interest implied by {h_{i,t}}, more for each month behind, plus
#                              a difference of a few days, as payments aren't made on month ends
#
#     total_i and last_i are the payments implied by {h_{i,t}} and the lump sum, and
#     sigma_obs_i = (100 / scaling_factor) * sqrt(T_i) scales noise with history.
#
# Given outcomes (training), Levels 3 and 4 are summed out in likelihood.py, so no
# states are sampled. Without them (prediction), states are sampled and run through the Portfolio.
#
# The guide is q(z_i | x_i, outcomes_i): one network, shared by all loans, that reads a
# loan's outcomes and moves its embedding away from f(x_i). A loan with little history says little about z_i, so stays near the prior.
#
# Running the model alone predicts loans whose outcomes are not known. Running it with the
# guide describes loans whose outcomes are, so it must never be scored as a prediction.


OBSERVATION_STD = 100.  # dollars, for a loan observed for one month


def observation_std(num_timesteps, scaling_factor=1):
    """Noise assumed around both observed amounts, in dollars / scaling_factor."""
    return (OBSERVATION_STD / scaling_factor) * torch.sqrt(num_timesteps.float())


class ScorecardNet(nn.Module):
    """f: a loan's origination data to the prior mean of its embedding, or 0 if there is no data."""

    def __init__(self, n_features: int, embedding_size: int, hidden_size: int = 32):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_features, hidden_size), nn.SiLU(),
            nn.Linear(hidden_size, embedding_size),
        ) if n_features else None
        self.embedding_size = embedding_size

    def forward(self, x):
        return self.net(x) if self.net else x.new_zeros(len(x), self.embedding_size)


class OutcomeEncoderNet(nn.Module):
    """
    The guide's network: a loan's origination data, terms and outcomes to the shift of its
    embedding from the prior mean, and its spread.
    """

    N_FEATURES = len(STATUSES) + 14

    def __init__(self, n_features: int, embedding_size: int, hidden_size: int = 64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(self.N_FEATURES + n_features, hidden_size), nn.SiLU(),
            nn.Linear(hidden_size, hidden_size), nn.SiLU(),
            nn.Linear(hidden_size, 2 * embedding_size),
        )

    @staticmethod
    def outcome_features(loan_amnt, installments, int_rate, num_timesteps, term,
                 total_pre_chargeoff, last_pymnt_amnt, last_pymnt_month, status, paid_late_fee, interest_paid, issue_month=None):
        """Everything the likelihood uses, as ratios of roughly unit size."""
        months, last_month = num_timesteps.float(), last_pymnt_month.float()
        days, _ = interest_days(interest_paid, loan_amnt, installments, int_rate, last_pymnt_month)
        return torch.cat([
            nn.functional.one_hot(status, len(STATUSES)).float(),
            torch.stack([
                months / 60,
                last_month / 60,
                last_month / term,
                (months - last_month).clamp(max=8) / 8,
                (last_month == 0).float(),
                total_pre_chargeoff / loan_amnt,
                total_pre_chargeoff / (installments * last_month.clamp(min=1)) - 1,
                torch.log1p(last_pymnt_amnt.clamp(min=0) / installments),
                int_rate / 30,
                36 * installments / loan_amnt - 1,
                paid_late_fee.float(),
                days / 5,
                days / 50,
                # paid exactly on time: see ArrearsSignsNet
                ((days.unsqueeze(1) - days.new_tensor([-5., -4., -2.])).abs().amin(1) < 0.1).float(),
            ], 1).float().clamp(-5, 5),
        ], 1)

    def forward(self, x, **loans_and_outcomes):
        features = self.outcome_features(**loans_and_outcomes)
        shift, raw_std = self.net(torch.cat([x, features], 1)).chunk(2, dim=1)
        return shift, nn.functional.softplus(raw_std + 0.5) + 1e-3


def lump_sum_share(lump_sums):
    return dist.Beta(*lump_sums.log_shape.exp())


def monthly_offsets(age_effect, calendar, snapshot_effect, loans, n_months, embeddings, vintages):
    """
    Offsets to row 1 of each loan's matrix in months 0 to `n_months`, (n_loans, n_months + 1, 7),
    from its age and embedding and the calendar quarter, plus `snapshot_effect`: on payoffs in the
    month of the snapshot, and on arrears in its quarter.
    `calendar` is (n_paths, n_quarters, 2) and `vintages`, by quarter of issue, is
    (n_paths, n_quarters, 1). The loans are the same set repeated once for each path.
    """
    offsets = age_effect(loans['term'], n_months, embeddings)
    n, device = len(offsets), offsets.device
    path = torch.arange(n, device=device) // (n // len(calendar))
    month = loans['issue_month'].unsqueeze(1) + torch.arange(n_months + 1, device=device)
    years_past_first = torch.arange(n_months + 1, device=device) / 12 - 1
    shared = torch.zeros_like(offsets)
    shared[:, :, age_effect.COLUMNS] = calendar[path.unsqueeze(1), (month // 3).clamp(max=calendar.shape[1] - 1)] \
        + torch.stack([
            (month == SNAPSHOT_MONTH) * snapshot_effect[0],
            ((month <= SNAPSHOT_MONTH) & (month > SNAPSHOT_MONTH - 3)) * (snapshot_effect[1] + snapshot_effect[2] * years_past_first)], 2)
    shared[:, :, 2] = shared[:, :, 2] + vintages[path, loans['issue_month'] // 3]
    return offsets + shared


def quarters_needed(loans, start=None):
    """Number of calendar quarters, from the first, that simulating these loans runs through."""
    months = loans['issue_month'] + loans['num_timesteps'] + (0 if start is None else start['months'])
    return int(months.max()) // 3 + 1


def quarters_issued(loans):
    """Number of calendar quarters, from the first, in which these loans were issued."""
    return int(loans['issue_month'].max()) // 3 + 1


def model(loans, x, outcomes=None, *, decoder, scorecard, age_effect, lump_sums, calendar, vintages, arrears_signs, recovered, encoder=None, n_total=None,
          scaling_factor=1_000_000, start=None, n_sims=1, recession=None):
    """
    Generative model for a batch of loans, as set out above. `loans`, `x` and
    `outcomes` are from `loan_tensors`, `origination_tensor` and `outcome_tensors`. With outcomes, for training, it returns
    nothing. Without, it simulates and returns the Portfolio.

    `n_sims` is how many times the loans are repeated: each repeat shares one draw of good and
    bad times.

    `start` simulates loans on from part-way through: a dict of tensors with each loan's
    `months` since issue, `states`, `balances` in dollars, and optionally whether it has
    already `paid_lump`, a lump sum, and whether it has `been_behind`.

    `recession` adds one after the snapshot, as in `CalendarNet.sample_paths`.

    `n_total` is the number of loans the batch was drawn from, to scale the loss.
    """
    num_timesteps = loans['num_timesteps']
    batch_size, device = len(num_timesteps), num_timesteps.device
    pyro.module('decoder', decoder)
    pyro.module('age_effect', age_effect)
    pyro.module('lump_sums', lump_sums)
    pyro.module('arrears_signs', arrears_signs)
    pyro.module('recovered', recovered)
    months = torch.zeros_like(num_timesteps) if start is None else start['months']
    if outcomes is not None:
        pyro.module('calendar', calendar)
        path = pyro.sample('calendar_path', dist.MultivariateNormal(
            torch.zeros(2, len(calendar.mean), device=device), calendar.covariance()).to_event(1)).T.unsqueeze(0)
        pyro.module('vintages', vintages)
        vintage_path = pyro.sample('vintage_path', dist.MultivariateNormal(
            torch.zeros(1, len(vintages.mean), device=device), vintages.covariance()).to_event(1)).T.unsqueeze(0)
    else:
        path = calendar.sample_paths(n_sims, quarters_needed(loans, start), recession)
        vintage_path = vintages.sample_paths(n_sims, quarters_issued(loans))
    if scorecard.net:
        pyro.module('scorecard', scorecard)

    with pyro.plate('loans', n_total or batch_size, subsample=torch.arange(batch_size, device=device), dim=-1):
        embeddings = pyro.sample('z', dist.Normal(scorecard(x), 1.).to_event(1))
        logits = construct_transition_logits(decoder(embeddings))
        age_offsets = monthly_offsets(
            age_effect, path, calendar.snapshot_effect, loans, int((months + num_timesteps).max()), embeddings, vintage_path)

        recovered_offsets = recovered(embeddings)

        if outcomes is not None:
            pyro.factor('outcomes', outcome_log_prob(
                logits, age_offsets, lump_sums, arrears_signs, recovered_offsets, **scaled(loans, outcomes, scaling_factor)))
            return None

        lump_month = 1 + pyro.sample('lump_month', dist.Geometric(logits=lump_sums.logit_rate))
        unit = pyro.sample('lump_share', lump_sum_share(lump_sums))
        portfolio = Portfolio(**loans, device=device, scaling_factor=scaling_factor, start=start,
                              lump_sums=(lump_month, MIN_LUMP_SHARE + (1 - MIN_LUMP_SHARE) * unit),
                              fee_chance=arrears_signs.fee_chance)
        loan = torch.arange(batch_size, device=device)
        been_behind = torch.zeros(batch_size, dtype=torch.bool, device=device) if start is None or 'been_behind' not in start else start['been_behind']
        for t in range(1, portfolio.max_timesteps + 1):
            states = portfolio.current_hidden_states
            next_logits = logits[loan, states] + (states == 1).unsqueeze(1) * age_offsets[
                loan, (months + t).clamp(max=age_offsets.shape[1] - 1)]
            been_behind = been_behind | (states >= 2)
            next_logits = next_logits + ((states == 1) & been_behind).unsqueeze(1) * recovered_offsets
            has_paid_lump = (portfolio.clear_below < 0.5) & (states == 1)
            next_logits[:, 0] = next_logits[:, 0] + has_paid_lump * lump_sums.payoff_boost
            portfolio.step(pyro.sample(f'h_{t}', dist.Categorical(logits=next_logits)))
    return portfolio


def guide(loans, x, outcomes, *, encoder, scorecard, decoder=None, age_effect=None, lump_sums=None, arrears_signs=None, recovered=None, calendar=None, vintages=None, n_total=None, scaling_factor=1_000_000):
    """Approximate posterior of each loan's embedding given its data and outcomes. Returns a sample of it."""
    batch_size, device = len(loans['num_timesteps']), loans['num_timesteps'].device
    pyro.module('encoder', encoder)
    if scorecard.net:
        pyro.module('scorecard', scorecard)
    if calendar is not None:
        pyro.module('calendar', calendar)
        pyro.sample('calendar_path', dist.Normal(calendar.mean.T, calendar.log_spread.exp().T).to_event(2))
    if vintages is not None:
        pyro.module('vintages', vintages)
        pyro.sample('vintage_path', dist.Normal(vintages.mean.T, vintages.log_spread.exp().T).to_event(2))
    shift, std = encoder(x, **loans, **outcomes)
    with pyro.plate('loans', n_total or batch_size, subsample=torch.arange(batch_size, device=device), dim=-1):
        return pyro.sample('z', dist.Normal(scorecard(x) + shift, std).to_event(1))


def scaled(loans, outcomes, scaling_factor=1_000_000):
    """The likelihood's arguments, with amounts in dollars / scaling_factor."""
    amounts = {'loan_amnt', 'installments', 'total_pre_chargeoff', 'last_pymnt_amnt', 'interest_paid'}
    return {
        **{k: v / scaling_factor if k in amounts else v for k, v in {**loans, **outcomes}.items()},
        'amount_std': observation_std(loans['num_timesteps'], scaling_factor),
    }
