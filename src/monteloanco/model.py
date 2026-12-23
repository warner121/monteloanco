import torch
import pyro
import pyro.distributions as dist

from .likelihood import outcome_log_prob
from .portfolio import Portfolio
from .transitions import construct_transition_logits


# -- Model and guide ----------------------------------------------------------
#
# Generative hierarchy
# --------------------
# Level 0 -- global latent (shared across all loans, sampled outside the plate):
#
#   sigma_base  ~  LogNormal(-1, 0.5)
#
#     The global prior scale for per-loan logit perturbations alpha_i.  Sampled
#     rather than point-estimated, so posterior uncertainty about the overall
#     magnitude of deviation from the domain-knowledge baseline DEMO_LOGITS is
#     propagated through inference.
#
# Level 1 -- per-loan prior std (deterministic function of observed history T_i,
#            computed outside the plate):
#
#   sigma_i  =  sigma_base * sqrt( T_i / (T_i + T0) )
#
#     History-adjusted prior std for loan i.  T_i = num_timesteps[i] is the
#     number of observed periods; T0 = 12 months is a fixed hyperparameter.
#     Loans with short histories (T_i << T0) have sigma_i ~ 0, shrinking alpha_i
#     tightly toward DEMO_LOGITS.  Loans with rich histories (T_i >> T0) have
#     sigma_i ~ sigma_base, allowing full deviation from the baseline.
#
# Level 2 -- per-loan logit perturbations (latent, sampled inside the plate):
#
#   alpha_i  ~  Normal(0, sigma_i)    shape: (8, 8), declared via .to_event(2)
#   theta_i   =  mask( DEMO_LOGITS + alpha_i )
#
#     alpha_i is the per-loan logit perturbation matrix -- the sole stochastic
#     offset from the fixed domain-knowledge baseline DEMO_LOGITS.  theta_i are
#     the resulting per-loan transition logits, structurally masked.
#
# Level 3 -- latent delinquency-state sequence:
#
#   h_{i,t}  ~  Categorical( softmax(theta_i[h_{i,t-1}, :]) )    t = 1 ... T_i
#
#     The hidden Markov chain.  State evolution is Markovian and conditionally
#     independent across loans given their respective theta_i.  Payments are
#     deterministic conditional on {h_{i,t}}.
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
# Given outcomes (training), Level 3 is summed out exactly in likelihood.py and
# enters as one factor per loan, so no states are sampled.  Without outcomes
# (simulation), the states are sampled and run through the Portfolio.


# How strongly each loan is held to the prior when training, where 1 is standard Bayesian
# inference. At 1 a single snapshot is too little evidence to move a loan, and only 2% of
# charge-offs are reproduced. We overfit on purpose, so settled loans follow their known
# outcome, while at this weight young loans still stay near the prior. No effect on simulation.
PRIOR_WEIGHT = 0.02


def observation_std(num_timesteps, scaling_factor=1):
    """Noise assumed around both observed statistics, in dollars / scaling_factor."""
    return (100. / scaling_factor) * torch.sqrt(num_timesteps.float())


def model(
    batch_id,
    batch_idx,
    installments,
    loan_amnt,
    int_rate,
    num_timesteps,
    total_pre_chargeoff=None,
    last_pymnt_amnt=None,
    last_pymnt_month=None,
    status=None,
    device="cuda:0",
    scaling_factor=1_000_000,
    embedding_size=3,
    transition_net=None,
    prior_weight=PRIOR_WEIGHT,
):
    """
    Generative model for a batch of loans, as set out above. Give all four outcomes to
    train, which returns nothing. Give none to simulate, which returns the Portfolio.
    """
    batch_size = len(batch_idx)

    # -- Level 0: global prior scale for logit perturbations ------------------
    # sigma_base ~ LogNormal(-1, 0.5), shared across all loans.
    global_logit_scale = pyro.sample(
        "sigma_base",
        dist.LogNormal(torch.tensor(-1.0, device=device),
                       torch.tensor(0.5, device=device)),
    )

    # -- Level 1: history-adjusted prior std for each loan --------------------
    # sigma_i = sigma_base * sqrt( T_i / (T_i + T0) )
    #   T_i << T0  ->  sigma_i ~ 0          (alpha_i shrunk to DEMO_LOGITS)
    #   T_i >> T0  ->  sigma_i ~ sigma_base (alpha_i free to deviate)
    T0 = 12.0   # reference horizon (months); fixed hyperparameter
    history_lengths = num_timesteps.float()                            # T_i, (batch_size,)
    per_loan_prior_std = (
        global_logit_scale
        * torch.sqrt(history_lengths / (history_lengths + T0))
    ).reshape(batch_size, 1, 1)                                        # broadcast over (8, 8)

    # Register the decoder network as a Pyro module (shared across all loans).
    # It is only called in the guide, where it decodes the variational mean from
    # (embedding_size,) -> (8, 8).  The model samples alpha_i in (8, 8) space.
    pyro.module("transition_net", transition_net)

    with pyro.plate(f"batch_{batch_id}", batch_size, dim=-1):

        # -- Level 2: per-loan logit perturbations alpha_i --------------------
        # alpha_i ~ Normal(0, sigma_i);  theta_i = mask( DEMO_LOGITS + alpha_i )
        with pyro.poutine.scale(scale=prior_weight):
            per_loan_logit_offsets = pyro.sample(
                f"alpha_{batch_id}",
                dist.Normal(
                    torch.zeros(batch_size, 8, 8, device=device),
                    per_loan_prior_std,
                ).to_event(2)
            )
        per_loan_transition_logits = construct_transition_logits(
            per_loan_logit_offsets, device
        )

        # -- Levels 3 and 4, given outcomes: exact likelihood -----------------
        if status is not None:
            pyro.factor(f"outcomes_{batch_id}", outcome_log_prob(
                per_loan_transition_logits,
                loan_amnt / scaling_factor, installments / scaling_factor, int_rate, num_timesteps,
                total_pre_chargeoff / scaling_factor, last_pymnt_amnt / scaling_factor,
                last_pymnt_month, status,
                amount_std=observation_std(num_timesteps, scaling_factor),
            ))
            return None

        # -- Level 3, without outcomes: simulate ------------------------------
        simulator = Portfolio(
            loan_amnt, installments, int_rate, num_timesteps, device, scaling_factor)
        for t in range(1, simulator.max_timesteps + 1):
            next_delinquency_states = pyro.sample(
                f"h_{batch_id}_{t}",
                dist.Categorical(logits=per_loan_transition_logits[
                    torch.arange(batch_size, device=device),
                    simulator.current_hidden_states,
                ])
            )
            simulator.step(next_delinquency_states)

    return simulator


def guide(
    batch_id,
    batch_idx,
    installments,
    loan_amnt,
    int_rate,
    num_timesteps,
    total_pre_chargeoff=None,
    last_pymnt_amnt=None,
    last_pymnt_month=None,
    status=None,
    device="cuda:0",
    scaling_factor=1_000_000,
    embedding_size=3,
    transition_net=None,
    prior_weight=PRIOR_WEIGHT,
):
    """
    Mean-field variational guide for model().

    Defines a factored approximation to the joint posterior over the global
    prior scale and all per-loan logit perturbations:

        q(sigma_base, {alpha_i})  =  q(sigma_base)  *  prod_i  q(alpha_i)

    All site names match the model exactly so the ELBO can pair model and guide
    distributions correctly.

    Global prior scale  (outside the loan plate)
    ---------------------------------------------
        q(sigma_base)  =  LogNormal(sigma_base_loc, sigma_base_scale)

    sigma_base_loc   (unconstrained scalar, init -1.0) is the log-space
    variational mean; sigma_base_scale (positive scalar, init 0.5) is the
    log-space variational std.  LogNormal matches the model prior's support
    (R+) and provides a flexible unimodal approximation.  Sampled outside the
    loan plate, mirroring the model's generative structure.

    Per-loan logit perturbations  (inside the loan plate)
    ------------------------------------------------------
        q(alpha_i)  =  Normal(mu_i, s_i)

    mu_i is the (8, 8) variational mean for the per-loan logit perturbation
    matrix, decoded from a free embedding of size embedding_size; s_i is a per-loan scalar variational std that broadcasts over the
    (8, 8) event shape.  Both are stored in per-batch parameter tables keyed by
    batch_id; batch_idx selects the relevant rows -- arange(batch_size) during
    training, specific loan indices at inference time.

    Note: the per-loan prior std sigma_i (a deterministic function of sigma_base
    and T_i, computed in the model) affects only the KL term in the ELBO.  The
    guide family for alpha_i is independent of sigma_i and remains a simple Normal.

    The state sequence is not sampled here: training sums it out, and simulation draws it
    from the model given the alpha_i sampled by this guide (see simulation.simulate).
    """
    batch_size = len(batch_idx)

    # -- Variational distribution for the global prior scale ------------------
    # q(sigma_base) = LogNormal(sigma_base_loc, sigma_base_scale)
    # Sampled outside the loan plate, matching the model's generative structure.
    #
    # sigma_base_loc  : log-space variational mean for sigma_base.
    # sigma_base_scale: log-space variational std for sigma_base (positive).
    variational_logscale_loc = pyro.param(
        "sigma_base_loc",
        torch.tensor(-1.0, device=device),
    )
    variational_logscale_std = pyro.param(
        "sigma_base_scale",
        torch.tensor(0.5, device=device),
        constraint=dist.constraints.positive,
    )
    pyro.sample(
        "sigma_base",
        dist.LogNormal(variational_logscale_loc, variational_logscale_std),
    )

    # Register the decoder network (must match the model's pyro.module call).
    transition_net = pyro.module("transition_net", transition_net)

    # -- Variational distribution for per-loan logit perturbations alpha_i ----
    # q(alpha_i) = Normal(decoder(mu_i), s_i),  shape (8, 8) via .to_event(2).
    #
    # _alpha_loc  : (batch_size, embedding_size) -- compressed variational mean;
    #               decoded to (batch_size, 8, 8) before parameterising the Normal.
    # _alpha_scale: (batch_size, 1, 1) -- per-loan scalar variational std s_i;
    #               broadcasts across the (8, 8) event shape.
    alpha_variational_loc = pyro.param(
        f"{batch_id}_alpha_loc",
        torch.zeros(batch_size, embedding_size, device=device),
    )[batch_idx]
    alpha_variational_scale = pyro.param(
        f"{batch_id}_alpha_scale",
        torch.full((batch_size, 1, 1), 0.1, device=device),
        constraint=dist.constraints.positive,
    )[batch_idx]

    # Decode the compressed (embedding_size,) loc to a full (8, 8) loc matrix.
    # Deterministic reparameterisation of the variational mean -- the sample
    # site shape remains (8, 8), matching the model's alpha_i exactly.
    alpha_loc_decoded = transition_net(alpha_variational_loc)           # (batch_size, 8, 8)

    with pyro.plate(f"batch_{batch_id}", batch_size, dim=-1):

        # q(alpha_i) = Normal(decoder(mu_i), s_i),  shape (8, 8) via .to_event(2).
        with pyro.poutine.scale(scale=prior_weight):
            pyro.sample(
                f"alpha_{batch_id}",
                dist.Normal(alpha_loc_decoded, alpha_variational_scale).to_event(2)
            )   # (batch_size, 8, 8)
