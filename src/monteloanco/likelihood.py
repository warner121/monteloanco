"""
Exact likelihood of what is observed about each loan: total paid, amount and month of
the last payment, and status.

A month without a payment always moves a loan one state worse, so after the last
payment the path is fixed until charge-off. Up to then, on-schedule loans, late loans
and cures differ only in the state reached, because a loan in state j at month t has
paid t + 1 - j installments. So given the states just before and just after the last
payment, (j, s), all four outcomes are known, and summing over the pairs replaces
sampling the path:

    P(outcomes) = sum over j, s of  P(state j at month m-1)  P(j -> s)
                                    P(rolls one state worse every month after m)
                                    P(status | final state)
                                    Normal(total paid | j, s)  Normal(last payment | j, s)

One approximation: interest on what is owed assumes any missed payments are the most
recent ones, so extra interest from earlier, cured arrears is left out.
"""
import torch
import torch.distributions as dist

from .portfolio import STATE_STATUS, STATUSES, payment_made

STATUS_MISMATCH = 0.01  # chance that an open or charged-off loan's status differs from its state's


def status_log_probs(device='cpu'):
    """
    Log P(status | final state), (8, n_statuses). Paid off is never confused with the
    rest, so settled loans always keep their outcome.
    """
    n = len(STATUSES)
    probs = torch.full((8, n), STATUS_MISMATCH / (n - 2))
    probs[torch.arange(8), STATE_STATUS] = 1 - STATUS_MISMATCH
    probs[:, 0] = 0.
    probs[0] = torch.eye(n)[0]
    return probs.log().to(device)


def current_log_probs(logits, age_offsets):
    """
    Log P(next state | up to date) by month, (n_loans, n_months + 1, 8). Only this row of
    the matrix changes with age. Month t is the move from month t - 1 to t.
    """
    return torch.log_softmax(logits[:, 1:2] + age_offsets, -1)


def state_distributions(probs, current_probs, n_months):
    """
    P(state) at the end of months 0 to `n_months`, starting up to date: (n_loans, n_months + 1, 8).
    `current_probs` replaces row 1 of `probs`, by month.
    """
    others = probs.clone()
    others[:, 1] = 0.
    state = torch.zeros(len(probs), 1, 8, device=probs.device)
    state[:, 0, 1] = 1.
    states = [state]
    # split by month once, as slicing inside the loop makes the backward pass several times slower
    for current in current_probs.unsqueeze(2).unbind(1)[1:n_months + 1]:
        states.append(states[-1] @ others + states[-1][:, :, 1:2] * current)
    return torch.cat(states, 1)


def last_payment_paths(logits, age_offsets, loan_amnt, installments, int_rate, num_timesteps, last_pymnt_month):
    """
    Every way each loan could have made its last payment in `last_pymnt_month`, by the
    states before (dim 1) and after (dim 2) it. A month of 0 means nothing was ever paid.
    Returns the log probability, total paid, last payment and final state, (n_loans, 8, 8).
    """
    n, device = len(logits), logits.device
    log_probs = torch.log_softmax(logits, -1)
    log_current = current_log_probs(logits, age_offsets)
    loan = torch.arange(n, device=device)
    never_paid = (last_pymnt_month == 0).view(n, 1, 1)
    month = last_pymnt_month.clamp(min=1)
    old = torch.arange(8, device=device).view(1, 8, 1)
    new = torch.arange(8, device=device).view(1, 1, 8)

    # distribution over states in the month before the last payment
    before = state_distributions(log_probs.exp(), log_current.exp(), int(month.max()) - 1)[loan, month - 1]
    log_move = torch.where(old == 1, log_current[loan, month].unsqueeze(1), log_probs)

    # what had been paid by then, and what is owed in the month of the last payment
    n_paid = month.view(n, 1, 1) - old
    rate = (int_rate.float() / 1200).view(n, 1, 1)
    installment = installments.float().view(n, 1, 1)
    growth = torch.expm1(n_paid.clamp(min=0) * torch.log1p(rate))
    balance = (loan_amnt.float().view(n, 1, 1) * (1 + growth) - installment * growth / rate).clamp(min=0)
    last, settled = payment_made(old, new, balance * (1 + rate * old), installment)
    total = n_paid * installment + last

    # after it, one state worse each month until charge-off, unless paid off
    rolls = torch.stack([log_probs[:, i, i + 1] for i in range(1, 7)], 1).cumsum(1)
    rolls = torch.cat([torch.zeros(n, 2, device=device), rolls], 1)  # log P(1 -> ... -> state), by state
    # leaving state 1 can only be the first of these moves, so depends on the loan's age then
    next_month = (last_pymnt_month + 1).clamp(max=log_current.shape[1] - 1)
    first_roll = (log_current[loan, next_month, 2] - log_probs[:, 1, 2]).view(n, 1, 1)
    months_after = (num_timesteps - last_pymnt_month).view(n, 1, 1)
    rolled = (new + months_after).clamp(max=7).expand(n, 8, 8)
    log_roll = rolls.gather(1, rolled.reshape(n, 64)).view(n, 8, 8) - rolls.view(n, 1, 8)
    log_roll = log_roll + torch.where((new == 1) & (months_after > 0), first_roll, 0.)
    final = torch.where(settled, 0, rolled)
    log_roll = torch.where(settled, 0., log_roll)

    possible = (old >= 1) & (old <= 6) & (new <= old) & (n_paid >= 0)
    log_path = before.clamp(min=1e-30).log().unsqueeze(2) + log_move + log_roll

    # nothing ever paid: a single path, rolling from state 1 at month 0, kept in cell (1, 1)
    single = (old == 1) & (new == 1)
    from_start = log_roll_from_start(rolls, num_timesteps).view(n, 1, 1) + first_roll
    log_path = torch.where(never_paid, from_start, log_path)
    possible = torch.where(never_paid, single, possible)
    final = torch.where(never_paid, (1 + num_timesteps).clamp(max=7).view(n, 1, 1), final)
    total, last = total.masked_fill(never_paid, 0.), last.masked_fill(never_paid, 0.)

    return log_path.masked_fill(~possible, float('-inf')), total, last, final


def log_roll_from_start(rolls, num_timesteps):
    return rolls.gather(1, (1 + num_timesteps).clamp(max=7).unsqueeze(1)).squeeze(1)


def outcome_log_joint(logits, age_offsets, loan_amnt, installments, int_rate, num_timesteps,
                      total_pre_chargeoff, last_pymnt_amnt, last_pymnt_month, status, amount_std, term=None):
    """
    Log probability of each loan's four outcomes together with each pair of states before
    and after its last payment, and the final state of each: both (n_loans, 8, 8).
    """
    log_path, total, last, final = last_payment_paths(
        logits, age_offsets, loan_amnt, installments, int_rate, num_timesteps, last_pymnt_month)
    std = amount_std.view(-1, 1, 1)
    log_joint = (
        log_path
        + status_log_probs(logits.device)[final, status.view(-1, 1, 1)]
        + dist.Normal(total, std).log_prob(total_pre_chargeoff.float().view(-1, 1, 1))
        + dist.Normal(last, std).log_prob(last_pymnt_amnt.float().view(-1, 1, 1))
    )
    return log_joint, final


def outcome_log_prob(logits, age_offsets, **loans_and_outcomes):
    """Log probability of each loan's four outcomes given its transition logits: (n_loans,)."""
    return outcome_log_joint(logits, age_offsets, **loans_and_outcomes)[0].flatten(1).logsumexp(1)


def sample_known_path(logits, age_offsets, **loans_and_outcomes):
    """
    Sample each loan's states in months 1 to T from every path that ends in its known
    outcomes, (T, n_loans), where T is the longest of `num_timesteps`.

    The states around the last payment are drawn first, then earlier months backwards
    from there. Later months are fixed: settled, or one state worse each month.
    """
    n, device = len(logits), logits.device
    log_joint, final = outcome_log_joint(logits, age_offsets, **loans_and_outcomes)
    pair = dist.Categorical(logits=log_joint.flatten(1)).sample()
    old, new = pair // 8, pair % 8
    loan = torch.arange(n, device=device)
    settled = final[loan, old, new] == 0
    month = loans_and_outcomes['last_pymnt_month']

    probs, current_probs = torch.softmax(logits, -1), current_log_probs(logits, age_offsets).exp()
    n_months = int(loans_and_outcomes['num_timesteps'].max())
    forward = state_distributions(probs, current_probs, max(int(month.max()) - 1, 0))
    path = torch.empty(n_months + 1, n, dtype=torch.long, device=device)
    for t in range(n_months, 0, -1):
        after = torch.where(settled, 0, (new + t - month).clamp(max=7))
        state = torch.where(t >= month, after, old)
        earlier = t < month - 1
        if earlier.any():
            move = probs[loan[earlier], :, path[t + 1][earlier]]
            move[:, 1] = current_probs[loan[earlier], t + 1, path[t + 1][earlier]]
            weights = forward[earlier, t] * move
            state[earlier] = dist.Categorical(probs=weights).sample()
        path[t] = state
    return path[1:]
