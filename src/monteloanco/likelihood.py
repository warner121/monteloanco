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
import math

import torch
import torch.distributions as dist

from .portfolio import CHARGED_OFF, MIN_LUMP_SHARE, N_STATES, STATE_STATUS, STATUSES, payment_made

# Share of loans assumed to follow rules that are not modelled, such as those whose rate was cut
# after issue. Without it one such loan can be impossible, which breaks training.
UNEXPLAINED = 0.001

STATUS_MISMATCH = 0.01  # chance that an open or charged-off loan's status differs from its state's


def status_log_probs(device='cpu'):
    """
    Log P(status | final state), (7, n_statuses). Paid off is never confused with the
    rest, so settled loans always keep their outcome.
    """
    n = len(STATUSES)
    probs = torch.full((N_STATES, n), STATUS_MISMATCH / (n - 2))
    probs[torch.arange(N_STATES), STATE_STATUS] = 1 - STATUS_MISMATCH
    probs[:, 0] = 0.
    probs[0] = torch.eye(n)[0]
    return probs.log().to(device)


def current_log_probs(logits, age_offsets):
    """
    Log P(next state | up to date) by month, (n_loans, n_months + 1, 7). Only this row of
    the matrix changes with age. Month t is the move from month t - 1 to t.
    """
    return torch.log_softmax(logits[:, 1:2] + age_offsets, -1)


def state_distributions(probs, current_probs, n_months):
    """
    P(state) at the end of months 0 to `n_months`, starting up to date: (n_loans, n_months + 1, 7).
    `current_probs` replaces row 1 of `probs`, by month.
    """
    others = probs.clone()
    others[:, 1] = 0.
    state = torch.zeros(len(probs), 1, N_STATES, device=probs.device)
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
    Returns the log probability, total paid, last payment and final state, (n_loans, 7, 7).
    """
    n, device = len(logits), logits.device
    log_probs = torch.log_softmax(logits, -1)
    log_current = current_log_probs(logits, age_offsets)
    loan = torch.arange(n, device=device)
    never_paid = (last_pymnt_month == 0).view(n, 1, 1)
    month = last_pymnt_month.clamp(min=1)
    old = torch.arange(N_STATES, device=device).view(1, N_STATES, 1)
    new = torch.arange(N_STATES, device=device).view(1, 1, N_STATES)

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
    rolls = torch.stack([log_probs[:, i, i + 1] for i in range(1, CHARGED_OFF)], 1).cumsum(1)
    rolls = torch.cat([torch.zeros(n, 2, device=device), rolls], 1)  # log P(1 -> ... -> state), by state
    # leaving state 1 can only be the first of these moves, so depends on the loan's age then
    next_month = (last_pymnt_month + 1).clamp(max=log_current.shape[1] - 1)
    first_roll = (log_current[loan, next_month, 2] - log_probs[:, 1, 2]).view(n, 1, 1)
    months_after = (num_timesteps - last_pymnt_month).view(n, 1, 1)
    rolled = (new + months_after).clamp(max=CHARGED_OFF).expand(n, N_STATES, N_STATES)
    log_roll = rolls.gather(1, rolled.reshape(n, N_STATES ** 2)).view(n, N_STATES, N_STATES) - rolls.view(n, 1, N_STATES)
    log_roll = log_roll + torch.where((new == 1) & (months_after > 0), first_roll, 0.)
    final = torch.where(settled, 0, rolled)
    log_roll = torch.where(settled, 0., log_roll)

    possible = (old >= 1) & (old < CHARGED_OFF) & (new <= old) & (n_paid >= 0)
    log_path = before.clamp(min=1e-30).log().unsqueeze(2) + log_move + log_roll

    # nothing ever paid: a single path, rolling from state 1 at month 0, kept in cell (1, 1)
    single = (old == 1) & (new == 1)
    from_start = log_roll_from_start(rolls, num_timesteps).view(n, 1, 1) + first_roll
    log_path = torch.where(never_paid, from_start, log_path)
    possible = torch.where(never_paid, single, possible)
    final = torch.where(never_paid, (1 + num_timesteps).clamp(max=CHARGED_OFF).view(n, 1, 1), final)
    total, last = total.masked_fill(never_paid, 0.), last.masked_fill(never_paid, 0.)

    return log_path.masked_fill(~possible, float('-inf')), total, last, final


def log_roll_from_start(rolls, num_timesteps):
    return rolls.gather(1, (1 + num_timesteps).clamp(max=CHARGED_OFF).unsqueeze(1)).squeeze(1)


def boost_payoffs(age_offsets, lump_sums):
    """`age_offsets` for a loan that has already paid a lump sum."""
    boost = torch.zeros(N_STATES, device=age_offsets.device)
    boost[0] = 1.
    return age_offsets + boost * lump_sums.payoff_boost


def lump_sum_paths(logits, age_offsets, lump_sums, loan_amnt, installments, int_rate, num_timesteps,
                   total_pre_chargeoff, last_pymnt_amnt, last_pymnt_month, status, amount_std):
    """
    Log probability of each loan's outcomes together with a lump sum paid in each month s,
    and the share of the balance it must have been: both (n_loans, n_months, 4). Assumes the
    loan was up to date from month s until its last payment, in month m. The four cases are:

      0. s < m, and the rest was then paid off early
      1. s < m, and normal installments finished the loan early
      2. s < m, and the loan was still open after month m
      3. s = m, and the loan was still open after it

    The observed amounts give the share directly, so it needs no sampling or grid: its
    density replaces that of one observed amount, whose noise is small beside its spread.
    """
    n, device = len(logits), logits.device
    loan = torch.arange(n, device=device)
    m = last_pymnt_month.clamp(min=1)
    s = torch.arange(1, int(m.max()) + 1, device=device).unsqueeze(0)
    installment, rate = installments.float().unsqueeze(1), int_rate.float().unsqueeze(1) / 1200
    total, last = total_pre_chargeoff.float().unsqueeze(1), last_pymnt_amnt.float().unsqueeze(1)
    std, last_month = amount_std.unsqueeze(1), last_pymnt_month.unsqueeze(1)

    def scheduled_balance(month):
        growth = torch.expm1(month * torch.log1p(rate))
        return (loan_amnt.float().unsqueeze(1) * (1 + growth) - installment * growth / rate).clamp(min=0.01 * installment)

    balance = scheduled_balance(s)
    grown = balance * torch.exp((last_month - s) * torch.log1p(rate))  # its value by month m
    owed = scheduled_balance(m.unsqueeze(1) - 1) * (1 + rate)

    share_if_settled = (owed - last) / grown
    share_if_open = (total - last_month * installment) / balance
    share_if_last = (last - installment) / balance
    shares = torch.stack([share_if_settled, share_if_settled, share_if_open, share_if_last], 2)

    # chances of the states around and after the last payment
    log_current = current_log_probs(logits, age_offsets)
    log_probs = torch.log_softmax(logits, -1)
    current = state_distributions(log_probs.exp(), log_current.exp(), int(m.max()))[:, :, 1].clamp(min=1e-30).log()
    log_boosted = current_log_probs(logits, boost_payoffs(age_offsets, lump_sums))
    stayed = log_boosted[:, :, 1].cumsum(1)
    # up to date at month s, and in every month from then to m - 1
    log_before = current[:, 1:] + stayed[loan, m - 1].unsqueeze(1) - stayed[:, 1:current.shape[1]]
    log_move = log_boosted[loan, m]
    log_same_month = (current[loan, m - 1] + log_current[loan, m, 1]).unsqueeze(1)
    months_after = num_timesteps - last_pymnt_month
    rolls = torch.cat([torch.zeros(n, 1, device=device), log_current[
        loan, (last_pymnt_month + 1).clamp(max=log_current.shape[1] - 1), 2:3], torch.stack(
        [log_probs[:, i, i + 1] for i in range(2, CHARGED_OFF)], 1)], 1).cumsum(1)
    log_roll = rolls.gather(1, months_after.clamp(0, CHARGED_OFF - 1).unsqueeze(1))
    log_status = status_log_probs(device)
    log_after = log_roll + log_status[(1 + months_after).clamp(max=CHARGED_OFF), status].unsqueeze(1)
    log_settled = log_before + log_status[0, status].unsqueeze(1)

    paid_if_settled = (last_month - 1) * installment + share_if_settled * balance + last
    log_total = dist.Normal(paid_if_settled, std).log_prob(total) - grown.log()
    still_open = scheduled_balance(last_month) - share_if_open * grown > 0.01 * installment
    log_joint = torch.stack([
        log_settled + log_move[:, 0:1] + log_total,
        log_settled + log_move[:, 1:2] + log_total,
        log_before + log_move[:, 1:2] + log_after + dist.Normal(installment, std).log_prob(last) - balance.log(),
        log_same_month + log_after + dist.Normal(last_month * installment + last - installment, std).log_prob(total) - balance.log(),
    ], 2)
    earlier = s < last_month
    possible = torch.stack([
        earlier, earlier & (last <= 1.01 * installment), earlier & still_open, s == last_month], 2)

    unit = (shares - MIN_LUMP_SHARE) / (1 - MIN_LUMP_SHARE)
    possible = possible & (unit > 0) & (unit < 1)
    log_share = lump_sums.share().log_prob(unit.clamp(1e-4, 1 - 1e-4)) - math.log(1 - MIN_LUMP_SHARE)
    log_when = torch.nn.functional.logsigmoid(lump_sums.logit_rate) \
        + (s - 1).unsqueeze(2) * torch.nn.functional.logsigmoid(-lump_sums.logit_rate)
    return (log_joint + log_share + log_when).masked_fill(~possible, float('-inf')), shares


def outcome_log_joint(logits, age_offsets, loan_amnt, installments, int_rate, num_timesteps,
                      total_pre_chargeoff, last_pymnt_amnt, last_pymnt_month, status, amount_std, term=None):
    """
    Log probability of each loan's four outcomes together with each pair of states before
    and after its last payment, and the final state of each: both (n_loans, 7, 7).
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


def joint_with_lump_sums(logits, age_offsets, lump_sums, term=None, **loans_and_outcomes):
    """
    `outcome_log_joint` for paths without a lump sum, then `lump_sum_paths`, flattened and
    joined to (n_loans, 49 + 4 * n_months). Also the final states and the lump sum shares.
    """
    without, final = outcome_log_joint(logits, age_offsets, **loans_and_outcomes)
    log_none = loans_and_outcomes['last_pymnt_month'] * torch.nn.functional.logsigmoid(-lump_sums.logit_rate)
    with_lump, shares = lump_sum_paths(logits, age_offsets, lump_sums, **loans_and_outcomes)
    return torch.cat([without.flatten(1) + log_none.unsqueeze(1), with_lump.flatten(1)], 1), final, shares


def outcome_log_prob(logits, age_offsets, lump_sums, **loans_and_outcomes):
    """Log probability of each loan's four outcomes given its transition logits: (n_loans,)."""
    log_joint, _, _ = joint_with_lump_sums(logits, age_offsets, lump_sums, **loans_and_outcomes)
    # an unexplained loan could have any month and status, and amounts anywhere up to the loan's size
    n_outcomes = (loans_and_outcomes['num_timesteps'] + 1) * len(STATUSES)
    log_unexplained = math.log(UNEXPLAINED) - n_outcomes.log() - 2 * loans_and_outcomes['loan_amnt'].float().log()
    return torch.cat([log_joint + math.log(1 - UNEXPLAINED), log_unexplained.unsqueeze(1)], 1).logsumexp(1)


def sample_known_path(logits, age_offsets, lump_sums, **loans_and_outcomes):
    """
    Sample each loan's states in months 1 to T from every path that ends in its known
    outcomes, (T, n_loans), where T is the longest of `num_timesteps`. Also returns the month
    of each loan's lump sum, or 0 if it paid none, and the share of its balance.

    The states around the last payment are drawn first, then earlier months backwards
    from there. Later months are fixed: settled, or one state worse each month.
    """
    n, device = len(logits), logits.device
    log_joint, final, shares = joint_with_lump_sums(logits, age_offsets, lump_sums, **loans_and_outcomes)
    # loans the model cannot explain are taken to have paid an installment while up to date
    impossible = torch.isneginf(log_joint).all(1)
    log_joint[impossible, N_STATES * 1 + 1] = 0.
    cell = dist.Categorical(logits=log_joint).sample()
    loan = torch.arange(n, device=device)
    old, new = cell // N_STATES, cell % N_STATES
    settled = final[loan, old.clamp(max=CHARGED_OFF), new] == 0

    has_lump = cell >= N_STATES ** 2
    lump_cell = (cell - N_STATES ** 2).clamp(min=0)
    case, lump_month = lump_cell % 4, torch.where(has_lump, lump_cell // 4 + 1, 0)
    lump_share = torch.where(has_lump, shares.flatten(1)[loan, lump_cell], 0.)
    old = torch.where(has_lump, 1, old)
    new = torch.where(has_lump, (case > 0).long(), new)
    settled = torch.where(has_lump, case <= 1, settled)
    month = loans_and_outcomes['last_pymnt_month']

    probs, current_probs = torch.softmax(logits, -1), current_log_probs(logits, age_offsets).exp()
    n_months = int(loans_and_outcomes['num_timesteps'].max())
    forward = state_distributions(probs, current_probs, max(int(month.max()) - 1, 0))
    path = torch.empty(n_months + 1, n, dtype=torch.long, device=device)
    for t in range(n_months, 0, -1):
        after = torch.where(settled, 0, (new + t - month).clamp(max=CHARGED_OFF))
        state = torch.where(t >= month, after, old)
        earlier = t < month - 1
        if earlier.any():
            move = probs[loan[earlier], :, path[t + 1][earlier]]
            move[:, 1] = current_probs[loan[earlier], t + 1, path[t + 1][earlier]]
            weights = forward[earlier, t] * move
            state[earlier] = dist.Categorical(probs=weights).sample()
        path[t] = state
    return path[1:], (lump_month, lump_share)
