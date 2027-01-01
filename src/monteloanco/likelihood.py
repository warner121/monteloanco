"""
Exact likelihood of what is observed about each loan: total paid, amount and month of
the last payment, status, whether it ever paid a late fee, and interest paid.

A month without a payment always moves a loan one state worse, so after the last
payment the path is fixed until charge-off. Up to then, on-schedule loans, late loans
and cures differ only in the state reached, because a loan in state j at month t has
paid t + 1 - j installments. So given the states just before and just after the last
payment, (j, s), the first four outcomes are known, and summing over the pairs replaces
sampling the path:

    P(outcomes) = sum over j, s of  P(state j at month m-1)  P(j -> s)
                                    P(rolls one state worse every month after m)
                                    P(status | final state)
                                    Normal(total paid | j, s)  Normal(last payment | j, s)

Late fees and interest are what show arrears that were since caught up. A payment made while
behind may include a fee, with a chance set by how far behind. Interest runs on what is unpaid, so each month spent behind adds
interest on every installment missed. So the distribution of states before the last payment is
kept by whether a fee has been paid, and by months behind, counted once for each installment
missed. Interest received then says how many there were. Any months behind also mean that a loan
since caught up is in the eighth state, with its own row of the matrix.

One approximation: interest on what is owed assumes any missed payments are the most
recent ones, so extra interest from earlier, cured arrears is left out of the two amounts. It is
a few dollars, small beside their noise, and is what interest paid is used for.
"""
import math

import torch
import torch.distributions as dist

from .portfolio import CHARGED_OFF, MIN_LUMP_SHARE, N_STATES, STATE_STATUS, STATUSES, payment_made
from .transitions import ArrearsSignsNet

# Share of loans assumed to follow rules that are not modelled, such as those whose rate was cut
# after issue. Without it one such loan can be impossible, which breaks training.
UNEXPLAINED = 0.001

# Most months behind to tell apart, counted once for each installment missed. Longer arrears count as this many.
MAX_MONTHS_BEHIND = 24
OPEN_STATES = slice(1, CHARGED_OFF)  # up to date to 4 months behind, the only states before a payment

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


def state_distributions(probs, current_probs, n_months, recovered_probs=None):
    """
    P(state) at the end of months 0 to `n_months`, starting up to date: (n_loans, n_months + 1, 7).
    `current_probs` replaces row 1 of `probs`, by month, and `recovered_probs` does so for loans that have been
    behind. Without it, they are the same.
    """
    recovered_probs = current_probs if recovered_probs is None else recovered_probs
    plain = (torch.arange(N_STATES, device=probs.device) == 1).float()  # up to date
    others = probs * (1 - plain).unsqueeze(1)
    never, left = torch.ones_like(probs[:, 0, :1]), torch.zeros_like(probs[:, 0])  # never behind, and all other loans
    states = [never * plain]
    for current, recovered in zip(current_probs.unbind(1)[1:n_months + 1], recovered_probs.unbind(1)[1:n_months + 1]):
        left = (left.unsqueeze(1) @ others).squeeze(1) + left[:, 1:2] * recovered + never * current * (1 - plain)
        never = never * current[:, 1:2]
        states.append(left + never * plain)
    return torch.stack(states, 1)


def fee_moves(device='cpu'):
    """The moves that make a payment while behind, so may include a late fee: (7, 7)."""
    old, new = torch.arange(N_STATES, device=device).view(-1, 1), torch.arange(N_STATES, device=device).view(1, -1)
    return (old >= 2) & (old < CHARGED_OFF) & (new <= old)


def add_months_behind(states):
    """
    Move each open state's distribution over months behind, (..., 5, MAX_MONTHS_BEHIND + 1), up by the
    installments it is missing: none for the first state, then one more for each.
    """
    n_open, width = states.shape[-2:]
    room = width + n_open - 1
    # laid end to end with one space between, then cut to a length one shorter, each row starts one further along
    padded = torch.nn.functional.pad(states, (0, n_open)).flatten(-2)[..., :n_open * room]
    shifted = padded.unflatten(-1, (n_open, room))
    return torch.cat([shifted[..., :width - 1], shifted[..., width - 1:].sum(-1, keepdim=True)], -1)


def tracked_distributions(probs, current_probs, last_month, fee_chance, keep_all=False, recovered_probs=None):
    """
    P(open state), starting up to date, split by whether a late fee has been paid by then and by
    months behind so far. Each loan is followed to `last_month`, and the probabilities are 0 after it.
    `fee_chance` is the chance of a fee in each month from 0, by state: (n_loans, n_months + 1, 7). `recovered_probs`
    replaces `current_probs` for loans that are up to date but have been behind. Returns
      - in the month before `last_month`: (n_loans, 2, MAX_MONTHS_BEHIND + 1, 5)
      - for being up to date, in every month from 0: (n_loans, n_months + 1, 2, MAX_MONTHS_BEHIND + 1)
      - with `keep_all`, for every state in every month, (n_loans, n_months + 1, 2, MAX_MONTHS_BEHIND + 1, 5), or None
      - the chance that the last payment includes a fee, by the state before it: (n_loans, 5)
    """
    n, width, n_open = len(probs), MAX_MONTHS_BEHIND + 1, CHARGED_OFF - 1
    # longest first, so the loans still being followed are always the first few
    last_month, order = last_month.clamp(min=1).sort(descending=True)
    n_months = int(last_month[0])
    still_open = (last_month.unsqueeze(0) >= torch.arange(n_months + 2, device=probs.device).unsqueeze(1)).sum(1).tolist()

    others = probs[order].clone()
    others[:, 1] = 0.
    # from columns to rows: every move, and those that may include a fee
    may_include_fee = (others * fee_moves(probs.device))[:, OPEN_STATES, OPEN_STATES].transpose(1, 2)
    others = others[:, OPEN_STATES, OPEN_STATES].transpose(1, 2)
    fees = fee_chance[order][:, :, OPEN_STATES].unsqueeze(2).unbind(1)
    with_fee_before = torch.cat([torch.zeros_like(others), others], 1)  # once a fee has been paid, it stays so
    def by_month(row_probs):
        return row_probs[order][:, :, OPEN_STATES].unsqueeze(2).unsqueeze(4).unbind(1)

    currents = by_month(current_probs)
    recovered = currents if recovered_probs is None else by_month(recovered_probs)

    state = torch.zeros(n, 2, n_open, width, device=probs.device)
    state[:, 0, 0, 0] = 1.
    before, up_to_date, kept = [], [], []
    for month in range(n_months + 1):
        if month:
            m = still_open[month]
            state = state[:m]
            # one matrix over both fee and state, as a single multiplication is much faster
            first_fee = may_include_fee[:m] * fees[month][:m]
            moves = torch.cat([torch.cat([others[:m] - first_fee, first_fee], 1), with_fee_before[:m]], 2)
            up_to_date_before = state[:, :, :1]
            from_up_to_date = torch.cat([currents[month][:m] * up_to_date_before[..., :1], recovered[month][:m] * up_to_date_before[..., 1:]], -1)
            state = add_months_behind((moves @ state.flatten(1, 2)).unflatten(1, (2, n_open)) + from_up_to_date)
        if month < n_months:  # the loans making their last payment next month
            before.append(state[still_open[month + 2]:still_open[month + 1]])
        up_to_date.append(torch.nn.functional.pad(state[:, :, 0], (0, 0, 0, 0, 0, n - len(state))))
        if keep_all:
            kept.append(torch.nn.functional.pad(state, (0, 0, 0, 0, 0, 0, 0, n - len(state))))
    before = torch.cat(before[::-1])  # loans with the longest history come first
    original = order.argsort()
    return (before[original].transpose(-1, -2), torch.stack(up_to_date, 1)[original],
            torch.stack(kept, 1)[original].transpose(-1, -2) if keep_all else None,
            fee_chance[torch.arange(n, device=probs.device), last_month[original], OPEN_STATES])


def scheduled_term(loan_amnt, installments, int_rate):
    """The number of installments that repay the loan."""
    rate = int_rate.float() / 1200
    return (-torch.log1p(-(loan_amnt.float() / installments.float() * rate).clamp(max=0.99)) / torch.log1p(rate)).round()


def interest_days(interest_paid, loan_amnt, installments, int_rate, last_pymnt_month):
    """
    How much more interest a loan has paid than one never behind would have by the same month, in days of interest
    on the amount lent, and how much each month behind adds, for each installment missed.
    """
    rate = int_rate.float() / 1200
    months = torch.minimum(last_pymnt_month.float(), scheduled_term(loan_amnt, installments, int_rate))  # a loan never behind ends then
    growth = torch.expm1(months * torch.log1p(rate))
    balance = loan_amnt.float() * (1 + growth) - installments.float() * growth / rate
    on_time = installments.float() * months - (loan_amnt.float() - balance)
    # Interest isn't charged on unpaid interest, so a missed installment only adds it on the principal part. That
    # then delays repayment, so grows. Later installments hold more principal but have less time to
    # grow, so it comes to the same whichever was missed. Loans that keep paying while behind owe up to 10% more.
    principal = (installments.float() - loan_amnt.float() * rate) * (1 + growth)
    return (interest_paid.float() - on_time) / (loan_amnt.float() * rate / 30), 30 * principal / loan_amnt.float()


def interest_probs(signs, where, days, per_month):
    """Density of the interest paid for each count of months behind: (..., MAX_MONTHS_BEHIND + 1)."""
    months = torch.arange(1, MAX_MONTHS_BEHIND + 1, device=days.device)
    return torch.cat([
        signs.interest_noise(False, where).log_prob(days.unsqueeze(-1)),
        signs.interest_noise(True, where).log_prob(days.unsqueeze(-1) - per_month.unsqueeze(-1) * months)], -1).exp()


def where_left(new, settled):
    """Where each last payment leaves the loan, as `ArrearsSignsNet` counts it."""
    return torch.where(settled, ArrearsSignsNet.SETTLED, torch.where(new == 1, ArrearsSignsNet.UP_TO_DATE, ArrearsSignsNet.BEHIND))


def before_last_payment(before, last_fee, signs, paid_late_fee, days, per_month):
    """
    Probability of each open state before the last payment, together with the late fee and interest
    paid by the end of it, by months behind and where the payment leaves the loan:
    (n_loans, 3, MAX_MONTHS_BEHIND + 1, 5). `before` and `last_fee` are the first and last parts of `tracked_distributions`.
    """
    no_fee, fee = before.unbind(1)
    # the last payment itself may include the first fee, if made while behind
    last_fee = last_fee.unsqueeze(1)
    agrees = torch.where(paid_late_fee.view(-1, 1, 1), fee + no_fee * last_fee, no_fee * (1 - last_fee))
    return torch.stack([agrees * interest_probs(signs, where, days, per_month).unsqueeze(-1) for where in range(3)], 1)


def last_payment_paths(logits, age_offsets, loan_amnt, installments, int_rate, num_timesteps, last_pymnt_month,
                       signs=None, paid_late_fee=None, interest_paid=None, tracked=None):
    """
    Every way each loan could have made its last payment in `last_pymnt_month`, by the
    states before (dim 1) and after (dim 2) it. A month of 0 means nothing was ever paid.
    Returns the log probability, total paid, last payment and final state, (n_loans, 7, 7).
    Given `signs`, an ArrearsSignsNet, the probability includes the late fee and interest paid. Training always
    does. Only explain.py leaves them out, to show the sum for one loan and a fixed matrix.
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
    if signs is None:
        if tracked is None:
            tracked = state_distributions(log_probs.exp(), log_current.exp(), int(month.max()) - 1)
        before = tracked[loan, month - 1]
        log_before = before.clamp(min=1e-30).log().unsqueeze(2)
    log_move = torch.where(old == 1, log_current[loan, month].unsqueeze(1), log_probs)

    # what had been paid by then, and what is owed in the month of the last payment
    n_paid = month.view(n, 1, 1) - old
    rate = (int_rate.float() / 1200).view(n, 1, 1)
    installment = installments.float().view(n, 1, 1)
    growth = torch.expm1(n_paid.clamp(min=0) * torch.log1p(rate))
    balance = (loan_amnt.float().view(n, 1, 1) * (1 + growth) - installment * growth / rate).clamp(min=0)
    last, settled = payment_made(old, new, balance * (1 + rate * old), installment)
    total = n_paid * installment + last

    if signs is not None:
        by_months = before_last_payment(tracked[0], tracked[3], signs, paid_late_fee, *interest_days(
            interest_paid, loan_amnt, installments, int_rate, month))
        before = torch.nn.functional.pad(by_months.sum(2), (1, 1))  # by where it leaves the loan, and state
        log_before = before.clamp(min=1e-30).log().gather(1, where_left(new, settled).transpose(1, 2)).transpose(1, 2)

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
    from_start = log_roll_from_start(rolls, num_timesteps).view(n, 1, 1) + first_roll
    log_roll = torch.where(settled, 0., log_roll)

    # a loan that has paid every installment is settled, so can't pay again
    possible = (old >= 1) & (old < CHARGED_OFF) & (new <= old) & (n_paid >= 0) \
        & (n_paid < scheduled_term(loan_amnt, installments, int_rate).clamp(min=1).view(n, 1, 1))
    log_path = log_before + log_move + log_roll

    # nothing ever paid: a single path, rolling from state 1 at month 0, kept in cell (1, 1)
    single = (old == 1) & (new == 1)
    log_path = torch.where(never_paid, from_start, log_path)
    possible = torch.where(never_paid, single, possible)
    if signs is not None:  # paying nothing means no fee, and says nothing about interest
        possible = possible & ~(never_paid & paid_late_fee.view(n, 1, 1))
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
                   total_pre_chargeoff, last_pymnt_amnt, last_pymnt_month, status, amount_std, tracked, signs, paid_late_fee, interest_paid):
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
    log_probs = torch.log_softmax(logits, -1)
    log_current = current_log_probs(logits, age_offsets)
    log_boosted = current_log_probs(logits, boost_payoffs(age_offsets, lump_sums))
    stayed = log_boosted[:, :, 1].cumsum(1)
    # up to date in every month from s to m - 1. The chance of being so at month s comes in at the end
    log_before = stayed[loan, m - 1].unsqueeze(1) - stayed[:, 1:s.shape[1] + 1]
    log_move = log_boosted[loan, m]
    log_same_month = log_current[loan, m, 1].unsqueeze(1)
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
    # up to date by the lump sum, with the late fee and interest paid. Few cases are possible, so do only those
    i, j, case = possible.nonzero(as_tuple=True)
    by_months = lump_sum_before(tracked, signs, paid_late_fee, interest_paid, loan_amnt, installments, int_rate,
                                m, i, j + 1, case, shares[i, j, case] * balance[i, j])
    log_up_to_date = torch.zeros_like(log_joint).index_put((i, j, case), by_months.sum(1).clamp(min=1e-30).log())
    return (log_joint + log_share + log_when + log_up_to_date).masked_fill(~possible, float('-inf')), shares


def lump_sum_before(tracked, signs, paid_late_fee, interest_paid, loan_amnt, installments, int_rate, m, i, month, case, lump_sum):
    """
    For loan `i` paying `lump_sum` in `month`, in one of the cases of `lump_sum_paths`: probability of being up to date
    before it, with the late fee and interest paid, by months behind: (n_rows, MAX_MONTHS_BEHIND + 1).
    """
    days, per_month = interest_days(interest_paid[i], loan_amnt[i], installments[i], int_rate[i], m[i])
    rate = int_rate[i].float() / 1200
    saved = lump_sum * torch.expm1((m[i] - month) * torch.log1p(rate))  # interest no longer due
    days = days + saved / (loan_amnt[i].float() * rate / 30)
    noise = torch.where((case <= 1).unsqueeze(1), interest_probs(signs, signs.SETTLED, days, per_month),
                        interest_probs(signs, signs.UP_TO_DATE, days, per_month))
    return tracked[1][i, month - (case == 3).long(), paid_late_fee[i].long()] * noise


def outcome_log_joint(logits, age_offsets, loan_amnt, installments, int_rate, num_timesteps,
                      total_pre_chargeoff, last_pymnt_amnt, last_pymnt_month, status, amount_std, term=None,
                      signs=None, paid_late_fee=None, interest_paid=None, tracked=None):
    """
    Log probability of each loan's outcomes together with each pair of states before
    and after its last payment, and the final state of each: both (n_loans, 7, 7). Late fees and
    interest are left out unless `signs` is given.
    """
    log_path, total, last, final = last_payment_paths(
        logits, age_offsets, loan_amnt, installments, int_rate, num_timesteps, last_pymnt_month, signs, paid_late_fee, interest_paid, tracked)
    std = amount_std.view(-1, 1, 1)
    log_joint = (
        log_path
        + status_log_probs(logits.device)[final, status.view(-1, 1, 1)]
        + dist.Normal(total, std).log_prob(total_pre_chargeoff.float().view(-1, 1, 1))
        + dist.Normal(last, std).log_prob(last_pymnt_amnt.float().view(-1, 1, 1))
    )
    return log_joint, final


def monthly_fee_chance(signs, issue_month, n_months):
    """Chance that a payment in months 0 to `n_months` includes a late fee: (n_loans, n_months + 1, 7)."""
    return signs.fee_chance(issue_month.unsqueeze(1) + torch.arange(max(n_months, 1) + 1, device=issue_month.device))


def split_by_arrears(age_offsets, recovered, tracked):
    """
    `age_offsets` and `tracked_distributions` for loans never behind before their last payment, then for those that were.
    After any arrears the row for up-to-date loans differs by `recovered`, so each has its own paths.
    """
    before, up_to_date, kept, last_fee = tracked
    behind = torch.arange(MAX_MONTHS_BEHIND + 1, device=before.device) > 0
    return [(offsets, (before * group.unsqueeze(1), up_to_date * group, kept, last_fee))
            for offsets, group in ((age_offsets, ~behind), (age_offsets + recovered.unsqueeze(1), behind))]


def joint_with_lump_sums(logits, age_offsets, lump_sums, signs, recovered, issue_month, term=None, keep_all=False, **loans_and_outcomes):
    """
    `outcome_log_joint` for paths without a lump sum, then `lump_sum_paths`, flattened and
    joined to (n_loans, 49 + 4 * n_months). The columns come twice: for loans never behind before their
    last payment, then for those that were, whose up-to-date row differs by `recovered`, from RecoveredNet.
    Also the final states, the lump sum shares and `tracked_distributions`.
    """
    month = loans_and_outcomes['last_pymnt_month']
    current_probs, recovered_probs = (current_log_probs(logits, offsets).exp() for offsets in (age_offsets, age_offsets + recovered.unsqueeze(1)))
    tracked = tracked_distributions(torch.softmax(logits, -1), current_probs, month, monthly_fee_chance(signs, issue_month, int(month.max())),
                                    keep_all, recovered_probs)
    log_none = month * torch.nn.functional.logsigmoid(-lump_sums.logit_rate)
    joint = []
    for offsets, part in split_by_arrears(age_offsets, recovered, tracked):
        without, final = outcome_log_joint(logits, offsets, signs=signs, tracked=part, **loans_and_outcomes)
        with_lump, shares = lump_sum_paths(logits, offsets, lump_sums, signs=signs, tracked=part, **loans_and_outcomes)
        joint.append(torch.cat([without.flatten(1) + log_none.unsqueeze(1), with_lump.flatten(1)], 1))
    # loans that never paid have no last payment to have been behind before
    joint[1] = joint[1].masked_fill((month == 0).unsqueeze(1), float('-inf'))
    return torch.cat(joint, 1), final, shares, tracked


def outcome_log_prob(logits, age_offsets, lump_sums, signs, recovered, **loans_and_outcomes):
    """Log probability of each loan's six outcomes given its transition logits: (n_loans,)."""
    log_joint, *_ = joint_with_lump_sums(logits, age_offsets, lump_sums, signs, recovered, **loans_and_outcomes)
    # an unexplained loan could have any month and status, and amounts anywhere up to the loan's size
    n_outcomes = (loans_and_outcomes['num_timesteps'] + 1) * len(STATUSES)
    log_unexplained = math.log(UNEXPLAINED) - n_outcomes.log() - 2 * loans_and_outcomes['loan_amnt'].float().log()
    log_unexplained = log_unexplained - math.log(2 * 1_000)  # a late fee or not, and interest anywhere in 1,000 days
    return torch.cat([log_joint + math.log(1 - UNEXPLAINED), log_unexplained.unsqueeze(1)], 1).logsumexp(1)


def sample_known_path(logits, age_offsets, lump_sums, signs, recovered, chunk=10_000, **loans_and_outcomes):
    """
    Sample each loan's states in months 1 to T from every path that ends in its known
    outcomes, (T, n_loans), where T is the longest of `num_timesteps`. Also returns the month
    of each loan's lump sum, or 0 if it paid none, and the share of its balance. Works in
    chunks of loans to limit memory.
    """
    n_months = int(loans_and_outcomes['num_timesteps'].max())
    parts = [_sample_known_path(logits[i:i + chunk], age_offsets[i:i + chunk], lump_sums, signs, recovered[i:i + chunk], n_months,
                                **{k: v[i:i + chunk] for k, v in loans_and_outcomes.items()})
             for i in range(0, len(logits), chunk)]
    paths, months, shares = zip(*parts)
    return torch.cat(paths, 1), (torch.cat(months), torch.cat(shares))


def _draw(weights, fallback):
    """Draw a column of each row of `weights`, or `fallback` where the model gives them all no chance."""
    empty = ~(weights.sum(1) > 0)
    weights = weights.masked_fill(empty.unsqueeze(1), 1.)
    return torch.where(empty, fallback, dist.Categorical(probs=weights).sample())


def _sample_known_path(logits, age_offsets, lump_sums, signs, recovered, n_months, **known):
    """
    The states around the last payment are drawn first, then earlier months backwards
    from there, with the late fee and months behind so far. Later months are fixed: settled, or
    one state worse each month.
    """
    n, device = len(logits), logits.device
    log_joint, final, shares, tracked = joint_with_lump_sums(logits, age_offsets, lump_sums, signs, recovered, keep_all=True, **known)
    # loans the model cannot explain are taken to have paid an installment while up to date
    impossible = torch.isneginf(log_joint).all(1)
    log_joint[impossible, N_STATES * 1 + 1] = 0.
    cell = dist.Categorical(logits=log_joint).sample()
    width = log_joint.shape[1] // 2
    was_behind, cell = cell >= width, cell % width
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
    month = known['last_pymnt_month']
    m = month.clamp(min=1)
    probs, current_probs = torch.softmax(logits, -1), current_log_probs(logits, age_offsets).exp()

    def fixed_from(t):
        """States in month t of loans that have made their last payment by then or make it next month."""
        after = torch.where(settled, 0, (new + t - month).clamp(max=CHARGED_OFF))
        return torch.where(t >= month, after, old)

    def earlier_moves(t, path):
        """The loans whose state in month t is still to be drawn, their next state, and the chance of moving to it from each."""
        # a loan stays up to date from its lump sum to its last payment
        earlier = (t < month - 1) & ~(has_lump & (t >= lump_month))
        rows, following = loan[earlier], path[t + 1][earlier]
        move = probs[rows, :, following]
        move[:, 1] = current_probs[rows, t + 1, following]
        return earlier, rows, following, move

    path = torch.empty(n_months + 1, n, dtype=torch.long, device=device)
    paid_fee = known['paid_late_fee']
    # months behind before the last payment, and whether a late fee had been paid by then
    terms = {k: known[k] for k in ('loan_amnt', 'installments', 'int_rate')}
    by_months = before_last_payment(tracked[0], tracked[3], signs, paid_fee, *interest_days(
        known['interest_paid'], **terms, last_pymnt_month=m))[loan, where_left(new, settled), :, old - 1]
    if has_lump.any():
        i = has_lump.nonzero().squeeze(1)
        rate, at = known['int_rate'][i].float() / 1200, lump_month[i]
        growth = torch.expm1(at * torch.log1p(rate))
        balance = (known['loan_amnt'][i].float() * (1 + growth) - known['installments'][i].float() * growth / rate).clamp(
            min=0.01 * known['installments'][i].float())
        by_months[i] = lump_sum_before(tracked, signs, paid_fee, known['interest_paid'], **terms, m=m, i=i, month=at,
                                       case=case[i], lump_sum=lump_share[i] * balance)
    by_months = by_months * ((torch.arange(MAX_MONTHS_BEHIND + 1, device=device) > 0) == was_behind.unsqueeze(1))
    recovered_probs = current_log_probs(logits, age_offsets + recovered.unsqueeze(1)).exp()
    behind = _draw(by_months, torch.zeros_like(old))
    no_fee, fee = tracked[0][loan, :, behind, old - 1].unbind(1)
    first = no_fee * tracked[3][loan, old - 1]
    had_fee = paid_fee & (has_lump | (torch.rand(n, device=device) * (fee + first) <= fee))

    may_include_fee, fees = probs * fee_moves(device), monthly_fee_chance(signs, known['issue_month'], n_months)
    so_far = torch.arange(MAX_MONTHS_BEHIND + 1, device=device).unsqueeze(0)
    n_open = CHARGED_OFF - 1
    for t in range(n_months, 0, -1):
        state = fixed_from(t)
        if len(path) > t + 1 and (t < month - 1).any():
            earlier, rows, following, move = earlier_moves(t, path)
            by_months_so_far = move.unsqueeze(1).repeat(1, MAX_MONTHS_BEHIND + 1, 1)
            by_months_so_far[:, 1:, 1] = recovered_probs[rows, t + 1, following].unsqueeze(1)
            move, first_fee = by_months_so_far[:, :, OPEN_STATES], (may_include_fee[rows, :, following] * fees[rows, t + 1])[:, OPEN_STATES].unsqueeze(1)
            no_fee, fee = tracked[2][rows, t].unbind(1)
            had = had_fee[earlier].view(-1, 1, 1)
            # only counts of months behind that lead to the next month's
            leads = ((so_far + following.unsqueeze(1) - 1).clamp(max=MAX_MONTHS_BEHIND) == behind[earlier].unsqueeze(1)).view(-1, 1, MAX_MONTHS_BEHIND + 1, 1)
            weights = torch.stack([no_fee * torch.where(had, first_fee, move - first_fee), fee * move * had], 1) * leads
            # where nothing fits, ignore the fee and interest
            anything = dist.Categorical(probs=((no_fee + fee) * move).sum(1).clamp(min=1e-30)).sample()
            drawn = _draw(weights.flatten(1), anything)
            state[earlier] = drawn % n_open + 1
            behind[earlier] = drawn // n_open % (MAX_MONTHS_BEHIND + 1)
            had_fee[earlier] = drawn >= n_open * (MAX_MONTHS_BEHIND + 1)
        path[t] = state
    return path[1:], lump_month, lump_share
