import math

import torch
import torch.nn as nn

from .portfolio import N_STATES


class Template:
    """
    Structural constants and domain-knowledge prior for the 7-state delinquency
    Markov chain.

    States 0-6 encode loan performance buckets (prepaid, current, DPD-30, DPD-60,
    DPD-90, DPD-120, charged off).

    MASK
        Boolean (7, 7) tensor encoding structurally forbidden transitions -- e.g. a
        loan cannot jump from current directly to DPD-90 in one period.  Forbidden
        entries are clamped to -inf in logit space, so they have exactly zero
        probability whatever a loan's offsets.

    DEMO_PROBS / DEMO_LOGITS
        Transition probabilities set by hand from domain knowledge, and their logs after
        masking. Few late loans catch up, so about 12% of loans are charged off by
        month 36 and 16% by month 60. Training starts from here, and learns offsets for the portfolio and
        for each loan. Neither tensor is a learnable parameter.
    """

    MASK = torch.tensor([
        [ False,  True,  True,  True,  True,  True,  True ],
        [ False, False, False,  True,  True,  True,  True ],
        [ False, False, False, False,  True,  True,  True ],
        [ False, False, False, False, False,  True,  True ],
        [ False, False, False, False, False, False,  True ],
        [ False, False, False, False, False, False, False ],
        [  True,  True,  True,  True,  True,  True, False ],
    ])

    DEMO_PROBS = torch.tensor([
        [1.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00],
        [0.02, 0.97, 0.01, 0.00, 0.00, 0.00, 0.00],
        [0.01, 0.20, 0.25, 0.54, 0.00, 0.00, 0.00],
        [0.01, 0.10, 0.00, 0.10, 0.79, 0.00, 0.00],
        [0.01, 0.05, 0.00, 0.00, 0.05, 0.89, 0.00],
        [0.01, 0.05, 0.00, 0.00, 0.00, 0.05, 0.89],
        [0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 1.00],
    ])

    @staticmethod
    def probs_to_logits(probs: torch.Tensor) -> torch.Tensor:
        """Convert a probability matrix to log-space, then apply the structural mask."""
        logits = torch.log(probs.clamp(min=1e-8))
        return logits.masked_fill(Template.MASK.to(logits.device), float("-inf"))

    @staticmethod
    def apply_mask(logits: torch.Tensor) -> torch.Tensor:
        """Zero out structurally forbidden transitions in logit space (-inf)."""
        return logits.masked_fill(Template.MASK.to(logits.device), float("-inf"))


class EmbeddingDecoderNet(nn.Module):
    """
    Decode each loan's embedding into (7, 7) offsets, added to DEMO_LOGITS.

    The layer is linear, and embeddings average 0 before anything is known about a loan,
    so its bias is the portfolio's average offset and its weights are how loans differ.
    """

    def __init__(self, embedding_size: int):
        super().__init__()
        self.linear = nn.Linear(embedding_size, N_STATES ** 2)
        nn.init.normal_(self.linear.weight, std=0.1)  # start with every loan near DEMO_LOGITS
        nn.init.zeros_(self.linear.bias)

    def forward(self, embeddings: torch.Tensor) -> torch.Tensor:
        """(n_loans, embedding_size) -> (n_loans, 7, 7) logit offsets, unmasked."""
        return self.linear(embeddings).reshape(-1, N_STATES, N_STATES)


class AgeEffectNet(nn.Module):
    """
    How the chances that an up-to-date loan pays off, or falls into arrears, change with
    its age. The average curve is shared by all loans, and a loan's embedding shifts its
    starting offset and slope: high-risk loans fall into arrears sooner after issue.

    Each chance has a starting offset that fades out, and a slope over the share of the
    term elapsed. Payoffs keep rising until the end of the term, while arrears build up
    over the first months and then level off. The first month has its own offset, as more
    loans pay off then than in the months after.
    """

    COLUMNS = [0, 2]  # from state 1 (up to date) to paid off, and to one month late

    def __init__(self, embedding_size: int = 3):
        super().__init__()
        self.first_month = nn.Parameter(torch.zeros(2))
        self.start = nn.Parameter(torch.zeros(2))
        self.log_fade_months = nn.Parameter(torch.full((2,), 6.).log())
        self.slope = nn.Parameter(torch.zeros(2))
        self.by_embedding = nn.Linear(embedding_size, 4, bias=False)  # shifts to start, then slope
        nn.init.zeros_(self.by_embedding.weight)

    def forward(self, term, n_months, embeddings=None):
        """Offsets to the logits of row 1 in months 0 to `n_months`: (n_loans, n_months + 1, 7). Without embeddings, the average curve."""
        start, slope = self.start, self.slope
        if embeddings is not None:
            start_shift, slope_shift = self.by_embedding(embeddings).unsqueeze(1).chunk(2, dim=2)
            start, slope = start + start_shift, slope + slope_shift
        month = torch.arange(n_months + 1, device=term.device).float()
        faded = start * torch.exp(-(month - 1).clamp(min=0).unsqueeze(1) / self.log_fade_months.exp())
        elapsed = (month / term.float().unsqueeze(1)).clamp(max=1)
        effect = faded + slope * elapsed.unsqueeze(2) + (month == 1).unsqueeze(1) * self.first_month
        offsets = torch.zeros(len(term), n_months + 1, N_STATES, device=term.device)
        offsets[:, :, self.COLUMNS] = effect
        return offsets


class RecoveredNet(nn.Module):
    """
    The matrix row for an eighth state: up to date, but has been behind. It is the up-to-date row with its own
    chance of falling into arrears, so a loan that caught up can be likelier to
    slip again than one that never struggled. When it could also change payoffs, it was used as a route to paying off,
    and marked most paid-off loans as having been behind. Once behind, a loan never returns to the plain up-to-date row.

    The state is kept as state 1 and whether the loan was ever behind, as payments depend only on the first.
    """

    def __init__(self, embedding_size: int):
        super().__init__()
        self.linear = nn.Linear(embedding_size, 1)  # starts as the up-to-date row
        nn.init.zeros_(self.linear.weight)
        nn.init.zeros_(self.linear.bias)

    def forward(self, embeddings):
        """Offsets to add to the up-to-date row: (n_loans, 7)."""
        offsets = torch.zeros(len(embeddings), N_STATES, device=embeddings.device)
        offsets[:, 2] = self.linear(embeddings)[:, 0]
        return offsets


class LumpSumNet(nn.Module):
    """
    Lump sums paid ahead of schedule: the monthly chance of one, and the distribution of the
    share of the balance it repays. Shared by all loans, and each loan pays at most one.
    Many who pay one settle the rest soon after, so it raises the chance of paying off.
    """

    def __init__(self):
        super().__init__()
        self.logit_rate = nn.Parameter(torch.tensor(-5.))
        self.log_shape = nn.Parameter(torch.zeros(2))
        self.payoff_boost = nn.Parameter(torch.tensor(1.))

    def share(self):
        """Distribution of the share repaid, before scaling to run from MIN_LUMP_SHARE to 1."""
        return torch.distributions.Beta(*self.log_shape.exp())


class ArrearsSignsNet(nn.Module):
    """
    What past arrears leave behind, shared by all loans, so that those since caught up can be seen.

    Late fees: the chance that a payment made while behind includes one, by how many installments
    behind. Few loans one behind have paid a fee, as many are only days late, but most of those further
    behind have. Months without a payment bring no fee, as only fees received are seen. Fees became far
    more common in January 2015 and again in July 2017: among similar loans charged off, the share that had
    paid one went from about 15% to 40%, then 80%. So the chances differ between these periods. With one
    for all time, the rise was taken for a rise in arrears.

    Interest: how far interest received differs from what the path implies, in days of interest on
    the amount lent. It depends on where the last payment leaves the loan, and is a mix of two parts:
      - Close to schedule. Interest runs to the day, and four in five up-to-date loans have paid every
        installment on its due date, so differ by exactly 2, 4 or 5 days, most likely from the day they
        were funded. Hardly any of those have paid a late fee, so only loans never behind have these
        narrow peaks. Loans that were behind are spread around the same dates, never above them: any
        more interest must come from the months behind.
      - Other causes, such as how the loan was set up or paying extra. These are exactly as likely
        whether or not a loan was behind. When the two could differ, extra interest that
        the months behind did not explain was still taken as a sign of arrears.
    """

    FEE_PERIODS = (96, 126)  # months since January 2007 in which the second and third periods start
    # by where the last payment left the loan
    UP_TO_DATE, BEHIND, SETTLED = 0, 1, 2
    MIN_SPREAD = 0.02  # in days, as installments are rounded to the cent
    MAX_SPREAD = (3., 10., 8.)  # of the part close to schedule, for loans that were behind
    ANYTHING = (-10., 40.)  # mean and spread of a last, fixed part, for the few loans nothing else explains

    def __init__(self):
        super().__init__()
        # by period, then 1 to 4 installments behind
        self.logit_fee_chances = nn.Parameter(torch.tensor([[-3., -2., -1., -1.], [-2., -1., 0., 0.], [-2., 0., 1., 1.]]))
        # close to schedule, by whether ever behind, then where the last payment left the loan.
        # A payment can't leave a loan BEHIND if it never was, so that mix is never used.
        self.days = nn.Parameter(torch.tensor([[[-5., -4., -2., -2.], [-5., -4., -2., -2.], [-4., -2., 0., 0.]],
                                               [[-4., -2., -1., -0.5], [-27., -20., -12., -2.], [-8., -3., -1., -0.5]]]))
        self.log_spread = nn.Parameter(torch.tensor([[[0.1, 0.1, 0.1, 1.5], [0.1, 0.1, 0.1, 1.5], [0.1, 0.1, 0.1, 3.]],
                                                     [[1., 1., 0.5, 2.], [4., 6., 6., 2.], [5., 2., 1., 3.]]]).log())
        self.logits = nn.Parameter(torch.zeros(2, 3, 4))
        # other causes
        self.other_days = nn.Parameter(torch.tensor([[1., 6., -6.], [1., 6., -6.], [2., 9., -8.]]))
        self.other_log_spread = nn.Parameter(torch.tensor([[1.5, 3., 8.], [3., 6., 8.], [3., 8., 12.]]).log())
        self.other_logits = nn.Parameter(torch.tensor([0., 0., 0., -2.]).repeat(3, 1))
        self.logit_other = nn.Parameter(torch.full((3,), -1.))

    def fee_chance(self, month):
        """Chance that a payment in each calendar month, counted from January 2007, includes a late fee, by the state before it: (*month.shape, 7)."""
        period = sum((month >= start).long() for start in self.FEE_PERIODS)
        return nn.functional.pad(torch.sigmoid(self.logit_fee_chances), (2, 1))[period]

    def interest_noise(self, was_behind, where):
        """Distribution of the difference in days, for a loan left UP_TO_DATE, BEHIND or SETTLED."""
        days, spread = self.days[int(was_behind), where], self.log_spread[int(was_behind), where].exp()
        if was_behind:
            days, spread = days.clamp(max=0.), spread.clamp(max=self.MAX_SPREAD[where])
        mean, wide = days.new_tensor(self.ANYTHING).split(1)
        other = self.logit_other[where]
        return torch.distributions.MixtureSameFamily(
            torch.distributions.Categorical(logits=torch.cat([
                nn.functional.logsigmoid(-other) + torch.log_softmax(self.logits[int(was_behind), where], 0),
                nn.functional.logsigmoid(other) + torch.log_softmax(self.other_logits[where], 0)])),
            torch.distributions.Normal(torch.cat([days, self.other_days[where], mean]),
                                       torch.cat([spread, self.other_log_spread[where].exp(), wide]) + self.MIN_SPREAD))


class QuarterlyEffectNet(nn.Module):
    """
    Offsets by calendar quarter to one or more chances, shared by all loans. They follow an
    AR(1) process, so persist but return to 0.

    Quarters seen in training are learned, as a mean and spread. Later ones are drawn from
    the process.
    """

    def __init__(self, n_quarters: int, n_chances: int):
        super().__init__()
        self.log_sd = nn.Parameter(torch.full((n_chances,), 0.2).log())
        self.logit_persistence = nn.Parameter(torch.full((n_chances,), 2.))
        self.mean = nn.Parameter(torch.zeros(n_quarters, n_chances))
        self.log_spread = nn.Parameter(torch.full((n_quarters, n_chances), 0.1).log())

    def covariance(self):
        """Prior covariance of the learned quarters, for each chance: (n_chances, n_quarters, n_quarters)."""
        quarter = torch.arange(len(self.mean), device=self.mean.device).float()
        apart = (quarter.unsqueeze(0) - quarter.unsqueeze(1)).abs()
        variance = (2 * self.log_sd).exp().view(-1, 1, 1)
        correlation = torch.sigmoid(self.logit_persistence).view(-1, 1, 1) ** apart
        return variance * (correlation + 1e-4 * torch.eye(len(quarter), device=quarter.device))

    def sample_paths(self, n_paths, n_quarters):
        """Independent draws of the offsets in every quarter from the first: (n_paths, n_quarters, n_chances)."""
        known = self.mean + self.log_spread.exp() * torch.randn(n_paths, *self.mean.shape, device=self.mean.device)
        persistence, sd = torch.sigmoid(self.logit_persistence), self.log_sd.exp()
        path = list(known.unbind(1))
        while len(path) < n_quarters:
            shock = sd * (1 - persistence ** 2).sqrt() * torch.randn_like(path[-1])
            path.append(persistence * path[-1] + shock)
        return torch.stack(path, 1)


class CalendarNet(QuarterlyEffectNet):
    """
    Good and bad times: offsets by the quarter a payment is due in, to the same two chances
    as AgeEffectNet.

    The snapshot was taken before its last month was fully recorded, so that month shows about
    half the usual payoffs. Arrears jump in its last quarter, most likely because that is the
    only time loans that are late but may recover can be seen. `snapshot_effect` allows for
    both, so they aren't mistaken for a change in conditions and carried into forecasts. The
    jump in arrears depends on loan age, as it is smaller for young loans.
    """

    def __init__(self, n_quarters: int):
        super().__init__(n_quarters, 2)
        self.snapshot_effect = nn.Parameter(torch.zeros(3))  # payoffs, arrears at 12 months old, arrears per year older

    def sample_paths(self, n_paths, n_quarters, recession=None):
        """
        As in QuarterlyEffectNet. `recession`, (multiple, quarters), multiplies the odds of
        falling into arrears by `multiple` in each of the first `quarters` after the snapshot,
        on top of the random draws.
        """
        paths = super().sample_paths(n_paths, n_quarters)
        if recession is not None:
            multiple, quarters = recession
            first = len(self.mean)
            paths[:, first:first + quarters, 1] += math.log(multiple)
        return paths


class VintageNet(QuarterlyEffectNet):
    """
    Good and bad vintages: offsets by the quarter a loan was issued in, to its chance of falling
    into arrears in every month. Loans issued in 2018 went bad about 1.3 times as fast as
    those of the same sub-grade, term and age issued in 2015-17, while older loans did not.
    For quarters after training it is unknown, so predictions draw it at random.
    """

    def __init__(self, n_quarters: int):
        super().__init__(n_quarters, 1)


# The hand-set matrix every offset is added to. It is never trained: the decoder's bias
# learns how the portfolio's average differs from it.
Template.DEMO_LOGITS = Template.probs_to_logits(Template.DEMO_PROBS)


def construct_transition_logits(offsets: torch.Tensor):
    """Each loan's transition logits, (n_loans, 7, 7): DEMO_LOGITS plus its offsets, masked."""
    return Template.apply_mask(Template.DEMO_LOGITS.to(offsets.device) + offsets)
