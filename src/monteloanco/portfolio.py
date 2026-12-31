import torch

# What is reported about a loan, and the status each of the 7 states stands for. Lending Club
# charges loans off after 5 months without a payment, which is state 6.
STATUSES = ['Paid off', 'Current', 'Late up to 30 days', 'Late over 30 days', 'Charged off']
STATE_STATUS = torch.tensor([0, 1, 2, 3, 3, 3, 4])
N_STATES = len(STATE_STATUS)
CHARGED_OFF = N_STATES - 1  # loans stay in this state, and pay nothing more


# Smallest share of the balance that counts as a lump sum
MIN_LUMP_SHARE = 0.02


def payment_made(old_states, new_states, owed, installments, clear_below=0.5):
    """
    Payment implied by moving between two states, and whether it settles the loan.

    Staying put pays one installment, and each state recovered pays one more. Payments
    never exceed what is owed. A payment that would leave less than `clear_below` of an
    installment owing (from rounding, or interest on arrears) clears it, so loans finish at
    term. After a lump sum the final installment can be any size, so it is set near 0.
    """
    payment = torch.where(new_states < CHARGED_OFF, (old_states - new_states + 1).clamp(min=0) * installments, 0.)
    prepaid = new_states == 0
    settled = prepaid | ((payment > 0) & (owed - payment < clear_below * installments))
    return torch.where(settled, owed, payment), settled


class Portfolio:
    """
    Vectorised cash-flow simulator for a batch of loans.

    Conditional on a sequence of latent delinquency states {h_{i,t}}, this class
    deterministically computes payment trajectories and summary observables.  It
    is used to simulate; likelihood.py applies the same payment rules when training.

    Role in the generative model
    ----------------------------
    Given per-loan transition logits theta_i (a deterministic function of the
    latent embedding z_i), the simulator propagates each loan through
    its delinquency states and accumulates:

      * hidden_states_history  -- latent delinquency-state sequence
      * payments_history       -- payment received at each period (deterministic
                                  conditional on states and contract terms)
      * the six outcomes observed for real loans: get_total_pre_chargeoff(),
        get_last_payment(), get_last_payment_month(), get_status(),
        get_paid_late_fee() and get_interest_paid()
    """

    def __init__(self, loan_amnt, installments, int_rate,
                 num_timesteps=60, term=None, issue_month=None, device='cuda:0', scaling_factor=1_000_000, start=None, lump_sums=None, fee_chance=None):
        """Loans start up to date and owing `loan_amnt`, or part-way through from `start` (see `model`).

        `lump_sums` is the month (of this simulation) in which each loan pays a lump sum on top
        of its installment, if up to date then, and the share of its balance paid. `fee_chance` is the
        chance that a payment includes a late fee, by the state before it, as a function of the calendar month (see `ArrearsSignsNet`). None means no fees.
        """
        self.lump_sums, self.fee_chance = lump_sums, fee_chance
        self.clear_below = torch.full((len(loan_amnt),), 0.5, device=device)
        self.batch_size = len(loan_amnt)
        self.loan_amnt = loan_amnt / scaling_factor
        self.installments = installments / scaling_factor
        self.int_rate = int_rate
        self.term, self.issue_month = term, issue_month  # not needed for payments
        # calendar month before the first simulated, for late fees
        self.month_before = (torch.zeros(len(loan_amnt), dtype=torch.long, device=device) if issue_month is None else issue_month) + (0 if start is None else start['months'])
        self.device = device
        self.scaling_factor = scaling_factor

        # T_i: observed history length for each loan -- the number of latent states
        # in the delinquency-state sequence and the simulation horizon per loan.
        if torch.is_tensor(num_timesteps):
            self.num_timesteps = num_timesteps.to(device)
        else:
            self.num_timesteps = torch.full((self.batch_size,), num_timesteps,
                                            dtype=torch.long, device=device)

        self.max_timesteps = self.num_timesteps.max().item()

        self.current_balances = self.loan_amnt.clone() if start is None else start['balances'] / scaling_factor
        self.current_interest_owed = torch.zeros(self.batch_size, device=device)
        # Latent delinquency states: initialised to state 1 (current) for all loans.
        self.current_hidden_states = torch.ones(self.batch_size, dtype=torch.long, device=device)
        if start is not None:
            self.current_hidden_states = start['states'].clone()
            if 'paid_lump' in start:
                self.clear_below = torch.where(start['paid_lump'], 0.01, self.clear_below)
            # late loans owe interest for each payment missed
            missed = (start['states'] - 1).clamp(min=0) * (start['states'] < CHARGED_OFF)
            self.current_interest_owed = self.current_balances * int_rate / 1200 * missed

        self.balances_history = [self.current_balances.clone()]
        self.interest_paid_history = [torch.zeros(self.batch_size, device=device)]
        self.principal_paid_history = [torch.zeros(self.batch_size, device=device)]
        self.payments_history = [torch.zeros(self.batch_size, device=device)]
        self.hidden_states_history = [self.current_hidden_states.clone()]

    def _apply_timestep_mask(self, target):
        """Zero out entries beyond each loan's observed history length T_i."""
        timestep_range = torch.arange(1, self.max_timesteps + 1,
                                      device=self.device).unsqueeze(1)
        mask = timestep_range <= self.num_timesteps.unsqueeze(0)
        return target * mask

    def apply_payment(self, payment):
        interest_payment = torch.minimum(payment, self.current_interest_owed)
        principal_payment = torch.clamp(payment - interest_payment, min=0)
        new_balance = torch.clamp(self.current_balances - principal_payment, min=0)
        return interest_payment, principal_payment, new_balance

    def accrue_interest(self):
        self.current_interest_owed += self.current_balances * self.int_rate / 1200

    def step(self, new_hidden_states):
        """Advance all loans by one period given sampled latent delinquency states h_t."""
        self.accrue_interest()
        payment, settled = payment_made(
            self.current_hidden_states, new_hidden_states,
            self.current_balances + self.current_interest_owed, self.installments, self.clear_below,
        )
        if self.lump_sums is not None:
            month, share = self.lump_sums
            pays = (month == len(self.payments_history)) & ~settled & (self.clear_below == 0.5) \
                & (self.current_hidden_states == 1) & (new_hidden_states == 1)
            owed = self.current_balances + self.current_interest_owed - payment
            payment = payment + pays * share * owed
            self.clear_below = torch.where(pays, 0.01, self.clear_below)
        new_hidden_states = torch.where(settled, 0, new_hidden_states)
        interest_paid, principal_paid, new_balance = self.apply_payment(payment)
        # clear settled loans exactly, so rounding cannot leave a residue to be paid later
        new_balance = torch.where(settled, 0., new_balance)
        self.current_balances = new_balance
        self.current_interest_owed = torch.where(settled, 0., self.current_interest_owed - interest_paid)
        self.current_hidden_states = new_hidden_states
        self.balances_history.append(new_balance.clone())
        self.interest_paid_history.append(interest_paid)
        self.principal_paid_history.append(principal_paid)
        self.payments_history.append(payment)
        self.hidden_states_history.append(new_hidden_states.clone())

    def get_histories(self):
        return {
            'hidden_states': torch.stack(self.hidden_states_history[1:]),
            'payments': torch.stack(self.payments_history[1:]) * self.scaling_factor,
            'interest_paid': torch.stack(self.interest_paid_history[1:]) * self.scaling_factor,
            'principal_paid': torch.stack(self.principal_paid_history[1:]) * self.scaling_factor
        }

    def get_total_pre_chargeoff(self):
        """Simulated total payments within the observed window T_i (observed summary statistic)."""
        payments = torch.stack(self.payments_history[1:])
        return self._apply_timestep_mask(payments).sum(0)

    def get_last_payment(self):
        """Simulated last payment amount within the observed window (observed summary statistic)."""
        payments = torch.stack(self.payments_history)  # month 0 is 0, for loans that never paid
        return payments.gather(0, self.get_last_payment_month().unsqueeze(0)).squeeze(0)

    def get_last_payment_month(self):
        """Month of the last payment within the observed window T_i, or 0 if nothing was paid."""
        paid = self._apply_timestep_mask(torch.stack(self.payments_history[1:])) > 0
        months = torch.arange(1, self.max_timesteps + 1, device=self.device).unsqueeze(1)
        return (paid * months).max(0)[0]

    def get_paid_late_fee(self):
        """Whether any payment within the observed window T_i included a late fee, drawn at random."""
        paid = self._apply_timestep_mask(torch.stack(self.payments_history[1:])) > 0
        if self.fee_chance is None:
            return torch.zeros(self.batch_size, dtype=torch.bool, device=self.device)
        no_fee = torch.ones(self.batch_size, device=self.device)
        for t, states in enumerate(self.hidden_states_history[:-1]):
            chance = self.fee_chance(self.month_before + t + 1).detach().gather(1, states.unsqueeze(1)).squeeze(1)
            no_fee = no_fee * torch.where(paid[t], 1 - chance, 1.)
        return torch.rand(self.batch_size, device=self.device) >= no_fee

    def get_interest_paid(self):
        """Interest paid within the observed window T_i."""
        return self._apply_timestep_mask(torch.stack(self.interest_paid_history[1:])).sum(0)

    def get_unpaid_principal(self):
        """Principal still owed at the end of the observed window T_i."""
        return torch.stack(self.balances_history).gather(0, self.num_timesteps.unsqueeze(0)).squeeze(0)

    def get_status(self):
        """Status at the end of the observed window T_i, as an index into STATUSES."""
        states = torch.stack(self.hidden_states_history).long()
        return STATE_STATUS.to(self.device)[states.gather(0, self.num_timesteps.unsqueeze(0)).squeeze(0)]
