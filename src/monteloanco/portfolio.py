import torch


class Portfolio:
    """
    Vectorised cash-flow simulator for a batch of loans.

    Conditional on a sequence of latent delinquency states {h_{i,t}}, this class
    deterministically computes payment trajectories and summary observables.  It
    forms the likelihood bridge between the latent Markov chain and observed loan
    performance data.

    Role in the generative model
    ----------------------------
    Given per-loan transition logits theta_i (a deterministic function of the
    latent logit perturbation alpha_i), the simulator propagates each loan through
    its delinquency states and accumulates:

      * hidden_states_history  -- latent delinquency-state sequence
      * payments_history       -- payment received at each period (deterministic
                                  conditional on states and contract terms)
      * summary observables used in the likelihood:
          - get_total_pre_chargeoff() -> compared to observed total_pre_chargeoff
          - get_last_payment()        -> compared to observed last_pymnt_amnt
    """

    def __init__(self, loan_amnt, installments, int_rate,
                 num_timesteps=60, total_pre_chargeoff=None,
                 last_pymnt_amnt=None, device='cuda:0', scaling_factor=1_000_000):
        self.batch_size = len(loan_amnt)
        self.loan_amnt = loan_amnt / scaling_factor
        self.installments = installments / scaling_factor
        self.int_rate = int_rate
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

        self.total_pre_chargeoff = (total_pre_chargeoff / scaling_factor
                                    if torch.is_tensor(total_pre_chargeoff) else None)
        self.last_pymnt_amnt = (last_pymnt_amnt / scaling_factor
                                if torch.is_tensor(last_pymnt_amnt) else None)

        self.current_balances = self.loan_amnt.clone()
        self.current_interest_owed = torch.zeros(self.batch_size, device=device)
        # Latent delinquency states: initialised to state 1 (current) for all loans.
        self.current_hidden_states = torch.ones(self.batch_size, dtype=torch.int32, device=device)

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

    def calculate_payment(self, new_hidden_states, old_hidden_states):
        payment = torch.where(
            new_hidden_states < 7,
            (old_hidden_states - new_hidden_states + 1) * self.installments,
            torch.zeros(self.batch_size, device=self.device)
        )
        payment = torch.where(
            new_hidden_states == 0,
            self.current_balances + self.current_interest_owed,
            payment
        )
        return payment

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
        payment = self.calculate_payment(new_hidden_states, self.current_hidden_states)
        interest_paid, principal_paid, new_balance = self.apply_payment(payment)
        self.current_balances = new_balance
        self.current_interest_owed = self.current_interest_owed - interest_paid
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
        payments = torch.stack(self.payments_history[1:])
        return self._apply_timestep_mask(payments).max(0)[0]
