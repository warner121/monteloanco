import torch


class Portfolio:
    """Manages batch of loans with vectorized operations"""
    
    def __init__(self, loan_amnt, installments, int_rate,
                 num_timesteps=60, total_pre_chargeoff=None, 
                 last_pymnt_amnt=None, device='cuda:0', scaling_factor=1_000_000):
        """
        Initialize a portfolio of loans.
        
        Args:
            loan_amnt: Initial loan amounts (batch_size,)
            installments: Monthly installment amounts (batch_size,)
            int_rate: Annual interest rates (batch_size,)
            num_timesteps: Number of observed timesteps per loan (batch_size,) or int, optional
            total_pre_chargeoff: Observed total payments before chargeoff (batch_size,), optional
            last_pymnt_amnt: Observed last payment amount (batch_size,), optional
            device: Device to run on
            scaling_factor: Factor to scale monetary amounts
        """
        # Loan characteristics (scaled)
        self.batch_size = len(loan_amnt)
        self.loan_amnt = loan_amnt / scaling_factor
        self.installments = installments / scaling_factor
        self.int_rate = int_rate
        self.device = device
        self.scaling_factor = scaling_factor
        
        # Normalize num_timesteps to tensor
        if torch.is_tensor(num_timesteps):
            self.num_timesteps = num_timesteps.to(device)
        else:
            self.num_timesteps = torch.full((self.batch_size,), num_timesteps, dtype=torch.long, device=device)
        
        self.max_timesteps = self.num_timesteps.max().item()
        
        # Observation data (scaled if provided)
        self.total_pre_chargeoff = total_pre_chargeoff / scaling_factor if torch.is_tensor(total_pre_chargeoff) else None
        self.last_pymnt_amnt = last_pymnt_amnt / scaling_factor if torch.is_tensor(last_pymnt_amnt) else None
        
        # Current state
        self.current_balances = self.loan_amnt.clone()
        self.current_interest_owed = torch.zeros(self.batch_size, device=device)
        self.current_hidden_states = torch.ones(self.batch_size, dtype=torch.int32, device=device)
        
        # Histories (start with t=0)
        self.balances_history = [self.current_balances.clone()]
        self.interest_paid_history = [torch.zeros(self.batch_size, device=device)]
        self.principal_paid_history = [torch.zeros(self.batch_size, device=device)]
        self.payments_history = [torch.zeros(self.batch_size, device=device)]
        self.hidden_states_history = [self.current_hidden_states.clone()]
    
    def _apply_timestep_mask(self, target):
        """
        Apply mask to tensor elements that exceed the bounds of num_timesteps.
        
        Args:
            target: Tensor of shape (max_timesteps, batch_size) to mask
            
        Returns:
            Masked tensor with same shape
        """
        timestep_range = torch.arange(1, self.max_timesteps + 1, device=self.device).unsqueeze(1)
        mask = timestep_range <= self.num_timesteps.unsqueeze(0)
        return target * mask
        
    def calculate_payment(self, new_hidden_states, old_hidden_states):
        """
        Calculate implied payment amount from state transition.
        
        Args:
            new_hidden_states: New hidden states after transition
            old_hidden_states: Previous hidden states
            
        Returns:
            Tensor of payment amounts (batch_size,)
        """
        payment = torch.where(
            new_hidden_states < 7,
            (old_hidden_states - new_hidden_states + 1) * self.installments,
            torch.zeros(self.batch_size, device=self.device)
        )
        # Full payoff case
        payment = torch.where(
            new_hidden_states == 0,
            self.current_balances + self.current_interest_owed,
            payment
        )
        return payment
        
    def apply_payment(self, payment):
        """
        Apply payment to interest first, then principal.
        
        Args:
            payment: Payment amounts (batch_size,)
            
        Returns:
            Tuple of (interest_paid, principal_paid, new_balance)
        """
        interest_payment = torch.minimum(payment, self.current_interest_owed)
        principal_payment = torch.clamp(payment - interest_payment, min=0)
        new_balance = torch.clamp(self.current_balances - principal_payment, min=0)
        return interest_payment, principal_payment, new_balance
        
    def accrue_interest(self):
        """Add monthly interest to interest_owed"""
        self.current_interest_owed += self.current_balances * self.int_rate / 1200
        
    def step(self, new_hidden_states):
        """
        Execute one timestep given new hidden states (sampled externally by Pyro).
        Updates internal state and appends to histories.
        
        Args:
            new_hidden_states: New hidden states for this timestep (batch_size,)
        """
        # Accrue interest
        self.accrue_interest()
        
        # Calculate payment implied by state transition
        payment = self.calculate_payment(new_hidden_states, self.current_hidden_states)
        
        # Apply payment
        interest_paid, principal_paid, new_balance = self.apply_payment(payment)
        
        # Update current state
        self.current_balances = new_balance
        self.current_interest_owed = self.current_interest_owed - interest_paid
        self.current_hidden_states = new_hidden_states
        
        # Append to histories
        self.balances_history.append(new_balance.clone())
        self.interest_paid_history.append(interest_paid)
        self.principal_paid_history.append(principal_paid)
        self.payments_history.append(payment)
        self.hidden_states_history.append(new_hidden_states.clone())
        
    def get_histories(self):
        """
        Return stacked histories (excluding t=0).
        
        Returns:
            Dictionary with keys: hidden_states, payments, interest_paid, principal_paid
            Each value is a tensor of shape (max_timesteps, batch_size)
        """
        return {
            'hidden_states': torch.stack(self.hidden_states_history[1:]),
            'payments': torch.stack(self.payments_history[1:]) * self.scaling_factor,
            'interest_paid': torch.stack(self.interest_paid_history[1:]) * self.scaling_factor,
            'principal_paid': torch.stack(self.principal_paid_history[1:]) * self.scaling_factor
        }
        
    def get_total_pre_chargeoff(self):
        """
        Return total payments with proper masking.
        
        Returns:
            Tensor of total payments (batch_size,)
        """
        payments = torch.stack(self.payments_history[1:])
        masked_payments = self._apply_timestep_mask(payments)
        return masked_payments.sum(0)
        
    def get_last_payment(self):
        """
        Return last non-zero payment with proper masking.
        
        Returns:
            Tensor of last payments (batch_size,)
        """
        payments = torch.stack(self.payments_history[1:])
        masked_payments = self._apply_timestep_mask(payments)
        return masked_payments.max(0)[0]
