import torch
import pyro
import pyro.distributions as dist

from .portfolio import Portfolio
from .transitions import LearnedTransition, TransitionMatrixProvider


def model(
    batch_id,
    batch_idx,
    installments,
    loan_amnt,
    int_rate,
    tmat_provider: TransitionMatrixProvider,
    total_pre_chargeoff=None,
    last_pymnt_amnt=None,
    num_timesteps=60,
    device="cuda:0",
    scaling_factor=1_000_000,
):

    batch_size = len(batch_idx)

    portfolio = Portfolio(
        loan_amnt, installments, int_rate,
        num_timesteps, total_pre_chargeoff, last_pymnt_amnt,
        device, scaling_factor
    )
    
    # Sample global transition matrix OUTSIDE the plate (shared across all loans)
    if isinstance(tmat_provider, LearnedTransition):
        tmat_provider.sample_global(device, is_guide=False)

    with pyro.plate(f"batch_{batch_id}", batch_size, dim=-1):
        
        # Get transition logits (this will sample loan-level offsets inside the plate context)
        # Pass num_timesteps to scale offset prior by exposure
        tmat_logits = tmat_provider.get_logits(
            batch_id, batch_idx, batch_size, device, 
            num_timesteps=portfolio.num_timesteps,
            is_guide=False
        )

        for t in range(1, portfolio.max_timesteps + 1):
            new_hidden_states = pyro.sample(
                f"h_{batch_id}_{t}",
                dist.Categorical(logits=tmat_logits[torch.arange(batch_size, device=device), portfolio.current_hidden_states])
            )
            portfolio.step(new_hidden_states)

        if torch.is_tensor(total_pre_chargeoff):
            pred = portfolio.get_total_pre_chargeoff()
            std = 250. / scaling_factor
            pyro.sample(
                f"obs_total_{batch_id}",
                dist.Normal(pred, std),
                obs=total_pre_chargeoff / scaling_factor
            )

        if torch.is_tensor(last_pymnt_amnt):
            pred = portfolio.get_last_payment()
            std = 50. / scaling_factor
            pyro.sample(
                f"obs_last_{batch_id}",
                dist.Normal(pred, std),
                obs=last_pymnt_amnt / scaling_factor
            )

    return portfolio


def guide(
    batch_id,
    batch_idx,
    installments,
    loan_amnt,
    int_rate,
    tmat_provider: TransitionMatrixProvider,
    total_pre_chargeoff=None,
    last_pymnt_amnt=None,
    num_timesteps=60,
    device="cuda:0",
    scaling_factor=1_000_000,
):
    
    batch_size = len(batch_idx)
    
    # Initialize portfolio (for consistent state management)
    portfolio = Portfolio(
        loan_amnt, installments, int_rate,
        num_timesteps, total_pre_chargeoff, last_pymnt_amnt,
        device, scaling_factor
    )
    
    # Sample global transition matrix OUTSIDE the plate (shared across all loans)
    if isinstance(tmat_provider, LearnedTransition):
        tmat_provider.sample_global(device, is_guide=True)

    with pyro.plate(f"batch_{batch_id}", batch_size, dim=-1):
        
        # Get transition matrix logits - sample from variational posterior
        # Pass num_timesteps to scale offset posterior by exposure
        tmat_logits = tmat_provider.get_logits(
            batch_id, batch_idx, batch_size, device,
            num_timesteps=portfolio.num_timesteps,
            is_guide=True
        )
        
        for t in range(1, portfolio.max_timesteps + 1):
            new_hidden_states = pyro.sample(
                f"h_{batch_id}_{t}",
                dist.Categorical(logits=tmat_logits[torch.arange(batch_size, device=device), portfolio.current_hidden_states])
            )
            
            # Update portfolio state
            portfolio.step(new_hidden_states)
